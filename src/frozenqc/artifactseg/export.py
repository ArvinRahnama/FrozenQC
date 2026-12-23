"""Portable export of the fitted frozen-section artifact model.

Purpose:
    Turn a training checkpoint into a **standalone model bundle** that can be
    loaded by name, from anywhere, for the rest of this project's life.

    The bundle is written beside the foundation models, under
    ``cache/foundation_models/frozenseg/<name>/``, for exactly the reason UNI2
    and Phikon live there: an expensive asset produced once and then reused
    forever, offline, by whatever run asks for it.

    A training checkpoint cannot play that role, and it is worth being precise
    about why, because "just point at best.pt" is the obvious alternative and it
    is wrong three times over. It carries optimiser, scheduler and scaler state
    that only a resume needs, roughly tripling its size. It is addressed by an
    *experiment fingerprint* -- :func:`frozenqc.artifactseg.factory.resolveCheckpoint`
    deliberately refuses to return another run's weights when a single setting
    has changed, which is right for reproducibility and useless for "load the
    model I trained". And its metrics live in a sibling ``run.json`` that can be
    moved away from it, so the weights alone say nothing about how good they are.

    An exported bundle inverts all three: weights only, addressed by name, and
    carrying its own provenance.

    **The metadata is not decoration.** A set of weights with no record of the
    pixels it expects is a trap: this model was fitted on 512-pixel tiles at
    0.5 um/px with ImageNet normalisation, and feeding it 256-pixel tiles at
    0.25 um/px produces confident, wrong output with no error anywhere. So the
    bundle records the geometry, the normalisation, the class vocabulary and the
    ladder it was trained for, and the loader applies them rather than trusting
    the caller to remember.

    **The supervision record is mandatory, and it is the honest part.** These
    weights were fitted on synthetic artifacts composited into this cohort's own
    clean tissue, and validated on more of the same. That is a real result about
    simulated damage and it is *not* a measurement on real artifacts, because no
    annotated real artifact exists yet. Any consumer of this bundle inherits that
    limitation, so the bundle states it in a field that travels with the weights
    and cannot be separated from them.

Responsibilities:
    Writing, reading and loading bundles, and describing the feature geometry a
    bundle exposes. No training, no inference over slides, no configuration.

Dependencies:
    Standard library, torch (imported lazily), and the artifactseg/features/utils
    layers.

Example:
    >>> model, bundle = loadExportedModel(path, "cuda")  # doctest: +SKIP
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from frozenqc.artifactseg.constants import CLASS_COUNT, CLASS_NAMES, IGNORE_INDEX
from frozenqc.core.constants import TEXT_ENCODING
from frozenqc.core.exceptions import ResearchPlatformError
from frozenqc.features.constants import FOUNDATION_MODELS_DIRNAME, POOL_GAP_MULTISCALE
from frozenqc.utils.environment import captureGitCommit
from frozenqc.utils.hashing import hashFile
from frozenqc.utils.logging import getLogger

_logger = getLogger(__name__)

# Bundle format version. Bumped only when the layout changes in a way an older
# loader would misread; the loader refuses anything it does not know rather than
# guessing, because a silently misread bundle is a wrong model that runs.
EXPORT_FORMAT: Final[int] = 1

# Sub-directory of the foundation-model cache that holds this project's own
# exported models, kept apart from the ``models--owner--name`` directories
# huggingface_hub manages so neither can be mistaken for the other.
BUNDLE_DIRNAME: Final[str] = "frozenseg"

WEIGHTS_FILENAME: Final[str] = "weights.pt"
METADATA_FILENAME: Final[str] = "metadata.json"

# Encoder stages pooled to form a patch embedding, deepest last.
#
# Measured on this architecture, ``model.encoder`` returns six tensors for a
# 512-pixel tile -- the input itself, then 32, 24, 40, 112 and 320 channels at
# strides 2, 4, 8, 16 and 32. The three deepest are taken because artifacts do
# not live at one scale: an ice crystal is a texture a few microns across and a
# fold is a regional structure hundreds of microns wide, and a single stride-32
# map describes the second well and the first barely. The shallow stages are
# excluded because at stride 2 and 4 they are still close to raw colour, which
# augmentation and stain jitter deliberately perturb.
DEFAULT_POOL_STAGES: Final[tuple[int, ...]] = (3, 4, 5)

# What the supervision field says when a bundle was fitted on composited damage.
SUPERVISION_SYNTHETIC: Final[str] = "synthetic"

# The sentence that travels with the weights. Written into every bundle whose
# training set contained no annotated real artifact, so a consumer cannot pick up
# the model without also picking up what is unknown about it.
SYNTHETIC_CAVEAT: Final[str] = (
    "Fitted on synthetic artifacts composited into this cohort's own clean tissue, "
    "plus the freezing damage each canvas already carried, measured per pixel. The "
    "validation slides are disjoint from training at patient level, so the reported "
    "Dice is a real held-out score ON SIMULATED DAMAGE. It is NOT accuracy on real "
    "artifacts: do not report it as one, and do not compare it with a score another "
    "model earned on expert annotations. "
    "Detection on real damage is measured separately, by "
    "'frozenqc artifactseg benchmark', against 120 tiles each graded by three judges "
    "blind to the model. Read the HELD-OUT row of that report: the benchmark was "
    "drawn at random across the cohort and most of its patients are in the training "
    "split. That figure is a multi-judge consensus, not an expert reading, and it "
    "is not clinical accuracy either."
)


@dataclass(frozen=True, slots=True)
class ExportRequest:
    """The geometry and identity an export is written with.

    Primitive-only by design: this module never learns what ``AppConfig`` is, so
    the factory translates configuration into this and the export stays testable
    without one.

    Attributes:
        name: Bundle directory name (e.g. ``"unet-effnetb0"``).
        architecture: Registered architecture the weights were fitted with.
        tileSize: Square tile side, in pixels, the model was trained on.
        trainingMpp: Microns per pixel those tiles were read at.
        screenMpp: Ladder screening resolution.
        candidateMpp: Ladder assembly resolution.
        overlap: Tile overlap fraction used at inference.
        poolStages: Encoder stages pooled to form a patch embedding.
    """

    name: str
    architecture: str
    tileSize: int
    trainingMpp: float
    screenMpp: float
    candidateMpp: float
    overlap: float
    poolStages: tuple[int, ...] = DEFAULT_POOL_STAGES


@dataclass(frozen=True, slots=True)
class ModelBundle:
    """The identity card of an exported model.

    Everything needed to rebuild the network, feed it correctly, know how good it
    is and know what that number does and does not mean.

    Attributes:
        name: Bundle name, unique within the bundle root.
        directory: Where the bundle lives. Not serialised; set on read.
        format: Bundle format version.
        createdAt: UTC ISO-8601 timestamp of the export.
        gitCommit: Source commit the export ran at, or ``"unknown"``.
        architecture: Registered architecture name.
        decoder: The ``segmentation_models_pytorch`` class used.
        encoder: The encoder identifier that class was built with.
        parameters: Total parameter count.
        classNames: The class vocabulary, in index order.
        ignoreIndex: Label value meaning "unlabelled" in training masks.
        tileSize: Tile side, in pixels, the model was fitted on.
        trainingMpp: Microns per pixel those tiles were read at.
        screenMpp: Ladder screening resolution.
        candidateMpp: Ladder assembly resolution.
        overlap: Inference tile overlap fraction.
        mean: Per-channel normalisation mean the model was trained with.
        std: Per-channel normalisation standard deviation.
        embeddingDim: Width of the pooled patch embedding this bundle exposes.
        pooling: How encoder stages are reduced to that embedding.
        poolStages: Which encoder stages are pooled.
        stageChannels: Channel count of each pooled stage, deepest last.
        weightsVersion: Stable identifier of these exact weights. Any change to
            the weights must change this string, because the embedding cache is
            keyed by it.
        weightsSha256: Digest of the weights file, so corruption is detectable.
        experimentId: The training run these weights came from.
        bestEpoch: Epoch the exported weights were saved at.
        bestMacroDice: Validation macro Dice at that epoch.
        perClassDice: Per-class validation Dice at that epoch.
        trainTiles: Training tiles the run used.
        validationTiles: Validation tiles the run used.
        annotatedTiles: Tiles carrying human-drawn or human-reviewed labels.
        supervision: Where the labels came from (``"synthetic"`` here).
        caveat: What the reported score does not establish.
    """

    name: str
    directory: Path
    format: int
    createdAt: str
    gitCommit: str
    architecture: str
    decoder: str
    encoder: str
    parameters: int
    classNames: tuple[str, ...]
    ignoreIndex: int
    tileSize: int
    trainingMpp: float
    screenMpp: float
    candidateMpp: float
    overlap: float
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    embeddingDim: int
    pooling: str
    poolStages: tuple[int, ...]
    stageChannels: tuple[int, ...]
    weightsVersion: str
    weightsSha256: str
    experimentId: str
    bestEpoch: int
    bestMacroDice: float
    perClassDice: Mapping[str, float]
    trainTiles: int
    validationTiles: int
    annotatedTiles: int
    supervision: str
    caveat: str

    @property
    def weightsPath(self) -> Path:
        """Return the path of the weights file."""
        return self.directory / WEIGHTS_FILENAME

    @property
    def classCount(self) -> int:
        """Return the size of the class vocabulary."""
        return len(self.classNames)

    def toDict(self) -> dict[str, Any]:
        """Return the JSON record written to ``metadata.json``."""
        return {
            "format": self.format,
            "name": self.name,
            "createdAt": self.createdAt,
            "gitCommit": self.gitCommit,
            "architecture": {
                "name": self.architecture,
                "decoder": self.decoder,
                "encoder": self.encoder,
                "parameters": self.parameters,
            },
            "classes": {
                "names": list(self.classNames),
                "count": self.classCount,
                "ignoreIndex": self.ignoreIndex,
            },
            "input": {
                "tileSize": self.tileSize,
                "mpp": self.trainingMpp,
                "mean": list(self.mean),
                "std": list(self.std),
                "layout": "(B, H, W, 3) uint8 RGB",
            },
            "ladder": {
                "screenMpp": self.screenMpp,
                "candidateMpp": self.candidateMpp,
                "fineMpp": self.trainingMpp,
                "overlap": self.overlap,
            },
            "features": {
                "embeddingDim": self.embeddingDim,
                "pooling": self.pooling,
                "stages": list(self.poolStages),
                "stageChannels": list(self.stageChannels),
            },
            "training": {
                "experimentId": self.experimentId,
                "bestEpoch": self.bestEpoch,
                "bestMacroDice": self.bestMacroDice,
                "perClassDice": dict(self.perClassDice),
                "trainTiles": self.trainTiles,
                "validationTiles": self.validationTiles,
            },
            "supervision": {
                "provenance": self.supervision,
                "annotatedTiles": self.annotatedTiles,
                "caveat": self.caveat,
            },
            "weights": {
                "file": WEIGHTS_FILENAME,
                "sha256": self.weightsSha256,
                "weightsVersion": self.weightsVersion,
            },
        }

    @classmethod
    def fromDict(cls, record: Mapping[str, Any], directory: Path) -> ModelBundle:
        """Rebuild a bundle from its JSON record.

        Args:
            record: The parsed ``metadata.json``.
            directory: The directory it was read from.

        Returns:
            The reconstructed bundle.

        Raises:
            ResearchPlatformError: If the format is not the one this build
                writes, or a required section is missing.
        """
        version = int(record.get("format", 0))
        if version != EXPORT_FORMAT:
            raise ResearchPlatformError(
                f"{directory} is a format-{version} model bundle; this build reads "
                f"format {EXPORT_FORMAT}. Re-export it with 'frozenqc artifactseg export'."
            )
        try:
            architecture = record["architecture"]
            classes = record["classes"]
            inputs = record["input"]
            ladder = record["ladder"]
            features = record["features"]
            training = record["training"]
            supervision = record["supervision"]
            weights = record["weights"]
            return cls(
                name=str(record["name"]),
                directory=directory,
                format=version,
                createdAt=str(record.get("createdAt", "")),
                gitCommit=str(record.get("gitCommit", "unknown")),
                architecture=str(architecture["name"]),
                decoder=str(architecture.get("decoder", "")),
                encoder=str(architecture.get("encoder", "")),
                parameters=int(architecture.get("parameters", 0)),
                classNames=tuple(str(name) for name in classes["names"]),
                ignoreIndex=int(classes.get("ignoreIndex", IGNORE_INDEX)),
                tileSize=int(inputs["tileSize"]),
                trainingMpp=float(inputs["mpp"]),
                screenMpp=float(ladder["screenMpp"]),
                candidateMpp=float(ladder["candidateMpp"]),
                overlap=float(ladder.get("overlap", 0.0)),
                mean=_triple(inputs["mean"]),
                std=_triple(inputs["std"]),
                embeddingDim=int(features["embeddingDim"]),
                pooling=str(features.get("pooling", POOL_GAP_MULTISCALE)),
                poolStages=tuple(int(stage) for stage in features["stages"]),
                stageChannels=tuple(int(width) for width in features.get("stageChannels", ())),
                weightsVersion=str(weights["weightsVersion"]),
                weightsSha256=str(weights.get("sha256", "")),
                experimentId=str(training.get("experimentId", "")),
                bestEpoch=int(training.get("bestEpoch", -1)),
                bestMacroDice=float(training.get("bestMacroDice", float("nan"))),
                perClassDice={
                    str(key): float(value)
                    for key, value in dict(training.get("perClassDice", {})).items()
                },
                trainTiles=int(training.get("trainTiles", 0)),
                validationTiles=int(training.get("validationTiles", 0)),
                annotatedTiles=int(supervision.get("annotatedTiles", 0)),
                supervision=str(supervision.get("provenance", SUPERVISION_SYNTHETIC)),
                caveat=str(supervision.get("caveat", "")),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ResearchPlatformError(
                f"{directory / METADATA_FILENAME} is not a readable model bundle: {error}."
            ) from error


def _triple(values: Sequence[Any]) -> tuple[float, float, float]:
    """Return a three-channel statistic, refusing anything else."""
    numbers = tuple(float(value) for value in values)
    if len(numbers) != 3:
        raise ValueError(f"expected three channel values, got {len(numbers)}")
    return numbers[0], numbers[1], numbers[2]


def bundleRoot(cacheDir: Path) -> Path:
    """Return the directory exported bundles live in.

    Args:
        cacheDir: Root reusable-cache directory (``paths.cacheDir``).
    """
    return cacheDir / FOUNDATION_MODELS_DIRNAME / BUNDLE_DIRNAME


def bundlePath(cacheDir: Path, name: str) -> Path:
    """Return the directory of one named bundle."""
    return bundleRoot(cacheDir) / name


def listBundles(cacheDir: Path) -> tuple[ModelBundle, ...]:
    """Return every readable bundle under the cache, by name.

    Unreadable directories are logged and skipped rather than failing the
    listing: one corrupt bundle should not hide the others.
    """
    root = bundleRoot(cacheDir)
    if not root.is_dir():
        return ()
    bundles: list[ModelBundle] = []
    for directory in sorted(root.iterdir()):
        if not (directory / METADATA_FILENAME).is_file():
            continue
        try:
            bundles.append(readBundle(directory))
        except ResearchPlatformError as error:
            _logger.warning("Skipping %s: %s", directory.name, error)
    return tuple(bundles)


def readBundle(directory: Path) -> ModelBundle:
    """Read a bundle's metadata without loading its weights.

    Args:
        directory: The bundle directory.

    Returns:
        The parsed bundle.

    Raises:
        ResearchPlatformError: If the metadata is missing or unreadable.
    """
    path = directory / METADATA_FILENAME
    if not path.is_file():
        raise ResearchPlatformError(
            f"No model bundle at {directory}: {METADATA_FILENAME} is missing. "
            "Export one with 'frozenqc artifactseg export'."
        )
    try:
        record = json.loads(path.read_text(encoding=TEXT_ENCODING))
    except (OSError, json.JSONDecodeError) as error:
        raise ResearchPlatformError(f"Could not read {path}: {error}.") from error
    return ModelBundle.fromDict(record, directory)


def exportModel(
    checkpointPath: Path,
    destination: Path,
    request: ExportRequest,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    runRecord: Mapping[str, Any] | None = None,
) -> ModelBundle:
    """Write a portable bundle from a training checkpoint.

    The weights are re-serialised on their own, in ``float32``, with the
    optimiser, scheduler and scaler state dropped: a resume needs those and a
    consumer does not, and carrying them would multiply the size of a file whose
    whole purpose is to be copied around.

    They are loaded into a freshly built network before being written, which is
    not ceremony -- it is the check that the checkpoint and the declared
    architecture actually agree. A state dictionary loaded loosely into the wrong
    network produces a model that runs and is wrong, and exporting one would
    propagate that silently into every consumer.

    Args:
        checkpointPath: A ``best.pt`` written by ``frozenqc artifactseg train``.
        destination: Directory to write the bundle into. Created if absent, and
            overwritten if it already holds a bundle.
        request: Geometry and identity to record.
        mean: Per-channel normalisation mean used in training.
        std: Per-channel normalisation standard deviation used in training.
        runRecord: The run's parsed ``run.json``, when available, for the dataset
            counts the checkpoint does not carry. Absence is not an error; the
            counts are then reported as zero.

    Returns:
        The bundle that was written.

    Raises:
        ResearchPlatformError: If the checkpoint is missing, unreadable, or does
            not fit the declared architecture.
    """
    import torch

    from frozenqc.artifactseg.architectures import parameterCount, specOf

    if not checkpointPath.is_file():
        raise ResearchPlatformError(
            f"No checkpoint at {checkpointPath}. Train a model with "
            "'frozenqc artifactseg train' before exporting one."
        )
    try:
        payload = torch.load(checkpointPath, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, EOFError) as error:
        raise ResearchPlatformError(f"Could not read {checkpointPath}: {error}.") from error

    state = payload.get("model", payload)
    model = _buildAndLoad(request.architecture, state, checkpointPath)
    stageChannels = _stageChannels(model, request.tileSize, request.poolStages)
    embeddingDim = int(sum(stageChannels))
    spec = specOf(request.architecture)

    destination.mkdir(parents=True, exist_ok=True)
    weightsPath = destination / WEIGHTS_FILENAME
    torch.save(
        {
            "format": EXPORT_FORMAT,
            "architecture": request.architecture,
            "classes": list(CLASS_NAMES),
            "model": {key: value.to(torch.float32) for key, value in model.state_dict().items()},
        },
        weightsPath,
    )

    record = dict(runRecord or {})
    bestEpoch, bestDice, perClassDice = _bestRecord(payload, tuple(record.get("history", ())))
    digest = hashFile(weightsPath)
    dataset = dict(record.get("dataset", {}))
    bundle = ModelBundle(
        name=request.name,
        directory=destination,
        format=EXPORT_FORMAT,
        createdAt=datetime.now(UTC).isoformat(),
        gitCommit=captureGitCommit(),
        architecture=request.architecture,
        decoder=spec.decoder,
        encoder=spec.encoder,
        parameters=parameterCount(model),
        classNames=tuple(CLASS_NAMES),
        ignoreIndex=IGNORE_INDEX,
        tileSize=request.tileSize,
        trainingMpp=request.trainingMpp,
        screenMpp=request.screenMpp,
        candidateMpp=request.candidateMpp,
        overlap=request.overlap,
        mean=mean,
        std=std,
        embeddingDim=embeddingDim,
        pooling=POOL_GAP_MULTISCALE,
        poolStages=tuple(request.poolStages),
        stageChannels=stageChannels,
        weightsVersion=_weightsVersion(request.name, digest),
        weightsSha256=digest,
        experimentId=str(payload.get("experimentId", "")),
        bestEpoch=bestEpoch,
        bestMacroDice=bestDice,
        perClassDice=perClassDice,
        trainTiles=int(dataset.get("trainTiles", 0)),
        validationTiles=int(dataset.get("validationTiles", 0)),
        annotatedTiles=int(dataset.get("trainAnnotated", 0))
        + int(dataset.get("validationAnnotated", 0)),
        supervision=SUPERVISION_SYNTHETIC,
        caveat=SYNTHETIC_CAVEAT,
    )
    (destination / METADATA_FILENAME).write_text(
        json.dumps(bundle.toDict(), indent=2) + "\n", encoding=TEXT_ENCODING
    )
    _logger.info(
        "Exported %s to %s (%.1f MB, %d-d embedding, macro Dice %.4f at epoch %d).",
        request.architecture,
        destination,
        weightsPath.stat().st_size / 1e6,
        embeddingDim,
        bestDice,
        bestEpoch,
    )
    _logger.warning("Supervision recorded in the bundle: %s", SYNTHETIC_CAVEAT)
    return bundle


def loadExportedModel(directory: Path, device: str = "cpu") -> tuple[Any, ModelBundle]:
    """Load an exported bundle into an evaluation-mode network.

    Args:
        directory: The bundle directory.
        device: Torch device string to move the network to.

    Returns:
        The loaded network and the bundle it came from.

    Raises:
        ResearchPlatformError: If the bundle or its weights cannot be loaded.
    """
    import torch

    bundle = readBundle(directory)
    if not bundle.weightsPath.is_file():
        raise ResearchPlatformError(
            f"{directory} has metadata but no {WEIGHTS_FILENAME}; the bundle is incomplete."
        )
    try:
        payload = torch.load(bundle.weightsPath, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, EOFError) as error:
        raise ResearchPlatformError(f"Could not read {bundle.weightsPath}: {error}.") from error
    model = _buildAndLoad(bundle.architecture, payload["model"], bundle.weightsPath)
    _logger.info(
        "Loaded model bundle %s on %s (%s, %d classes, %d px at %.2f um/px).",
        bundle.name,
        device,
        bundle.architecture,
        bundle.classCount,
        bundle.tileSize,
        bundle.trainingMpp,
    )
    return model.eval().to(device), bundle


def poolEncoderFeatures(features: Sequence[Any], stages: Sequence[int]) -> Any:
    """Reduce encoder feature maps to one embedding per patch.

    Each selected stage is globally average-pooled over its spatial extent and
    the results are concatenated, deepest last, giving a fixed-width vector
    whatever the input size.

    Args:
        features: The encoder's per-stage outputs, each ``(B, C, H, W)``.
        stages: Indices into ``features`` to pool.

    Returns:
        A ``(B, sum(C))`` tensor.

    Raises:
        ResearchPlatformError: If a stage index is out of range.
    """
    import torch

    pooled = []
    for stage in stages:
        if not 0 <= stage < len(features):
            raise ResearchPlatformError(
                f"Encoder stage {stage} does not exist; the encoder returned "
                f"{len(features)} stages."
            )
        pooled.append(features[stage].mean(dim=(2, 3)))
    return torch.cat(pooled, dim=1)


def _buildAndLoad(architecture: str, state: Mapping[str, Any], source: Path) -> Any:
    """Build the architecture, load ``state`` into it, and put it in eval mode.

    **The eval call is load-bearing, not hygiene.** ``buildModel`` returns a model
    in train mode, and this bundle is measured before it is written:
    :func:`_stageChannels` pushes a zero tensor through the encoder to read its
    stage widths. In train mode every BatchNorm on that path recomputes its
    statistics from that batch and folds them into ``running_mean`` and
    ``running_var`` -- statistics of a tensor of zeros -- then increments
    ``num_batches_tracked``. ``torch.inference_mode`` does not prevent it; it
    suppresses autograd, not the buffer update.

    The bundle written before this fix carried exactly that damage: all 243
    learned parameters identical to the checkpoint, and 144 encoder buffers
    different, ``num_batches_tracked`` reading 35114 against the checkpoint's
    35113, with ``running_var`` pulled up to 48.9 toward zero by one momentum
    step. The corrupted part is the encoder, which is the part the ``FrozenSeg``
    extractor uses, so every feature it produced was scaled by the wrong
    normalisation and nothing announced it.
    """
    from frozenqc.artifactseg.architectures import buildModel

    model = buildModel(architecture, classes=CLASS_COUNT, pretrained=False)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ResearchPlatformError(
            f"The weights in {source} do not fit architecture {architecture!r}: "
            f"{len(missing)} missing and {len(unexpected)} unexpected tensors. They were "
            "almost certainly fitted with a different architecture; use the one recorded "
            "in the run's run.json."
        )
    model.eval()
    return model


def _stageChannels(model: Any, tileSize: int, stages: Sequence[int]) -> tuple[int, ...]:
    """Return the channel width of each pooled stage, measured rather than assumed.

    Run rather than read off a table because the stage widths an
    ``smp`` encoder exposes are an implementation detail that differs between
    encoder families -- this one returns the input tensor as its first stage --
    and a bundle that mis-stated its own embedding width would be discovered only
    when a cache full of wrongly-sized vectors failed validation.
    """
    import torch

    with torch.inference_mode():
        features = model.encoder(torch.zeros(1, 3, tileSize, tileSize))
    widths = []
    for stage in stages:
        if not 0 <= stage < len(features):
            raise ResearchPlatformError(
                f"Encoder stage {stage} does not exist; {len(features)} stages were returned."
            )
        widths.append(int(features[stage].shape[1]))
    return tuple(widths)


def _bestRecord(
    payload: Mapping[str, Any], history: Sequence[Mapping[str, Any]] = ()
) -> tuple[int, float, dict[str, float]]:
    """Return ``(epoch, macroDice, perClassDice)`` describing the saved weights.

    **The checkpoint's own ``best``/``bestEpoch`` are authoritative and scanning
    its history is not.** ``best.pt`` is written *inside* the branch that decided
    this epoch is the best, before that epoch's record has been appended, so the
    history it carries always stops one epoch short of the weights beside it.
    Taking the maximum over that history therefore describes the previous best,
    not the one on disk -- observed once as a bundle reporting 0.9276 at epoch 34
    for weights that were epoch 36's 0.9284. The weights were right and the label
    was wrong, which is the worst of the two ways to be wrong.

    The scalar fields are set at save time and name exactly the epoch whose
    weights are being written, so they are used first. The history is consulted
    only for the per-class detail, and the run record's copy is preferred because
    it is complete.

    Args:
        payload: The checkpoint.
        history: A fuller epoch history, when one is available (the run record's).

    Returns:
        The epoch, its macro Dice, and its per-class Dice.
    """
    records = [dict(record) for record in (history or payload.get("history", ()))]
    epoch = payload.get("bestEpoch")
    score = payload.get("best")
    if epoch is not None and score is not None and math.isfinite(float(score)):
        return int(epoch), float(score), _perClassAt(records, int(epoch))
    scored = [record for record in records if record.get("macroDice") is not None]
    if not scored:
        return int(epoch) if epoch is not None else -1, float("nan"), {}
    best = max(scored, key=lambda record: float(record["macroDice"]))
    return int(best.get("epoch", -1)), float(best["macroDice"]), _perClassAt(records, best["epoch"])


def _perClassAt(records: Sequence[Mapping[str, Any]], epoch: int) -> dict[str, float]:
    """Return the per-class Dice recorded at ``epoch``, or nothing if absent.

    Absent is reported as absent rather than filled in from a neighbouring epoch:
    per-class numbers attributed to the wrong epoch would be worse than none.
    """
    for record in records:
        if int(record.get("epoch", -1)) == int(epoch):
            return {
                str(key): float(value)
                for key, value in dict(record.get("perClassDice", {})).items()
            }
    return {}


def _weightsVersion(name: str, digest: str) -> str:
    """Return the cache key identifying these exact weights.

    The digest is part of it because the embedding cache is keyed by this string:
    re-exporting a better model under the same name must invalidate vectors
    produced by the older one, and only the content can decide that.
    """
    return f"{BUNDLE_DIRNAME}/{name}@{digest[:12]}"
