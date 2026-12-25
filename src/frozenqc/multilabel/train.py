"""Fitting the FrozenQC model."""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import platform
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from frozenqc.artifact.reader import readSlideAtMpp
from frozenqc.artifactseg.cleanpool import CleanTileScreen
from frozenqc.artifactseg.dataset import SlideAccess, TileSpec, cleanTileSpecs
from frozenqc.artifactseg.factory import buildAugmenter, buildCleanPoolStore, screenOf
from frozenqc.artifactseg.synthetic import CompositionPolicy
from frozenqc.artifactseg.training import standardise
from frozenqc.config.models import AppConfig
from frozenqc.core.constants import TEXT_ENCODING
from frozenqc.core.exceptions import ConfigurationError, DataIntegrityError
from frozenqc.data.slides import SlideRecord, indexSlides
from frozenqc.data.splits import CohortSplit, loadSplit
from frozenqc.multilabel.context import coarsen, contextFor, noContext
from frozenqc.multilabel.dataset import (
    CANVAS_VIEWS,
    SOURCE_WILD,
    CanvasBatch,
    CanvasDataset,
    EpochSampler,
    LabelSources,
    ThreadedLoader,
    ViewFeed,
    ZoomPlan,
)
from frozenqc.multilabel.doubt import MAP_MPP as DOUBT_MAP_MPP
from frozenqc.multilabel.foldmaps import MAP_MPP as FOLD_MAP_MPP
from frozenqc.multilabel.foldmaps import FoldParameters, foldMapKey
from frozenqc.multilabel.fusion import (
    CANVAS_MPP,
    Evidence,
    WideCanvases,
    canvasEvidence,
    crossValidate,
    fitFusion,
    zoomKey,
)
from frozenqc.multilabel.icemaps import MAP_MPP as ICE_MAP_MPP
from frozenqc.multilabel.icemaps import iceMapKey
from frozenqc.multilabel.inkmaps import MAP_MPP as INK_MAP_MPP
from frozenqc.multilabel.inkmaps import InkParameters, inkMapKey
from frozenqc.multilabel.labelmaps import LabelMapStore
from frozenqc.multilabel.losses import (
    MultiLabelLoss,
    consistencyLoss,
    positiveWeightsFrom,
    teacherLoss,
    unpack,
)
from frozenqc.multilabel.metrics import (
    ChannelMetrics,
    HistogramAccumulator,
    bestThresholds,
    channelMetrics,
    fitTemperatures,
    macro,
    patientInterval,
)
from frozenqc.multilabel.model import FrozenQcNet, buildFromSettings
from frozenqc.multilabel.reference import ReferenceStore
from frozenqc.multilabel.targets import MultiLabelCompositor
from frozenqc.multilabel.taxonomy import CHANNEL_COUNT, CHANNEL_NAMES, CLASSES
from frozenqc.multilabel.views import MAX_ENLARGEMENT, ViewReader
from frozenqc.training.amp import buildAmp
from frozenqc.utils.environment import captureGitCommit
from frozenqc.utils.hashing import hashMapping
from frozenqc.utils.logging import getLogger
from frozenqc.utils.seeding import seedEverything
from frozenqc.wsi.magnification import nativeMppOf
from frozenqc.wsi.reader import OpenSlideReader

_logger = getLogger(__name__)

TARGET_NAMES = (*CHANNEL_NAMES, "iceVoid")
# An epoch number no run reaches, so the tiles used to measure class frequencies
# are not tiles the model is about to be shown.
_FREQUENCY_EPOCH = 1_000_000
_FREQUENCY_BATCHES = 40
_WARMUP_SHARE = 0.05
# The averaged network has to become useful before others are asked to agree with it.
_STEADY_FROM = 0.1
_STEADY_FULL = 0.35
# What is left of the teacher's weight at the end of training.
_TEACHER_LEFT = 0.25
# Raised whenever drawing or labelling changes, so that no result is compared with one
# made from different pictures.
_DRAWING_VERSION = 4
# Enlarged views would need slides scanned at 40x, which most are not.
_CLOSEST_VALIDATION = CANVAS_MPP


def buildNetwork(config: AppConfig) -> FrozenQcNet:
    """Return the configured network, on the CPU."""
    settings = config.multilabel
    network = buildFromSettings(dataclasses.asdict(settings), settings.pretrained and not settings.initFrom)
    if settings.initFrom:
        count = network.startFrom(Path(settings.initFrom))
        _logger.info("Took %d tensors from %s.", count, settings.initFrom)
    return network


def buildCompositor(config: AppConfig) -> MultiLabelCompositor:
    """Return the training-canvas compositor."""
    inherited = config.artifactSeg
    screen: CleanTileScreen = screenOf(inherited)
    policy = CompositionPolicy(
        weights=dict(config.multilabel.drawWeights),
        minArtifacts=inherited.syntheticMinArtifacts,
        maxArtifacts=inherited.syntheticMaxArtifacts,
        cleanFraction=inherited.syntheticCleanFraction,
    )
    return MultiLabelCompositor(policy, screen, config.multilabel.voids)


def buildIceMaps(config: AppConfig) -> LabelMapStore:
    """Return the store of ice labels for wide views."""
    key = iceMapKey(screenOf(config.artifactSeg), config.multilabel.voids)
    return LabelMapStore(config.paths.cacheDir / "multilabel" / "icemaps" / key, ICE_MAP_MPP)


def buildFoldMaps(config: AppConfig) -> LabelMapStore:
    """Return the store of folds measured on real slides."""
    key = foldMapKey(FoldParameters())
    return LabelMapStore(config.paths.cacheDir / "multilabel" / "foldmaps" / key, FOLD_MAP_MPP)


def buildInkMaps(config: AppConfig) -> LabelMapStore:
    """Return the store of coloured ink measured on real slides."""
    key = inkMapKey(InkParameters())
    return LabelMapStore(config.paths.cacheDir / "multilabel" / "inkmaps" / key, INK_MAP_MPP)


def buildDoubtMaps(config: AppConfig) -> LabelMapStore:
    """Return the store of an earlier model's claims about untouched slides."""
    return LabelMapStore(config.paths.cacheDir / "multilabel" / "doubtmaps", DOUBT_MAP_MPP)


def buildReferences(config: AppConfig, access: dict[str, SlideAccess]) -> ReferenceStore:
    """Return the slides' own colours, measuring those that are missing."""
    store = ReferenceStore(config.paths.cacheDir / "multilabel" / "references.json")

    def overview(slideId: str) -> np.ndarray:
        with OpenSlideReader().open(access[slideId].path) as handle:
            return readSlideAtMpp(handle, 16.0, 2)[0]

    measured = store.measure(access, overview, config.multilabel.loaderThreads)
    if measured:
        _logger.info("Measured the colours of %d slides.", measured)
    return store


def labelSources(config: AppConfig, access: dict[str, SlideAccess]) -> LabelSources:
    """Return everything that was measured on the real slides."""
    return LabelSources(
        buildIceMaps(config), buildFoldMaps(config), buildInkMaps(config), buildDoubtMaps(config),
        buildReferences(config, access),
    )


def validationZooms(config: AppConfig) -> tuple[float, ...]:
    """Return the zooms validation views are fixed at."""
    return tuple(zoom for zoom in config.multilabel.trainZooms if zoom >= _CLOSEST_VALIDATION)


def armSpecs(
    config: AppConfig, split: CohortSplit, arm: str
) -> tuple[tuple[TileSpec, ...], dict[str, SlideAccess]]:
    """Return the mined tiles of one arm and how to read their slides.

    Raises:
        DataIntegrityError: If the arm has no mined tile.
    """
    members = split.patients(arm)
    slides = indexSlides(config.paths.slideRoots).bySlideId()
    store = buildCleanPoolStore(config)
    records: dict[str, dict[str, Any]] = {}
    access: dict[str, SlideAccess] = {}
    for slideId in store.slideIdsWithTiles():
        slide = slides.get(slideId)
        if slide is None or slide.patientId not in members:
            continue
        record = store.load(slideId)
        if record is None:
            continue
        records[slideId] = record
        access[slideId] = SlideAccess(
            slideId, slide.patientId, slide.slidePath, float(record["nativeMpp"])
        )
    specs = cleanTileSpecs(
        records,
        {slideId: item.patientId for slideId, item in access.items()},
        config.multilabel.tilesPerSlide,
    )
    if not specs:
        raise DataIntegrityError(f"No mined tiles for the {arm} arm. Run 'frozenqc mine' first.")
    return specs, access


def spreadOverPatients(specs: tuple[TileSpec, ...], count: int, seed: int) -> tuple[TileSpec, ...]:
    """Choose a fixed subset that gives every patient the same share where possible."""
    if count <= 0 or count >= len(specs):
        return specs
    rng = np.random.default_rng(seed)
    byPatient: dict[str, list[TileSpec]] = {}
    for spec in specs:
        byPatient.setdefault(spec.patientId, []).append(spec)
    queues = [list(rng.permutation(len(items))) for items in byPatient.values()]
    groups = list(byPatient.values())
    chosen: list[TileSpec] = []
    while len(chosen) < count:
        for group, queue in zip(groups, queues, strict=True):
            if queue and len(chosen) < count:
                chosen.append(group[queue.pop()])
    return tuple(sorted(chosen, key=lambda spec: (spec.slideId, spec.y, spec.x)))


def wildSlides(config: AppConfig, split: CohortSplit) -> list[SlideRecord]:
    """Return one slide per patient of those no artifact can be drawn into.

    They are too damaged for it: the worst slides there are, and until now training
    never met them. Patients of the graded tiles stay out, and so do slides scanned too
    coarsely to measure single voids on.
    """
    graded = config.paths.outputsDir / "artifactseg" / "benchmark" / "blind-120" / "manifest.json"
    kept = set()
    if graded.is_file():
        kept = {tile["patientId"] for tile in json.loads(graded.read_text(encoding=TEXT_ENCODING))["tiles"]}
    usable = set(buildCleanPoolStore(config).slideIdsWithTiles())
    members = (split.patients("train") | split.patients("unused")) - kept
    chosen: dict[str, SlideRecord] = {}
    for slide in indexSlides(config.paths.slideRoots).slides:
        if slide.patientId not in members or slide.slideId in usable or slide.patientId in chosen:
            continue
        with OpenSlideReader().open(slide.slidePath) as handle:
            resolved = nativeMppOf(handle.metadata)
        if resolved is not None and resolved[0] <= config.multilabel.mpp * MAX_ENLARGEMENT:
            chosen[slide.patientId] = slide
    return list(chosen.values())


def wildSpecs(config: AppConfig, split: CohortSplit) -> tuple[tuple[TileSpec, ...], dict[str, SlideAccess]]:
    """Return positions on the heavily damaged slides. Only what is measured there is labelled."""
    folds, ice = buildFoldMaps(config), buildIceMaps(config)
    specs: list[TileSpec] = []
    access: dict[str, SlideAccess] = {}
    for slide in wildSlides(config, split):
        if not (folds.has(slide.slideId) and ice.has(slide.slideId)):
            continue
        with OpenSlideReader().open(slide.slidePath) as handle:
            native = nativeMppOf(handle.metadata)[0]
            glance = cv2.cvtColor(handle.thumbnail(1024), cv2.COLOR_RGB2GRAY)
            width = handle.metadata.levelDimensions[0][0]
        ys, xs = np.nonzero(cv2.blur((glance < 225).astype(np.float32), (9, 9)) > 0.5)
        if not xs.size:
            continue
        rng = np.random.default_rng([config.multilabel.seed, len(access)])
        scale = width / glance.shape[1]
        for pick in rng.integers(0, xs.size, config.multilabel.wildTilesPerSlide):
            place = (int(xs[pick] * scale), int(ys[pick] * scale))
            specs.append(TileSpec(slide.slideId, slide.patientId, *place, SOURCE_WILD))
        access[slide.slideId] = SlideAccess(slide.slideId, slide.patientId, slide.slidePath, float(native))
    return tuple(specs), access


def buildCanvases(config: AppConfig, split: CohortSplit, arm: str, training: bool) -> CanvasDataset:
    """Return the canvases of one arm: fresh ones for training, fixed ones otherwise."""
    settings = config.multilabel
    specs, access = armSpecs(config, split, arm)
    if training:
        wild, wildAccess = wildSpecs(config, split)
        specs, access = specs + wild, {**access, **wildAccess}
        _logger.info("%d positions on %d heavily damaged slides join the training.", len(wild), len(wildAccess))
    else:
        count = settings.validationTiles // CANVAS_VIEWS**2
        specs = spreadOverPatients(specs, count, settings.seed)
        # Taken patient by patient, so that every zoom sees every patient.
        specs = tuple(sorted(specs, key=lambda spec: (spec.patientId, spec.y, spec.x, spec.slideId)))
    return CanvasDataset(
        specs,
        # Every loader thread has a reader of its own, so each keeps only a few open.
        ViewReader(OpenSlideReader(), access, maxOpen=8),
        buildCompositor(config),
        labelSources(config, access),
        settings.tileSize,
        # Held-out canvases get their own stream, so no drawing is shared with training.
        settings.seed if training else settings.seed + 1,
        ZoomPlan(settings.trainZooms, settings.zoomShares) if training else None,
        () if training else validationZooms(config),
        buildAugmenter(config.artifactSeg) if training else None,
    )


def loadFixedBatches(config: AppConfig, split: CohortSplit, arm: str) -> list[CanvasBatch]:
    """Build an arm's fixed canvases once and keep them in memory."""
    return list(ThreadedLoader(buildCanvases(config, split, arm, False), 2, config.multilabel.loaderThreads))


@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class Views:
    """Close views cut from canvases, ready for the network."""

    images: torch.Tensor
    present: torch.Tensor
    known: torch.Tensor
    zooms: torch.Tensor
    references: torch.Tensor
    canvasOf: tuple[int, ...]
    corners: tuple[tuple[int, int], ...]


def cutViews(
    batch: CanvasBatch, corners: Sequence[tuple[int, int, int]], side: int, device: str
) -> Views:
    """Cut views out of canvases.

    Args:
        batch: The canvases.
        corners: ``(canvas, y, x)`` of every view.
        side: Side of a view.
        device: Torch device.
    """
    canvases = batch.canvases.to(device, non_blocking=True)
    targets = batch.targets.to(device, non_blocking=True)
    images = torch.stack([canvases[c, y : y + side, x : x + side] for c, y, x in corners])
    present, known = unpack(torch.stack([targets[c, y : y + side, x : x + side] for c, y, x in corners]))
    rows = torch.tensor([c for c, _, _ in corners])
    return Views(
        images, present, known, batch.mpp[rows].to(device), (batch.references[rows].float() / 255.0).to(device),
        tuple(c for c, _, _ in corners), tuple((y, x) for _, y, x in corners),
    )


@torch.no_grad()
def lookWider(network: Any, batch: CanvasBatch, views: Views, side: int, device: str, amp: Any) -> torch.Tensor:
    """Return what the network says about each close view when it looks from further away."""
    result = noContext(len(views.canvasOf), side, device)
    wide = [row for row, widening in enumerate(batch.widening) if widening]
    if not wide:
        return result
    zooms = torch.tensor([float(batch.mpp[row]) * batch.widening[row] for row in wide], device=device)
    references = (batch.references[wide].float() / 255.0).to(device)
    with amp.autocast():
        answers = network(
            standardise(batch.around[wide], device), zooms, references, noContext(len(wide), side, device)
        )
    for item, (row, (y, x)) in enumerate(zip(views.canvasOf, views.corners, strict=True)):
        if not batch.widening[row]:
            continue
        mpp, widening = float(batch.mpp[row]), batch.widening[row]
        said, step = coarsen(answers[wide.index(row)].float(), mpp * widening)
        # The wide view is centred on the canvas and reaches past it if it is wider.
        margin = (side * widening - CANVAS_VIEWS * side) / 2.0
        result[item] = contextFor(
            said, (margin + y) * mpp / step, (margin + x) * mpp / step, side * mpp / step, side
        )
    return result


@torch.no_grad()
def evaluateBatches(
    network: Any, batches: list[CanvasBatch], device: str, amp: Any
) -> dict[float, HistogramAccumulator]:
    """Score a network on prepared canvases, separately for every zoom."""
    network.eval()
    results: dict[float, HistogramAccumulator] = {}
    for batch in batches:
        side = batch.around.shape[1]
        for canvas in range(len(batch.patients)):
            corners = [(canvas, y * side, x * side) for y in range(CANVAS_VIEWS) for x in range(CANVAS_VIEWS)]
            views = cutViews(batch, corners, side, device)
            context = lookWider(network, batch, views, side, device, amp)
            with amp.autocast():
                logits = network(standardise(views.images, device), views.zooms, views.references, context)
            accumulator = results.setdefault(
                round(float(batch.mpp[canvas]), 4), HistogramAccumulator(TARGET_NAMES)
            )
            accumulator.update(
                torch.sigmoid(logits.float()), views.present, views.known, [batch.patients[canvas]] * len(corners)
            )
    return dict(sorted(results.items()))


def testCanvases(config: AppConfig, split: CohortSplit) -> WideCanvases:
    """Return the test canvases, on which every artifact occurs with many patients."""
    settings = config.multilabel
    specs, access = armSpecs(config, split, "validation")
    specs = spreadOverPatients(specs, settings.fusionCanvases, settings.seed + 2)
    return WideCanvases(
        # Patient by patient, so that the dealing gives each patient different artifacts.
        tuple(sorted(specs, key=lambda spec: (spec.patientId, spec.slideId, spec.y, spec.x))),
        ViewReader(OpenSlideReader(), access, maxOpen=4),
        buildCompositor(config),
        labelSources(config, access),
        config.paths.cacheDir,
        settings.seed + 2,
        {
            "voids": dataclasses.asdict(settings.voids),
            "screen": dataclasses.asdict(screenOf(config.artifactSeg)),
            "drawing": _DRAWING_VERSION,
            "folds": foldMapKey(FoldParameters()),
            "ink": inkMapKey(InkParameters()),
        },
        settings.zooms,
        settings.tileSize,
    )


def gatherEvidence(
    network: Any, canvases: WideCanvases, zooms: Sequence[float], tile: int, batch: int, device: str
) -> list[Evidence]:
    """View every test canvas with a network."""
    network.eval()
    evidence = []
    # Building a canvas takes over 1 GB, so three at a time and no more.
    for canvas in ThreadedLoader(canvases, 1, 3, join=lambda items: items[0], ahead=3):
        reference = torch.from_numpy(canvas.reference).to(device).float()[None] / 255.0

        def predict(
            images: torch.Tensor, zoom: float, context: torch.Tensor | None, reference: torch.Tensor = reference
        ) -> torch.Tensor:
            count = len(images)
            if context is None:
                context = noContext(count, images.shape[1], device)
            with torch.autocast(device, enabled=device == "cuda"):
                return network(
                    standardise(images, device), torch.full((count,), zoom, device=device),
                    reference.expand(count, -1, -1), context,
                ).float()

        evidence.append(canvasEvidence(predict, canvas, zooms, tile, batch, device))
    return evidence


def learnFusion(network: Any, config: AppConfig, split: CohortSplit, device: str) -> dict[str, Any]:
    """Learn how to combine the zooms on the test canvases, and measure what it brings.

    Returns:
        ``fusions`` by combination of zooms, and ``scores`` comparing every single zoom
        with the combination, each patient scored by weights learned without them.
    """
    settings = config.multilabel
    zooms = settings.zooms
    evidence = gatherEvidence(
        network, testCanvases(config, split), zooms, settings.tileSize, settings.batchSizeInference, device
    )
    # The whole range, the ranges left for coarser scans, and the closest view alone.
    ranges = [tuple(range(first, len(zooms))) for first in range(len(zooms))] + [(0,)]
    fusions = {}
    for rows in dict.fromkeys(ranges):
        chosen = [zooms[row] for row in rows]
        fusions[zoomKey(chosen)] = fitFusion(evidence, chosen, rows).toRecord()
    scores = {}
    for rows in dict.fromkeys([(row,) for row in range(len(zooms))] + [tuple(range(len(zooms)))]):
        chosen = [zooms[row] for row in rows]
        accumulator, thresholds = crossValidate(evidence, chosen, rows, TARGET_NAMES)
        scores[zoomKey(chosen)] = metricRecord(accumulator, thresholds)
    return {"fusions": fusions, "scores": scores, "canvases": len(evidence)}


def runIdentifier(config: AppConfig, split: CohortSplit) -> str:
    """Return a name derived from everything that decides the fitted weights."""
    settings = dataclasses.asdict(config.multilabel)
    for name in (
        "loaderThreads", "overlap", "outputMpp", "batchSizeInference", "readWorkers",
        "marginMicrons", "reviewEntropy", "writeProbabilities", "zooms",
        "fusionCanvases",
    ):
        settings.pop(name)
    digest = hashMapping(
        {
            "multilabel": settings,
            "screen": dataclasses.asdict(screenOf(config.artifactSeg)),
            "augmentation": dataclasses.asdict(buildAugmenter(config.artifactSeg).policy),
            "synthetic": [
                config.artifactSeg.syntheticCleanFraction,
                config.artifactSeg.syntheticMinArtifacts,
                config.artifactSeg.syntheticMaxArtifacts,
            ],
            "split": split.fingerprint,
            "drawing": _DRAWING_VERSION,
            "folds": foldMapKey(FoldParameters()),
            "ink": inkMapKey(InkParameters()),
            "taxonomyZooms": [item.zoom for item in CLASSES],
        }
    )
    encoder = settings["encoder"].split(".")[0].removeprefix("tu-").removeprefix("timm-").removeprefix("tf_")
    return f"{settings['decoder']}-{encoder}_{digest[:10]}"


def train(config: AppConfig, resume: bool = False) -> Path:
    """Fit the model and return its checkpoint directory.

    The checkpoint with the best mean average precision on the validation arm is
    kept. That arm is composed of drawn artifacts, so the score says how well the
    drawn artifacts were learned and nothing about accuracy on real ones.
    """
    settings = config.multilabel
    split = loadSplit()
    identifier = runIdentifier(config, split)
    directory = config.paths.checkpointsDir / "multilabel" / identifier
    directory.mkdir(parents=True, exist_ok=True)
    seedEverything(settings.seed, deterministic=config.reproducibility.deterministic)
    # Views are prepared side by side; each one stays on its own thread.
    cv2.setNumThreads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = buildAmp(True, device, "auto")
    started = time.time()
    # Read now, not at the end: a commit made during a long run is not the code that ran.
    commit = captureGitCommit()

    network = buildNetwork(config).to(device)
    history: list[dict[str, Any]] = []
    best, bestEpoch, first, finished = -1.0, -1, 0, False
    state: dict[str, Any] | None = None
    lastPath = directory / "last.pt"
    if resume and lastPath.is_file():
        state = torch.load(lastPath, map_location="cpu", weights_only=True)
        history, best, bestEpoch = state["history"], state["best"], state["bestEpoch"]
        first = state["epoch"] + 1
        commit = state.get("gitCommit", commit)
        finished = first >= settings.epochs or first - 1 - bestEpoch >= settings.patience
        _logger.info("Resuming %s after epoch %d%s.", identifier, first, ", training is complete" if finished else "")

    validation = loadFixedBatches(config, split, "validation")
    if not finished:
        best, bestEpoch = _fit(
            config, split, network, validation, directory, state, history, (first, best, bestEpoch), device, amp, commit
        )

    network.load_state_dict(
        torch.load(directory / "best.pt", map_location="cpu", weights_only=True)["model"]
    )
    final = evaluateBatches(network, validation, device, amp)
    # The canvases of the last step are large; nothing else should be in memory then.
    del validation
    single = {
        zoom: {
            "thresholds": bestThresholds(item.total()).tolist(),
            "temperatures": fitTemperatures(item.total()).tolist(),
        }
        for zoom, item in final.items()
    }
    trainingMinutes = (time.time() - started) / 60
    _logger.info("Learning to combine the zooms %s.", zoomKey(settings.zooms))
    fusion = learnFusion(network, config, split, device)
    record = {
        "identifier": identifier,
        "createdAt": datetime.now(UTC).isoformat(timespec="seconds"),
        "gitCommit": commit,
        "splitFingerprint": split.fingerprint,
        "settings": dataclasses.asdict(settings),
        "channels": list(TARGET_NAMES),
        "singleZoom": single,
        "fusions": fusion["fusions"],
        "bestEpoch": bestEpoch,
        "parameters": sum(p.numel() for p in network.parameters()),
        "trainingMinutes": trainingMinutes,
        "peakGpuGb": torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0,
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__,
            "numpy": np.__version__,
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "none",
        },
        "validationByZoom": {
            zoom: metricRecord(item, np.array(single[zoom]["thresholds"])) for zoom, item in final.items()
        },
        "fusionScores": fusion["scores"],
        "fusionCanvases": fusion["canvases"],
        "validationNote": "Drawn artifacts on real tissue: not a measure of accuracy on real artifacts. "
        "Scores by zoom use thresholds chosen on the same views and are optimistic. Fusion scores "
        "use weights and thresholds learned without the patient being scored.",
        "history": history,
    }
    (directory / "model.json").write_text(json.dumps(record, indent=1), encoding=TEXT_ENCODING)
    _logger.info("Wrote %s", directory)
    return directory


def _fit(
    config: AppConfig,
    split: CohortSplit,
    network: Any,
    validation: list[CanvasBatch],
    directory: Path,
    state: dict[str, Any] | None,
    history: list[dict[str, Any]],
    progress: tuple[int, float, int],
    device: str,
    amp: Any,
    commit: str,
) -> tuple[float, int]:
    """Run the epochs that are left and return the best score and its epoch.

    Two networks take part. One is trained; the other is its running average, which is
    steadier. The average gives the wide answers and the answers to stay consistent
    with, it is the one that is scored, and it is the one that is kept. A finished model
    may join as a teacher; it does not change.
    """
    settings = config.multilabel
    first, best, bestEpoch = progress
    side = settings.tileSize
    tiles = buildCanvases(config, split, "train", True)
    sampler = EpochSampler(tiles.specs, settings.tilesPerEpoch // settings.viewsPerCanvas, settings.seed)
    canvases = ThreadedLoader(
        tiles, 1, settings.loaderThreads, sampler, join=lambda items: items[0], ahead=settings.loaderThreads + 4
    )
    loader = ViewFeed(
        canvases, sampler, settings.batchSize, settings.viewsPerCanvas, settings.canvasesKept,
        settings.aimedViews, side, settings.seed,
    )
    _logger.info(
        "%s: %d training positions from %d patients, %d validation canvases.",
        directory.name, len(tiles), len({s.patientId for s in tiles.specs}),
        sum(len(batch.patients) for batch in validation),
    )
    weights = _measurePositiveWeights(loader, sampler, device, settings.positiveWeightCap)
    _logger.info("Positive weights: %s", _named(weights.tolist()))
    misses = torch.tensor([settings.missWeights.get(name, 0.5) for name in TARGET_NAMES])
    loss = MultiLabelLoss(
        weights, settings.diceWeight, settings.voidWeight if settings.voidHead else 0.0, misses
    ).to(device)
    pretrained = {id(parameter) for parameter in network.encoder.parameters()}
    optimizer = torch.optim.AdamW(
        [
            {"params": list(network.encoder.parameters()), "lr": settings.learningRate * settings.encoderRate},
            {"params": [p for p in network.parameters() if id(p) not in pretrained], "lr": settings.learningRate},
        ],
        weight_decay=settings.weightDecay,
    )
    steps = settings.epochs * len(loader)
    warmup = max(1, int(steps * _WARMUP_SHARE))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min(1.0, (step + 1) / warmup)
        * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, step / steps)))),
    )
    average = copy.deepcopy(network).eval().requires_grad_(False)
    teacher = None
    if settings.teacher and settings.teacherWeight:
        teacher = loadModel(Path(settings.teacher), device)[0].requires_grad_(False)
        teacher.to(memory_format=torch.channels_last)
        _logger.info("Learning from the answers of %s as well.", Path(settings.teacher).name)
    if state is not None:
        network.load_state_dict(state["trained"])
        average.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
    network.to(memory_format=torch.channels_last)
    average.to(memory_format=torch.channels_last)
    step = first * len(loader)

    for epoch in range(first, settings.epochs):
        tick = time.time()
        sampler.epoch = epoch
        network.train()
        draw = np.random.default_rng([settings.seed, epoch, 7])
        total = torch.zeros((), device=device)
        steady = torch.zeros((), device=device)
        for batch, corners in loader:
            views = cutViews(batch, corners, side, device)
            context = None
            if settings.sharedContext:
                context = lookWider(average, batch, views, side, device, amp)
                for item in np.nonzero(draw.random(len(corners)) < settings.contextDropout)[0]:
                    context[int(item)] = 0.0
            ramp = float(np.clip((step / steps - _STEADY_FROM) / (_STEADY_FULL - _STEADY_FROM), 0.0, 1.0))
            images = standardise(views.images, device)
            seen = _otherColours(images, draw) if ramp else images
            # Asked first, while the graphics memory is not yet taken by the training step.
            taught = None if teacher is None else _ask(teacher, batch, views, images, side, device, amp)
            with amp.autocast():
                logits = network(
                    seen.to(memory_format=torch.channels_last), views.zooms, views.references, context
                )
            value = loss(logits, views.present, views.known)
            if ramp and settings.consistencyWeight:
                with torch.no_grad(), amp.autocast():
                    calm = torch.sigmoid(average(images, views.zooms, views.references, context).float())
                extra = consistencyLoss(logits, calm, views.known, views.zooms)
                steady += extra.detach()
                value = value + settings.consistencyWeight * ramp * extra
            if taught is not None:
                share = 1.0 - (1.0 - _TEACHER_LEFT) * step / steps
                extra = teacherLoss(logits, taught, views.zooms, loss.positiveWeights)
                value = value + settings.teacherWeight * share * extra
            amp.backward(value)
            amp.optimizerStep(
                optimizer, lambda: torch.nn.utils.clip_grad_norm_(network.parameters(), 5.0)
            )
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            _follow(average, network, min(settings.averaging, (1 + step) / (10 + step)))
            step += 1
            total += value.detach()
        trained = time.time() - tick
        byZoom = {
            zoom: channelMetrics(item, bestThresholds(item.total()))
            for zoom, item in evaluateBatches(average, validation, device, amp).items()
        }
        precision = {zoom: macro(s, "averagePrecision", CHANNEL_COUNT) for zoom, s in byZoom.items()}
        score = float(np.mean(list(precision.values())))
        if score > best:
            best, bestEpoch = score, epoch
        history.append(
            {
                "epoch": epoch, "loss": float(total) / len(loader), "consistency": float(steady) / len(loader),
                "macroAp": score, "apByZoom": precision,
                "ap": {zoom: {i.name: i.averagePrecision for i in s} for zoom, s in byZoom.items()},
                "seconds": time.time() - tick,
            }
        )
        _logger.info(
            "Epoch %d/%d: loss %.3f, validation AP %.3f (%s) (%.0f s, %.1f views/s).",
            epoch + 1, settings.epochs, history[-1]["loss"], score,
            ", ".join(f"{zoom:g} um: {value:.3f}" for zoom, value in precision.items()),
            history[-1]["seconds"], len(loader) * settings.batchSize / trained,
        )
        torch.save(
            {
                "model": average.state_dict(), "trained": network.state_dict(),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "history": history,
                "best": best, "bestEpoch": bestEpoch, "epoch": epoch, "gitCommit": commit,
            },
            directory / "last.pt",
        )
        if bestEpoch == epoch:
            torch.save({"model": average.state_dict()}, directory / "best.pt")
        if epoch - bestEpoch >= settings.patience:
            _logger.info("No improvement for %d epochs; stopping.", settings.patience)
            break
    return best, bestEpoch


@torch.no_grad()
def _ask(
    teacher: Any, batch: CanvasBatch, views: Views, images: torch.Tensor, side: int, device: str, amp: Any
) -> torch.Tensor:
    """Return a finished model's probabilities, given its own look from further away."""
    context = None
    if teacher.context is not None:
        context = lookWider(teacher, batch, views, side, device, amp)
    with amp.autocast():
        answers = teacher(images.to(memory_format=torch.channels_last), views.zooms, views.references, context)
    return torch.sigmoid(answers.float())


@torch.no_grad()
def _follow(average: Any, network: Any, keep: float) -> None:
    """Move the averaged network a little towards the trained one."""
    old, new = average.state_dict(), network.state_dict()
    floating = [name for name, value in old.items() if value.is_floating_point()]
    torch._foreach_lerp_([old[name] for name in floating], [new[name] for name in floating], 1.0 - keep)
    for name, value in old.items():
        if not value.is_floating_point():
            value.copy_(new[name])


def _otherColours(images: torch.Tensor, draw: np.random.Generator) -> torch.Tensor:
    """Shift the colours of standardised pictures a little and add faint noise.

    Too little to become a staining defect, and never blurred, because blur is one of
    the artifacts.
    """
    count = len(images)
    gain = torch.from_numpy(draw.uniform(0.92, 1.08, (count, 3, 1, 1))).to(images)
    offset = torch.from_numpy(draw.uniform(-0.08, 0.08, (count, 3, 1, 1))).to(images)
    noise = torch.randn_like(images) * float(draw.uniform(0.0, 0.05))
    return images * gain + offset + noise


def metricRecord(accumulator: HistogramAccumulator, thresholds: np.ndarray) -> dict[str, Any]:
    """Return JSON-ready scores with patient-level intervals."""
    scores: tuple[ChannelMetrics, ...] = channelMetrics(accumulator, thresholds)
    interval = patientInterval(accumulator, thresholds)
    return {
        "patients": len(accumulator.counts),
        "macroDice": macro(scores, "dice", CHANNEL_COUNT),
        "macroAp": macro(scores, "averagePrecision", CHANNEL_COUNT),
        "classes": [
            {**dataclasses.asdict(item), "diceLow": low, "diceHigh": high}
            for item, (low, high) in zip(scores, interval.tolist(), strict=True)
        ],
    }


def loadModel(directory: Path, device: str) -> tuple[FrozenQcNet, dict[str, Any]]:
    """Load a trained model and its record.

    Raises:
        ConfigurationError: If it was trained before the network knew about zoom.
    """
    record = json.loads((directory / "model.json").read_text(encoding=TEXT_ENCODING))
    if "fusions" not in record:
        raise ConfigurationError(
            f"{directory.name} is an early pilot that saw one zoom only. It needs commit "
            f"{record.get('gitCommit', 'unknown')[:12]} to run."
        )
    network = buildFromSettings(record["settings"], False)
    state = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
    network.load_state_dict(state["model"])
    return network.to(device).eval(), record


def _measurePositiveWeights(
    loader: ViewFeed, sampler: EpochSampler, device: str, cap: float
) -> torch.Tensor:
    """Estimate class frequencies on views set aside for it."""
    sampler.epoch = _FREQUENCY_EPOCH
    present = known = torch.zeros(len(TARGET_NAMES), dtype=torch.int64, device=device)
    for index, (batch, corners) in enumerate(loader):
        views = cutViews(batch, corners, batch.around.shape[1], device)
        present = present + (views.present & views.known).sum((0, 2, 3))
        known = known + views.known.sum((0, 2, 3))
        if index + 1 >= _FREQUENCY_BATCHES:
            break
    return positiveWeightsFrom(present, known, cap)


def _named(values: list[float]) -> str:
    """Format one value per channel."""
    return ", ".join(f"{name} {value:.1f}" for name, value in zip(TARGET_NAMES, values, strict=True))
