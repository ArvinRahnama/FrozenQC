"""Composition for the frozen-section artifact model.

Purpose:
    Build every collaborator this stage needs from configuration, so the domain
    services take primitive parameters and never learn what ``AppConfig`` is.
    This is the single place a new generator, architecture or loss is wired in.

    It also owns the two fingerprints the stage is keyed by, and they are
    deliberately different sizes.

    The *mining* fingerprint covers only what decides which tiles are clean. It
    must not include the architecture or the learning rate, or every training
    experiment would re-mine the cohort -- hours of level-0 reads to reach exactly
    the same pool.

    The *experiment* fingerprint covers everything that decides the weights,
    including the mining fingerprint. Two runs differing in any input then land
    in different directories and cannot overwrite each other, and a run can be
    found again from its configuration rather than from when it happened.

Responsibilities:
    Construction and fingerprinting. No maths, no I/O beyond weight loading.

Dependencies:
    The config and artifactseg layers.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from frozenqc.artifactseg.augment import AugmentationPolicy, TileAugmenter
from frozenqc.artifactseg.cleanpool import CleanTileMiner, CleanTileScreen
from frozenqc.artifactseg.constants import ARTIFACTSEG_DIRNAME, CLASS_COUNT
from frozenqc.artifactseg.export import (
    DEFAULT_POOL_STAGES,
    WEIGHTS_FILENAME,
    ExportRequest,
    bundlePath,
    readBundle,
)
from frozenqc.artifactseg.losses import SegmentationLoss, inverseSqrtWeights
from frozenqc.artifactseg.split import ArtifactSplitter
from frozenqc.artifactseg.store import AnnotationStore, CleanPoolStore, SplitStore
from frozenqc.artifactseg.synthetic import (
    DEFAULT_CLASS_WEIGHTS,
    ArtifactCompositor,
    CompositionPolicy,
    buildGenerators,
)
from frozenqc.artifactseg.training import TrainingSettings
from frozenqc.config.models import AppConfig, ArtifactSegConfig
from frozenqc.utils.hashing import hashMapping
from frozenqc.utils.logging import getLogger

_logger = getLogger(__name__)

# Length of the fingerprint fragment used in directory names. Twelve hex
# characters, matching the convention the rest of this project already uses for
# cohort and configuration fingerprints.
_FINGERPRINT_CHARS = 12

# Memory budgeted per concurrently-mined slide, in gigabytes.
#
# Measured, after an initial guess of 1.0 proved three times too pessimistic and
# capped the pass well below what the machine could do: mining fourteen slides at
# once moved the free-memory low-water mark by about four gigabytes, so the real
# figure is near 0.3. The screening read is a coarse pyramid level, not level 0,
# which is what makes it small.
_GB_PER_SLIDE = 0.35

# Share of free memory the pass is allowed to plan against, leaving room for
# whatever else the machine is doing and for the peaks this average hides.
_MEMORY_HEADROOM = 0.55

# Ceiling regardless of how large the machine is. Measured on 28 cores, the pass
# was still improving at fourteen -- 43.5 s a slide at one worker, 14.7 at four,
# 7.1 at nine, 5.6 at fourteen -- but the returns are clearly flattening, and past
# this the pass is bound by the disk rather than by cores or memory, where more
# threads only deepen the queue.
_MAX_POOL_WORKERS = 16

# Fallback when free memory cannot be queried. Deliberately small: guessing high
# and being wrong means the run dies hours in.
_ASSUMED_FREE_GB = 4.0


def screenOf(config: ArtifactSegConfig) -> CleanTileScreen:
    """Return the clean-tile screen described by the configuration."""
    return CleanTileScreen(
        minCoverage=config.minCoverage,
        maxVacuoleFraction=config.maxVacuoleFraction,
        maxInkFraction=config.maxInkFraction,
        minFocusScore=config.minFocusScore,
        maxDarkFraction=config.maxDarkFraction,
        maxSaturationOutliers=config.maxSaturationOutliers,
        solidDensity=config.vacuoleSolidDensity,
        uncertainDensity=config.vacuoleUncertainDensity,
        vacuoleOpeningMicrons=config.vacuoleOpeningMicrons,
    )


def buildMiner(config: AppConfig) -> CleanTileMiner:
    """Return the clean-tile miner.

    The ink thresholds come from ``tissue`` rather than being duplicated here, so
    a pixel this miner calls ink and a pixel tissue detection excludes as marker
    are the same pixel -- the same reasoning the frozen rules already follow.
    """
    tissue = config.tissue
    return CleanTileMiner(
        screenOf(config.artifactSeg),
        tissue.markerSaturation,
        tissue.markerBlackValue,
        tissue.glassValue,
    )


def miningFingerprint(config: ArtifactSegConfig) -> str:
    """Return the fingerprint of everything that decides the clean pool.

    Deliberately narrow. Including the architecture or the optimiser here would
    invalidate the pool every time an experiment changed, and re-mining costs a
    level-0 decode per slide -- hours, to arrive at exactly the same tiles.
    """
    return hashMapping(
        {
            "screen": asdict(screenOf(config)),
            "fineMpp": config.fineMpp,
            "poolScreenMpp": config.poolScreenMpp,
            "tileSize": config.tileSize,
            "poolCoarseMicrons": config.poolCoarseMicrons,
            "poolStrideFraction": config.poolStrideFraction,
        }
    )


def buildCompositor(config: ArtifactSegConfig, mpp: float) -> ArtifactCompositor:
    """Return the synthetic compositor for one working resolution.

    Args:
        config: The stage configuration.
        mpp: Microns per pixel the tiles will be at. Generators specify their
            geometry physically, so the same call at another resolution produces
            the same damage at the right scale.
    """
    policy = CompositionPolicy(
        weights=dict(DEFAULT_CLASS_WEIGHTS),
        minArtifacts=config.syntheticMinArtifacts,
        maxArtifacts=config.syntheticMaxArtifacts,
        cleanFraction=config.syntheticCleanFraction,
    )
    return ArtifactCompositor(buildGenerators(mpp), policy)


def buildAugmenter(config: ArtifactSegConfig) -> TileAugmenter:
    """Return the train-time augmenter."""
    return TileAugmenter(
        AugmentationPolicy(
            rotationDegrees=config.augmentRotationDegrees,
            scaleJitter=config.augmentScaleJitter,
            brightnessJitter=config.augmentBrightnessJitter,
            contrastJitter=config.augmentContrastJitter,
            stainJitter=config.augmentStainJitter,
            probability=config.augmentProbability,
        )
    )


def buildSplitter(config: ArtifactSegConfig) -> ArtifactSplitter:
    """Return the site-aware patient splitter."""
    return ArtifactSplitter(
        seed=config.splitSeed,
        validationFraction=config.validationFraction,
        internalTestFraction=config.internalTestFraction,
        externalSites=config.externalSites,
    )


def buildLoss(config: ArtifactSegConfig, classCounts: np.ndarray | None) -> SegmentationLoss:
    """Return the loss, weighted from measured pixel counts when asked.

    Args:
        config: The stage configuration.
        classCounts: ``(CLASS_COUNT,)`` labelled-pixel counts sampled from the
            training set, or ``None`` to leave the loss unweighted.

    Returns:
        The configured loss.
    """
    weights = None
    if config.classWeighting and classCounts is not None:
        weights = inverseSqrtWeights(classCounts)
        _logger.info(
            "Class weights (inverse sqrt frequency): %s",
            ", ".join(f"{value:.2f}" for value in weights),
        )
    return SegmentationLoss(
        name=config.loss,
        classWeights=weights,
        crossEntropyWeight=config.crossEntropyWeight,
        diceWeight=config.diceWeight,
        focalTverskyWeight=config.focalTverskyWeight,
        focalGamma=config.focalGamma,
        tverskyAlpha=config.tverskyAlpha,
        tverskyBeta=config.tverskyBeta,
        focalTverskyGamma=config.focalTverskyGamma,
        classCount=CLASS_COUNT,
    )


def trainingSettings(config: ArtifactSegConfig) -> TrainingSettings:
    """Return the training settings."""
    return TrainingSettings(
        epochs=config.epochs,
        batchSize=config.batchSize,
        accumulation=config.accumulation,
        numWorkers=config.numWorkers,
        amp=config.amp,
        precision=config.precision,
        device=config.device,
        gradClipNorm=config.gradClipNorm,
        earlyStoppingPatience=config.earlyStoppingPatience,
        seed=config.seed,
        validateEvery=config.validateEvery,
    )


def annotationFingerprint(config: AppConfig) -> str:
    """Return a digest of the annotations that would enter training.

    The annotation store is deliberately not fingerprinted on the way *in*
    (:class:`AnnotationStore` explains why: annotations are observations, not
    derived values, and stay valid however the configuration changes). But they
    decide the fitted weights as surely as the loss function does, so they have
    to be fingerprinted on the way *out*.

    Without this, importing labels leaves the experiment id unchanged: the run
    fitted on them overwrites the checkpoint of the run that was not, under an
    identifier that no longer describes either. Observed on 2026-09-05, when 598
    annotated tiles were about to be trained into `unet-effnetb0_57f7ddded1bb`
    -- the id under which every published cohort number had been produced.

    Content, not mtime: re-importing the same labels must not invalidate a run,
    and editing one region must.

    Returns:
        A short digest, or ``"none"`` when no annotation has been imported.
    """
    store = buildAnnotationStore(config)
    slides = store.slideIds()
    if not slides:
        return "none"
    summary: dict[str, Any] = {}
    for slideId in slides:
        record = store.load(slideId)
        if record is None:
            continue
        summary[slideId] = sorted(
            (region.provenance, int(region.classIndex), int(region.geometry.size))
            for region in record.regions
        )
    return hashMapping(summary)[:16] if summary else "none"


def experimentFingerprint(config: AppConfig) -> str:
    """Return the fingerprint of everything that decides the fitted weights."""
    artifactSeg = config.artifactSeg
    annotations = annotationFingerprint(config)
    # Absent rather than "none" when nothing is imported, so a synthetic-only run
    # keeps the identifier it had before annotations were fingerprinted at all.
    # unet-effnetb0_57f7ddded1bb is the id every published cohort number was
    # produced under; a fingerprint change that renamed it retroactively would
    # make the results untraceable to the run that made them.
    return hashMapping(
        {
            **({"annotations": annotations} if annotations != "none" else {}),
            "mining": miningFingerprint(artifactSeg),
            "architecture": artifactSeg.architecture,
            "pretrained": artifactSeg.pretrained,
            "tileSize": artifactSeg.tileSize,
            "fineMpp": artifactSeg.fineMpp,
            "loss": {
                "name": artifactSeg.loss,
                "classWeighting": artifactSeg.classWeighting,
                "crossEntropyWeight": artifactSeg.crossEntropyWeight,
                "diceWeight": artifactSeg.diceWeight,
                "focalTverskyWeight": artifactSeg.focalTverskyWeight,
                "focalGamma": artifactSeg.focalGamma,
                "tverskyAlpha": artifactSeg.tverskyAlpha,
                "tverskyBeta": artifactSeg.tverskyBeta,
                "focalTverskyGamma": artifactSeg.focalTverskyGamma,
            },
            "synthetic": {
                "cleanFraction": artifactSeg.syntheticCleanFraction,
                "minArtifacts": artifactSeg.syntheticMinArtifacts,
                "maxArtifacts": artifactSeg.syntheticMaxArtifacts,
                "weights": dict(sorted(DEFAULT_CLASS_WEIGHTS.items())),
            },
            "augmentation": {
                "rotationDegrees": artifactSeg.augmentRotationDegrees,
                "scaleJitter": artifactSeg.augmentScaleJitter,
                "brightnessJitter": artifactSeg.augmentBrightnessJitter,
                "contrastJitter": artifactSeg.augmentContrastJitter,
                "stainJitter": artifactSeg.augmentStainJitter,
                "probability": artifactSeg.augmentProbability,
            },
            "optimizer": {
                "name": config.optimizer.name,
                "learningRate": config.optimizer.learningRate,
                "weightDecay": config.optimizer.weightDecay,
            },
            "scheduler": {"name": config.scheduler.name},
            "training": {
                "epochs": artifactSeg.epochs,
                "batchSize": artifactSeg.batchSize,
                "accumulation": artifactSeg.accumulation,
                "seed": artifactSeg.seed,
            },
            "split": {
                "seed": artifactSeg.splitSeed,
                "validationFraction": artifactSeg.validationFraction,
                "internalTestFraction": artifactSeg.internalTestFraction,
                "externalSites": list(artifactSeg.externalSites),
            },
            "poolTilesPerSlide": artifactSeg.poolTilesPerSlide,
        }
    )


def experimentId(config: AppConfig) -> str:
    """Return the human-readable identifier of a run.

    Architecture first so a directory listing sorts by what was tried, with the
    fingerprint after it so two runs of the same architecture never collide.
    """
    artifactSeg = config.artifactSeg
    return f"{artifactSeg.architecture}_{experimentFingerprint(config)[:_FINGERPRINT_CHARS]}"


def checkpointDir(config: AppConfig) -> Path:
    """Return the directory a run's checkpoints belong in."""
    return config.paths.checkpointsDir / ARTIFACTSEG_DIRNAME / experimentId(config)


def outputsDir(config: AppConfig) -> Path:
    """Return the directory a run's reports and predictions belong in."""
    return config.paths.outputsDir / ARTIFACTSEG_DIRNAME


def buildCleanPoolStore(config: AppConfig) -> CleanPoolStore:
    """Return the clean-pool store, keyed by the mining fingerprint."""
    return CleanPoolStore(config.paths.cacheDir, miningFingerprint(config.artifactSeg))


def buildAnnotationStore(config: AppConfig) -> AnnotationStore:
    """Return the annotation store."""
    return AnnotationStore(config.paths.cacheDir)


def buildSplitStore(config: AppConfig) -> SplitStore:
    """Return the split store."""
    return SplitStore(config.paths.outputsDir)


def exportName(config: AppConfig, name: str = "") -> str:
    """Return the bundle name an export writes under.

    Defaults to the architecture, so a directory listing of the bundle root reads
    as a list of models rather than a list of fingerprints. Two runs of the same
    architecture therefore overwrite one another, which is the intended
    behaviour: a bundle is the model you would load, and keeping every run's
    weights is what the checkpoint directory is for.
    """
    return (name or config.artifactSeg.architecture).strip()


def exportDir(config: AppConfig, name: str = "") -> Path:
    """Return the directory an export writes its bundle into."""
    return bundlePath(config.paths.cacheDir, exportName(config, name))


def exportRequest(config: AppConfig, name: str = "") -> ExportRequest:
    """Return the export descriptor for this configuration.

    Translates ``AppConfig`` into the primitive record
    :mod:`frozenqc.artifactseg.export` takes, keeping that module free of the
    configuration layer.
    """
    artifactSeg = config.artifactSeg
    return ExportRequest(
        name=exportName(config, name),
        architecture=artifactSeg.architecture,
        tileSize=artifactSeg.tileSize,
        trainingMpp=artifactSeg.fineMpp,
        screenMpp=artifactSeg.screenMpp,
        candidateMpp=artifactSeg.candidateMpp,
        overlap=artifactSeg.overlap,
        poolStages=DEFAULT_POOL_STAGES,
    )


def resolveCheckpoint(config: AppConfig) -> Path | None:
    """Return the checkpoint the pipeline detector should load, if any.

    Three sources, in order. An explicit ``artifactSeg.checkpoint`` wins. Then the
    best checkpoint of the run this configuration describes, so a freshly trained
    model is picked up without anyone editing a path. Then the exported bundle
    for this architecture, if one exists.

    The third is the reason a pipeline run can simply *use the available model*
    rather than reproducing the exact settings it was trained under. It is also
    the only one of the three that can hand back weights fitted under a different
    configuration, so it says so out loud: the bundle names the run it came from
    and the log records that a fallback happened. Silence there would turn a
    convenience into a reproducibility hole.
    """
    configured = config.artifactSeg.checkpoint.strip()
    if configured:
        path = Path(configured)
        return path if path.is_absolute() else (config.paths.checkpointsDir / configured)
    candidate = checkpointDir(config) / "best.pt"
    if candidate.is_file():
        return candidate
    exported = _exportedWeights(config)
    if exported is not None:
        return exported
    _logTrainedRuns(config, candidate)
    return None


def _exportedWeights(config: AppConfig) -> Path | None:
    """Return the exported bundle's weights for this architecture, if present."""
    directory = exportDir(config)
    if not (directory / WEIGHTS_FILENAME).is_file():
        return None
    try:
        bundle = readBundle(directory)
    except Exception as error:  # noqa: BLE001 - a bad bundle must not stop the run
        _logger.warning("Ignoring the bundle at %s: %s", directory, error)
        return None
    _logger.warning(
        "No checkpoint for this configuration; using the exported bundle %s "
        "(run %s, macro Dice %.4f on %s labels). These weights were fitted under the "
        "settings of that run, not the current ones.",
        bundle.name,
        bundle.experimentId or "unknown",
        bundle.bestMacroDice,
        bundle.supervision,
    )
    return bundle.weightsPath


def _logTrainedRuns(config: AppConfig, expected: Path) -> None:
    """Name the runs that do exist when the expected one does not.

    The fingerprint is doing its job here -- a run trained under a different
    configuration is a different model and must not be picked up silently -- but
    "no checkpoint" is an unhelpful way to say "you changed a setting since you
    trained". Listing what is on disk turns a dead end into a choice.
    """
    root = expected.parent.parent
    if not root.is_dir():
        return
    trained = sorted(
        directory.name for directory in root.iterdir() if (directory / "best.pt").is_file()
    )
    if not trained:
        return
    _logger.warning(
        "No checkpoint for this configuration (expected %s). Trained runs on disk: %s. "
        "A run is keyed by a fingerprint of everything that decided its weights, so a "
        "changed setting looks for a different run. Point artifactSeg.checkpoint at one "
        "of those, or restore the settings it was trained with.",
        expected.parent.name,
        ", ".join(trained),
    )


def resolvePoolConcurrency(config: AppConfig) -> tuple[int, int]:
    """Return ``(slideWorkers, readWorkers)`` for a clean-pool mining run.

    Mining whole slides is embarrassingly parallel -- each has its own handle, its
    own arrays and its own output file -- so the only question is how many to run
    at once.

    Measured on this cohort and a 28-core machine: **43.5 s a slide at one worker,
    14.7 at four, 7.1 at nine, 5.6 at fourteen.** Nearly linear to nine and still
    improving at fourteen, which is why the ceiling is where it is rather than at
    the more cautious number the first guess produced.

    Cores turned out to bind before memory, not after. Each concurrent slide holds
    a screening image plus the bands being decoded into it, and because the screen
    reads a coarse pyramid level rather than level 0 that is only about a third of
    a gigabyte. The two thread counts multiply, so the per-slide read threads are
    scaled down as the slide count is scaled up, keeping the product near the core
    count rather than far above it -- oversubscription here is slower than doing
    less.

    Args:
        config: The application configuration. ``artifactSeg.poolWorkers`` of zero
            derives a value; anything else is taken as given, because a machine
            this cannot see may have constraints it cannot measure.

    Returns:
        The number of slides to mine at once, and the read threads each gets.
    """
    import os

    configured = config.artifactSeg.poolWorkers
    cores = os.cpu_count() or 4
    if configured > 0:
        slideWorkers = configured
    else:
        availableGb = _availableMemoryGb()
        byMemory = int(availableGb * _MEMORY_HEADROOM / _GB_PER_SLIDE)
        byCores = cores // 2
        slideWorkers = int(max(1, min(byMemory, byCores, _MAX_POOL_WORKERS)))
    readWorkers = int(
        max(1, min(config.compute.qcReadWorkers, cores // max(1, slideWorkers)))
    )
    _logger.info(
        "Mining concurrency: %d slide(s) at once, %d read thread(s) each "
        "(%d cores, %.1f GB free).",
        slideWorkers,
        readWorkers,
        cores,
        _availableMemoryGb(),
    )
    return slideWorkers, readWorkers


def _availableMemoryGb() -> float:
    """Return free physical memory in gigabytes, or a cautious guess.

    Queried rather than assumed because the binding constraint on this pass is
    memory, and a machine that is already half full should not be asked to hold
    a dozen gigapixel screening images.
    """
    import ctypes
    import sys

    if sys.platform != "win32":  # pragma: no cover - platform guard
        try:
            import os

            return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1e9
        except (AttributeError, ValueError, OSError):
            return _ASSUMED_FREE_GB

    class _MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = _MemoryStatus()
    status.dwLength = ctypes.sizeof(_MemoryStatus)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return _ASSUMED_FREE_GB
    return float(status.ullAvailPhys) / 1e9
