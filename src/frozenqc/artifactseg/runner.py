"""Assembling and running one artifact-model training job.

Purpose:
    Put the torch-dependent wiring in one place: build the network, the loss, the
    optimiser, the schedule and the mixed-precision context, run the fit, and
    write everything a later reader needs.

    It is separate from :mod:`frozenqc.artifactseg.factory` because that module must
    stay importable without a deep-learning stack -- the mining and split commands
    use it, and they run on a machine with only OpenSlide and OpenCV. Everything
    that touches torch lives here instead.

Responsibilities:
    Assembly, execution and record-writing for a run. No maths of its own.

Dependencies:
    torch (through the shared training layer), NumPy, and the artifactseg layer.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from frozenqc.artifactseg.architectures import buildModel, parameterCount, specOf
from frozenqc.artifactseg.augment import describePolicy
from frozenqc.artifactseg.constants import ARTIFACT_CLASSES, CLASS_NAMES
from frozenqc.artifactseg.dataset import ArtifactTileDataset
from frozenqc.artifactseg.factory import (
    buildAugmenter,
    buildLoss,
    checkpointDir,
    experimentFingerprint,
    experimentId,
    miningFingerprint,
    outputsDir,
    trainingSettings,
)
from frozenqc.artifactseg.training import (
    ArtifactSegTrainer,
    AugmentedTiles,
    TrainingResult,
)
from frozenqc.config.models import AppConfig
from frozenqc.core.constants import TEXT_ENCODING
from frozenqc.training.checkpoints import CheckpointManager
from frozenqc.utils.logging import getLogger
from frozenqc.utils.seeding import seedEverything

_logger = getLogger(__name__)

# Tiles sampled to estimate class frequencies for the loss weights. Enough for a
# stable estimate of the abundant classes and an order-of-magnitude one for the
# rare, without paying a full epoch of compositing before training starts.
_WEIGHT_SAMPLE_TILES = 200


def runTraining(
    config: AppConfig,
    train: ArtifactTileDataset,
    validation: ArtifactTileDataset,
    resume: bool = False,
    datasetSummary: dict[str, object] | None = None,
) -> TrainingResult:
    """Fit one model and record the run.

    Args:
        config: The application configuration.
        train: Training tiles.
        validation: Validation tiles.
        resume: Continue from the last checkpoint if one exists.
        datasetSummary: Optional record of what the datasets are made of, written
            into the run's manifest.

    Returns:
        The training result.
    """
    from frozenqc.training.amp import buildAmp
    from frozenqc.training.optimizers import buildOptimizer
    from frozenqc.training.schedulers import buildScheduler
    from frozenqc.utils.device import resolveDevice

    settings = trainingSettings(config.artifactSeg)
    seedEverything(settings.seed, deterministic=config.reproducibility.deterministic)

    counts = None
    if config.artifactSeg.classWeighting:
        _logger.info("Sampling %d tiles to measure class frequencies.", _WEIGHT_SAMPLE_TILES)
        counts = train.classCounts(sampleSize=min(_WEIGHT_SAMPLE_TILES, len(train)))
        _logger.info(
            "Measured class frequencies: %s",
            ", ".join(
                f"{CLASS_NAMES[index]} {count / max(counts.sum(), 1):.4f}"
                for index, count in enumerate(counts)
                if count
            ),
        )

    model = buildModel(
        config.artifactSeg.architecture, pretrained=config.artifactSeg.pretrained
    )
    loss = buildLoss(config.artifactSeg, counts)
    optimizer = buildOptimizer(config.optimizer, model.parameters())
    scheduler = buildScheduler(config.scheduler, optimizer, settings.epochs, mode="max")
    deviceType = resolveDevice(settings.device).deviceType
    amp = buildAmp(settings.amp, deviceType, settings.precision)

    identifier = experimentId(config)
    directory = checkpointDir(config)
    directory.mkdir(parents=True, exist_ok=True)
    checkpoints = CheckpointManager(directory)

    trainer = ArtifactSegTrainer(
        model=model,
        loss=loss,
        optimizer=optimizer,
        scheduler=scheduler,
        amp=amp,
        checkpoints=checkpoints,
        settings=settings,
        experimentId=identifier,
    )
    _logger.info(
        "Training %s on %d tiles (validation %d) at %.2f um/px, %d px tiles, on %s.",
        identifier,
        len(train),
        len(validation),
        config.artifactSeg.fineMpp,
        config.artifactSeg.tileSize,
        deviceType,
    )
    result = trainer.fit(
        AugmentedTiles(train, buildAugmenter(config.artifactSeg), settings.seed),
        AugmentedTiles(validation, None, settings.seed) if len(validation) else None,
        resume=resume,
    )
    writeRunRecord(config, result, model, counts, datasetSummary)
    return result


def writeRunRecord(
    config: AppConfig,
    result: TrainingResult,
    model: object,
    classCounts: np.ndarray | None,
    datasetSummary: dict[str, object] | None,
) -> Path:
    """Write the run's manifest, history and metric panel.

    Everything a reproducibility section needs, in one JSON beside the weights,
    so a checkpoint is never separated from the description of what produced it.
    """
    directory = outputsDir(config) / "runs" / result.experimentId
    directory.mkdir(parents=True, exist_ok=True)
    artifactSeg = config.artifactSeg
    spec = specOf(artifactSeg.architecture)
    payload: dict[str, object] = {
        "experimentId": result.experimentId,
        "fingerprint": experimentFingerprint(config),
        "miningFingerprint": miningFingerprint(artifactSeg),
        "createdAt": datetime.now(UTC).isoformat(),
        "architecture": {
            "name": spec.name,
            "decoder": spec.decoder,
            "encoder": spec.encoder,
            "pretrained": artifactSeg.pretrained,
            "parameters": parameterCount(model),
            "trainableParameters": parameterCount(model, trainableOnly=True),
        },
        "geometry": {
            "tileSize": artifactSeg.tileSize,
            "mpp": artifactSeg.fineMpp,
            "screenMpp": artifactSeg.screenMpp,
            "candidateMpp": artifactSeg.candidateMpp,
            "overlap": artifactSeg.overlap,
        },
        "loss": {
            "name": artifactSeg.loss,
            "classWeighting": artifactSeg.classWeighting,
            "weights": None
            if classCounts is None
            else {
                CLASS_NAMES[index]: float(value)
                for index, value in enumerate(_weightsOf(classCounts))
            },
            "measuredPixelCounts": None
            if classCounts is None
            else {
                CLASS_NAMES[index]: int(value) for index, value in enumerate(classCounts)
            },
        },
        "optimizer": {
            "name": config.optimizer.name,
            "learningRate": config.optimizer.learningRate,
            "weightDecay": config.optimizer.weightDecay,
        },
        "scheduler": {"name": config.scheduler.name},
        "training": asdict(trainingSettings(artifactSeg)),
        "augmentation": describePolicy(buildAugmenter(artifactSeg).policy),
        "dataset": datasetSummary or {},
        "result": {
            "bestEpoch": result.bestEpoch,
            "bestMacroDice": result.bestScore,
            "stoppedEarly": result.stoppedEarly,
            "epochs": len(result.history),
        },
        "history": [record.toDict() for record in result.history],
    }
    if result.report is not None:
        payload["validationMetrics"] = {
            "macroDice": result.report.macroDice(),
            "untestedClasses": list(result.report.untestedClasses()),
            "perClass": [
                {
                    "class": metric.className,
                    "support": metric.support,
                    "dice": metric.dice,
                    "iou": metric.iou,
                    "precision": metric.precision,
                    "recall": metric.recall,
                    "specificity": metric.specificity,
                    "f1": metric.f1,
                    "tested": metric.isSupported,
                }
                for metric in result.report.perClass
                if metric.classIndex in ARTIFACT_CLASSES
            ],
        }
    path = directory / "run.json"
    with path.open("w", encoding=TEXT_ENCODING) as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False)
    _logger.info("Wrote the run record to %s", path)
    return path


def _weightsOf(counts: np.ndarray) -> np.ndarray:
    """Return the loss weights a count vector produces."""
    from frozenqc.artifactseg.losses import inverseSqrtWeights

    return inverseSqrtWeights(counts)
