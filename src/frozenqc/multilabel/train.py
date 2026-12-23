"""Fitting the FrozenQC model."""

from __future__ import annotations

import dataclasses
import json
import math
import platform
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from frozenqc.artifactseg.cleanpool import CleanTileScreen
from frozenqc.artifactseg.dataset import SlideAccess, SlidePixelCache, TileSpec, cleanTileSpecs
from frozenqc.artifactseg.factory import buildAugmenter, buildCleanPoolStore, screenOf
from frozenqc.artifactseg.synthetic import (
    DEFAULT_CLASS_WEIGHTS,
    CompositionPolicy,
    buildGenerators,
)
from frozenqc.artifactseg.training import initialiseWorker, standardise
from frozenqc.config.models import AppConfig
from frozenqc.core.constants import TEXT_ENCODING
from frozenqc.core.exceptions import DataIntegrityError
from frozenqc.data.slides import indexSlides
from frozenqc.data.splits import CohortSplit, loadSplit
from frozenqc.multilabel.dataset import EpochSampler, MultiLabelTiles, collate
from frozenqc.multilabel.losses import MultiLabelLoss, positiveWeightsFrom, unpack
from frozenqc.multilabel.metrics import (
    ChannelMetrics,
    HistogramAccumulator,
    bestThresholds,
    channelMetrics,
    fitTemperatures,
    macro,
    patientInterval,
)
from frozenqc.multilabel.model import FrozenQcNet
from frozenqc.multilabel.targets import MultiLabelAugmenter, MultiLabelCompositor
from frozenqc.multilabel.taxonomy import CHANNEL_COUNT, CHANNEL_NAMES
from frozenqc.training.amp import buildAmp
from frozenqc.utils.environment import captureGitCommit
from frozenqc.utils.hashing import hashMapping
from frozenqc.utils.logging import getLogger
from frozenqc.utils.seeding import seedEverything
from frozenqc.wsi.reader import OpenSlideReader

_logger = getLogger(__name__)

TARGET_NAMES = (*CHANNEL_NAMES, "iceVoid")
# An epoch number no run reaches, so the tiles used to measure class frequencies
# are not tiles the model is about to be shown.
_FREQUENCY_EPOCH = 1_000_000
_FREQUENCY_BATCHES = 24
_WARMUP_SHARE = 0.05


def buildNetwork(config: AppConfig) -> FrozenQcNet:
    """Return the configured network, on the CPU."""
    settings = config.multilabel
    network = FrozenQcNet(
        settings.encoder,
        settings.decoder,
        settings.mpp,
        settings.pretrained and not settings.initFrom,
        settings.voidHead,
        settings.voidCoupling,
        settings.dropout,
    )
    if settings.initFrom:
        count = network.loadBackbone(Path(settings.initFrom))
        _logger.info("Took %d tensors from %s.", count, settings.initFrom)
    return network


def buildCompositor(config: AppConfig) -> MultiLabelCompositor:
    """Return the training-tile compositor."""
    inherited = config.artifactSeg
    settings = config.multilabel
    screen: CleanTileScreen = screenOf(inherited)
    policy = CompositionPolicy(
        weights=dict(DEFAULT_CLASS_WEIGHTS),
        minArtifacts=inherited.syntheticMinArtifacts,
        maxArtifacts=inherited.syntheticMaxArtifacts,
        cleanFraction=inherited.syntheticCleanFraction,
    )
    return MultiLabelCompositor(
        buildGenerators(settings.mpp), policy, settings.mpp, screen, settings.voids
    )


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


def buildTiles(config: AppConfig, split: CohortSplit, arm: str, augment: bool) -> MultiLabelTiles:
    """Return the tile dataset of one arm."""
    settings = config.multilabel
    specs, access = armSpecs(config, split, arm)
    if not augment:
        specs = spreadOverPatients(specs, settings.validationTiles, settings.seed)
    return MultiLabelTiles(
        specs,
        SlidePixelCache(OpenSlideReader(), access),
        buildCompositor(config),
        settings.tileSize,
        settings.mpp,
        # Held-out tiles get their own stream, so no composite is shared with training.
        settings.seed if augment else settings.seed + 1,
        MultiLabelAugmenter(buildAugmenter(config.artifactSeg).policy) if augment else None,
    )


def buildLoader(tiles: MultiLabelTiles, batchSize: int, workers: int, sampler: Any = None) -> Any:
    """Return a loader over the tiles."""
    return torch.utils.data.DataLoader(
        tiles,
        batch_size=batchSize,
        sampler=sampler,
        num_workers=workers,
        collate_fn=collate,
        worker_init_fn=initialiseWorker if workers else None,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0 and sampler is not None,
        prefetch_factor=4 if workers else None,
        drop_last=sampler is not None,
    )


def loadFixedBatches(config: AppConfig, split: CohortSplit, arm: str) -> list[Any]:
    """Build an arm's fixed tiles once and keep them in memory."""
    settings = config.multilabel
    loader = buildLoader(buildTiles(config, split, arm, False), settings.batchSize, settings.numWorkers)
    return list(loader)


@torch.no_grad()
def evaluateBatches(network: Any, batches: list[Any], device: str, amp: Any) -> HistogramAccumulator:
    """Score a network on prepared batches."""
    network.eval()
    accumulator = HistogramAccumulator(TARGET_NAMES)
    for images, targets, patients in batches:
        with amp.autocast():
            logits = network(standardise(images, device))
        present, known = unpack(targets.to(device, non_blocking=True))
        accumulator.update(torch.sigmoid(logits.float()), present, known, patients)
    return accumulator


def runIdentifier(config: AppConfig, split: CohortSplit) -> str:
    """Return a name derived from everything that decides the fitted weights."""
    settings = dataclasses.asdict(config.multilabel)
    for name in (
        "numWorkers", "overlap", "outputMpp", "batchSizeInference", "readWorkers",
        "minRegionMicrons2", "marginMicrons", "reviewEntropy", "writeProbabilities",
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
                dict(sorted(DEFAULT_CLASS_WEIGHTS.items())),
            ],
            "split": split.fingerprint,
        }
    )
    head = "void" if config.multilabel.voidHead else "plain"
    head += "Coupled" if config.multilabel.voidCoupling else ""
    return f"{settings['decoder']}-{settings['encoder']}-{head}_{digest[:10]}"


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
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = buildAmp(True, device, "auto")
    started = time.time()
    # Read now, not at the end: a commit made during a long run is not the code that ran.
    commit = captureGitCommit()

    tiles = buildTiles(config, split, "train", True)
    sampler = EpochSampler(tiles.specs, settings.tilesPerEpoch, settings.seed)
    loader = buildLoader(tiles, settings.batchSize, settings.numWorkers, sampler)
    validation = loadFixedBatches(config, split, "validation")
    _logger.info(
        "%s: %d training tiles from %d patients, %d validation tiles (%.0f s to prepare).",
        identifier, len(tiles), len({s.patientId for s in tiles.specs}),
        sum(len(batch[2]) for batch in validation), time.time() - started,
    )

    network = buildNetwork(config).to(device)
    weights = _measurePositiveWeights(loader, sampler, device, settings.positiveWeightCap)
    _logger.info("Positive weights: %s", _named(weights.tolist()))
    loss = MultiLabelLoss(weights, settings.diceWeight, settings.voidWeight if settings.voidHead else 0.0).to(device)
    optimizer = torch.optim.AdamW(
        network.parameters(), lr=settings.learningRate, weight_decay=settings.weightDecay
    )
    steps = settings.epochs * len(loader)
    warmup = max(1, int(steps * _WARMUP_SHARE))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min(1.0, (step + 1) / warmup)
        * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, step / steps)))),
    )
    history: list[dict[str, Any]] = []
    best, bestEpoch, first = -1.0, -1, 0
    lastPath = directory / "last.pt"
    if resume and lastPath.is_file():
        state = torch.load(lastPath, map_location="cpu", weights_only=True)
        network.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history, best, bestEpoch = state["history"], state["best"], state["bestEpoch"]
        first = state["epoch"] + 1
        _logger.info("Resuming at epoch %d.", first + 1)

    for epoch in range(first, settings.epochs):
        tick = time.time()
        sampler.epoch = epoch
        network.train()
        total = torch.zeros((), device=device)
        for images, targets, _ in loader:
            present, known = unpack(targets.to(device, non_blocking=True))
            with amp.autocast():
                logits = network(standardise(images, device))
            value = loss(logits, present, known)
            amp.backward(value)
            amp.optimizerStep(
                optimizer, lambda: torch.nn.utils.clip_grad_norm_(network.parameters(), 5.0)
            )
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            total += value.detach()
        trained = time.time() - tick
        accumulator = evaluateBatches(network, validation, device, amp)
        scores = channelMetrics(accumulator, bestThresholds(accumulator.total()))
        score = macro(scores, "averagePrecision", CHANNEL_COUNT)
        if score > best:
            best, bestEpoch = score, epoch
        history.append(
            {
                "epoch": epoch, "loss": float(total) / len(loader), "macroAp": score,
                "macroDice": macro(scores, "dice", CHANNEL_COUNT),
                "ap": {item.name: item.averagePrecision for item in scores},
                "seconds": time.time() - tick,
            }
        )
        _logger.info(
            "Epoch %d/%d: loss %.3f, validation AP %.3f, Dice %.3f, ice AP %.3f (%.0f s, %.1f tiles/s).",
            epoch + 1, settings.epochs, history[-1]["loss"], score, history[-1]["macroDice"],
            history[-1]["ap"]["iceCrystal"], history[-1]["seconds"], len(sampler) / trained,
        )
        state = {
            "model": network.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "history": history, "best": best,
            "bestEpoch": bestEpoch, "epoch": epoch,
        }
        torch.save(state, lastPath)
        if bestEpoch == epoch:
            torch.save({"model": network.state_dict()}, directory / "best.pt")
        if epoch - bestEpoch >= settings.patience:
            _logger.info("No improvement for %d epochs; stopping.", settings.patience)
            break

    network.load_state_dict(
        torch.load(directory / "best.pt", map_location="cpu", weights_only=True)["model"]
    )
    accumulator = evaluateBatches(network, validation, device, amp)
    thresholds = bestThresholds(accumulator.total())
    record = {
        "identifier": identifier,
        "createdAt": datetime.now(UTC).isoformat(timespec="seconds"),
        "gitCommit": commit,
        "splitFingerprint": split.fingerprint,
        "settings": dataclasses.asdict(settings),
        "channels": list(TARGET_NAMES),
        "thresholds": thresholds.tolist(),
        "temperatures": fitTemperatures(accumulator.total()).tolist(),
        "bestEpoch": bestEpoch,
        "parameters": sum(p.numel() for p in network.parameters()),
        "trainingMinutes": (time.time() - started) / 60,
        "peakGpuGb": torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0,
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__,
            "numpy": np.__version__,
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "none",
        },
        "validation": metricRecord(accumulator, thresholds),
        "validationNote": "Drawn artifacts on real tissue. Thresholds and temperatures were chosen on "
        "these tiles, so these scores are optimistic, and they do not measure accuracy on real artifacts.",
        "history": history,
    }
    (directory / "model.json").write_text(json.dumps(record, indent=1), encoding=TEXT_ENCODING)
    _logger.info("Wrote %s", directory)
    return directory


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
    """Load a trained model with its thresholds and temperatures."""
    record = json.loads((directory / "model.json").read_text(encoding=TEXT_ENCODING))
    settings = record["settings"]
    network = FrozenQcNet(
        settings["encoder"], settings["decoder"], settings["mpp"], False,
        settings["voidHead"], settings["voidCoupling"], settings["dropout"],
    )
    state = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
    network.load_state_dict(state["model"])
    return network.to(device).eval(), record


def _measurePositiveWeights(
    loader: Any, sampler: EpochSampler, device: str, cap: float
) -> torch.Tensor:
    """Estimate class frequencies on tiles set aside for it."""
    sampler.epoch = _FREQUENCY_EPOCH
    present = known = torch.zeros(len(TARGET_NAMES), dtype=torch.int64, device=device)
    for index, (_, targets, _) in enumerate(loader):
        isPresent, isKnown = unpack(targets.to(device))
        present = present + (isPresent & isKnown).sum((0, 2, 3))
        known = known + isKnown.sum((0, 2, 3))
        if index + 1 >= _FREQUENCY_BATCHES:
            break
    return positiveWeightsFrom(present, known, cap)


def _named(values: list[float]) -> str:
    """Format one value per channel."""
    return ", ".join(f"{name} {value:.1f}" for name, value in zip(TARGET_NAMES, values, strict=True))
