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
from frozenqc.artifactseg.dataset import SlideAccess, TileSpec, cleanTileSpecs
from frozenqc.artifactseg.factory import buildAugmenter, buildCleanPoolStore, screenOf
from frozenqc.artifactseg.synthetic import DEFAULT_CLASS_WEIGHTS, CompositionPolicy
from frozenqc.artifactseg.training import initialiseWorker, standardise
from frozenqc.config.models import AppConfig
from frozenqc.core.constants import TEXT_ENCODING
from frozenqc.core.exceptions import ConfigurationError, DataIntegrityError
from frozenqc.data.slides import indexSlides
from frozenqc.data.splits import CohortSplit, loadSplit
from frozenqc.multilabel.dataset import EpochSampler, MultiLabelViews, ZoomPlan, collate
from frozenqc.multilabel.foldmaps import MAP_MPP as FOLD_MAP_MPP
from frozenqc.multilabel.foldmaps import FoldParameters, foldMapKey
from frozenqc.multilabel.fusion import (
    CANVAS_MPP,
    WideCanvases,
    canvasEvidence,
    crossValidate,
    fitFusion,
    zoomKey,
)
from frozenqc.multilabel.icemaps import MAP_MPP as ICE_MAP_MPP
from frozenqc.multilabel.icemaps import iceMapKey
from frozenqc.multilabel.labelmaps import LabelMapStore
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
from frozenqc.multilabel.targets import _WIDE_WEIGHTS, MultiLabelAugmenter, MultiLabelCompositor
from frozenqc.multilabel.taxonomy import CHANNEL_COUNT, CHANNEL_NAMES, CLASSES
from frozenqc.multilabel.views import ViewReader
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
# Enlarged views would need slides scanned at 40x, which most are not.
_CLOSEST_VALIDATION = CANVAS_MPP


def buildNetwork(config: AppConfig) -> FrozenQcNet:
    """Return the configured network, on the CPU."""
    settings = config.multilabel
    network = FrozenQcNet(
        settings.encoder,
        settings.decoder,
        settings.pretrained and not settings.initFrom,
        settings.voidHead,
        settings.zoomConditioning,
        settings.dropout,
    )
    if settings.initFrom:
        count = network.startFrom(Path(settings.initFrom))
        _logger.info("Took %d tensors from %s.", count, settings.initFrom)
    return network


def buildCompositor(config: AppConfig) -> MultiLabelCompositor:
    """Return the training-tile compositor."""
    inherited = config.artifactSeg
    screen: CleanTileScreen = screenOf(inherited)
    policy = CompositionPolicy(
        weights=dict(DEFAULT_CLASS_WEIGHTS),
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


def buildViews(config: AppConfig, split: CohortSplit, arm: str, training: bool) -> MultiLabelViews:
    """Return the views of one arm: fresh ones for training, fixed ones otherwise."""
    settings = config.multilabel
    specs, access = armSpecs(config, split, arm)
    if not training:
        specs = spreadOverPatients(specs, settings.validationTiles, settings.seed)
        # Taken patient by patient, so that every zoom sees every patient.
        specs = tuple(sorted(specs, key=lambda spec: (spec.patientId, spec.y, spec.x, spec.slideId)))
    return MultiLabelViews(
        specs,
        ViewReader(OpenSlideReader(), access),
        buildCompositor(config),
        buildIceMaps(config),
        buildFoldMaps(config),
        settings.tileSize,
        # Held-out views get their own stream, so no composite is shared with training.
        settings.seed if training else settings.seed + 1,
        ZoomPlan(settings.trainZooms, settings.zoomShares) if training else None,
        () if training else validationZooms(config),
        MultiLabelAugmenter(buildAugmenter(config.artifactSeg).policy) if training else None,
    )


def buildLoader(tiles: Any, batchSize: int, workers: int, sampler: Any = None, joined: Any = collate) -> Any:
    """Return a loader over views or canvases."""
    return torch.utils.data.DataLoader(
        tiles,
        batch_size=batchSize,
        sampler=sampler,
        num_workers=workers,
        collate_fn=joined,
        worker_init_fn=initialiseWorker if workers else None,
        pin_memory=torch.cuda.is_available() and joined is collate,
        persistent_workers=workers > 0 and sampler is not None,
        prefetch_factor=(4 if joined is collate else 1) if workers else None,
        drop_last=sampler is not None,
    )


def loadFixedBatches(config: AppConfig, split: CohortSplit, arm: str) -> list[Any]:
    """Build an arm's fixed views once and keep them in memory."""
    settings = config.multilabel
    return list(buildLoader(buildViews(config, split, arm, False), settings.batchSize, settings.numWorkers))


@torch.no_grad()
def evaluateBatches(
    network: Any, batches: list[Any], device: str, amp: Any
) -> dict[float, HistogramAccumulator]:
    """Score a network on prepared batches, separately for every zoom."""
    network.eval()
    results: dict[float, HistogramAccumulator] = {}
    for images, targets, zooms, patients in batches:
        with amp.autocast():
            logits = network(standardise(images, device), zooms.to(device))
        present, known = unpack(targets.to(device, non_blocking=True))
        probabilities = torch.sigmoid(logits.float())
        for zoom in zooms.unique().tolist():
            rows = torch.nonzero(zooms == zoom)[:, 0].tolist()
            accumulator = results.setdefault(round(zoom, 4), HistogramAccumulator(TARGET_NAMES))
            accumulator.update(
                probabilities[rows], present[rows], known[rows], [patients[row] for row in rows]
            )
    return dict(sorted(results.items()))


def _one(batch: list[Any]) -> Any:
    """Hand a canvas over as it is."""
    return batch[0]


def learnFusion(network: Any, config: AppConfig, split: CohortSplit, device: str) -> dict[str, Any]:
    """Learn how to combine the zooms on validation canvases, and measure what it brings.

    Returns:
        ``fusions`` by combination of zooms, and ``scores`` comparing every single zoom
        with the combination, each patient scored by weights learned without them.
    """
    settings = config.multilabel
    specs, access = armSpecs(config, split, "validation")
    canvases = WideCanvases(
        spreadOverPatients(specs, settings.fusionCanvases, settings.seed + 2),
        ViewReader(OpenSlideReader(), access, maxOpen=4),
        buildCompositor(config),
        config.paths.cacheDir,
        settings.seed + 2,
        {"voids": dataclasses.asdict(settings.voids), "screen": dataclasses.asdict(screenOf(config.artifactSeg)), "drawing": 2, "folds": foldMapKey(FoldParameters())},
        settings.zooms,
        settings.tileSize,
        buildFoldMaps(config),
    )
    network.eval()

    def predict(images: torch.Tensor, zoom: float) -> torch.Tensor:
        with torch.autocast(device, enabled=device == "cuda"):
            return network(standardise(images, device), torch.full((len(images),), zoom, device=device)).float()

    evidence = []
    # Building a canvas takes over 2 GB per process, so three at a time and no more.
    for image, targets, around, patient in buildLoader(canvases, 1, min(3, settings.numWorkers), joined=_one):
        answers = canvasEvidence(
            predict, image, targets, around, settings.zooms, settings.tileSize, settings.batchSizeInference, device
        )
        evidence.append((*answers, patient))
    zooms = settings.zooms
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
        "numWorkers", "overlap", "outputMpp", "batchSizeInference", "readWorkers",
        "minRegionMicrons2", "marginMicrons", "reviewEntropy", "writeProbabilities", "zooms",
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
                dict(sorted(DEFAULT_CLASS_WEIGHTS.items())),
            ],
            "split": split.fingerprint,
            "wideWeights": _WIDE_WEIGHTS,
            "folds": foldMapKey(FoldParameters()),
            "taxonomyZooms": [item.zoom for item in CLASSES],
        }
    )
    head = "void" if config.multilabel.voidHead else "plain"
    head += "Zoom" if config.multilabel.zoomConditioning else ""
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

    network = buildNetwork(config).to(device)
    history: list[dict[str, Any]] = []
    best, bestEpoch, first, finished = -1.0, -1, 0, False
    state: dict[str, Any] | None = None
    lastPath = directory / "last.pt"
    if resume and lastPath.is_file():
        state = torch.load(lastPath, map_location="cpu", weights_only=True)
        network.load_state_dict(state["model"])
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
    validation: list[Any],
    directory: Path,
    state: dict[str, Any] | None,
    history: list[dict[str, Any]],
    progress: tuple[int, float, int],
    device: str,
    amp: Any,
    commit: str,
) -> tuple[float, int]:
    """Run the epochs that are left and return the best score and its epoch."""
    settings = config.multilabel
    first, best, bestEpoch = progress
    tiles = buildViews(config, split, "train", True)
    sampler = EpochSampler(tiles.specs, settings.tilesPerEpoch, settings.seed)
    loader = buildLoader(tiles, settings.batchSize, settings.numWorkers, sampler)
    _logger.info(
        "%s: %d training positions from %d patients, %d validation views.",
        directory.name, len(tiles), len({s.patientId for s in tiles.specs}),
        sum(len(batch[3]) for batch in validation),
    )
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
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])

    for epoch in range(first, settings.epochs):
        tick = time.time()
        sampler.epoch = epoch
        network.train()
        total = torch.zeros((), device=device)
        for images, targets, zooms, _ in loader:
            present, known = unpack(targets.to(device, non_blocking=True))
            with amp.autocast():
                logits = network(standardise(images, device), zooms.to(device))
            value = loss(logits, present, known)
            amp.backward(value)
            amp.optimizerStep(
                optimizer, lambda: torch.nn.utils.clip_grad_norm_(network.parameters(), 5.0)
            )
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            total += value.detach()
        trained = time.time() - tick
        byZoom = {
            zoom: channelMetrics(item, bestThresholds(item.total()))
            for zoom, item in evaluateBatches(network, validation, device, amp).items()
        }
        precision = {zoom: macro(s, "averagePrecision", CHANNEL_COUNT) for zoom, s in byZoom.items()}
        score = float(np.mean(list(precision.values())))
        if score > best:
            best, bestEpoch = score, epoch
        history.append(
            {
                "epoch": epoch, "loss": float(total) / len(loader), "macroAp": score,
                "apByZoom": precision,
                "ap": {zoom: {i.name: i.averagePrecision for i in s} for zoom, s in byZoom.items()},
                "seconds": time.time() - tick,
            }
        )
        _logger.info(
            "Epoch %d/%d: loss %.3f, validation AP %.3f (%s) (%.0f s, %.1f views/s).",
            epoch + 1, settings.epochs, history[-1]["loss"], score,
            ", ".join(f"{zoom:g} um: {value:.3f}" for zoom, value in precision.items()),
            history[-1]["seconds"], len(sampler) / trained,
        )
        torch.save(
            {
                "model": network.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "history": history, "best": best,
                "bestEpoch": bestEpoch, "epoch": epoch, "gitCommit": commit,
            },
            directory / "last.pt",
        )
        if bestEpoch == epoch:
            torch.save({"model": network.state_dict()}, directory / "best.pt")
        if epoch - bestEpoch >= settings.patience:
            _logger.info("No improvement for %d epochs; stopping.", settings.patience)
            break
    _stopWorkers(loader)
    return best, bestEpoch


def _stopWorkers(loader: Any) -> None:
    """End a loader's processes now instead of whenever it is collected.

    Each holds about 2 GB on Windows.
    """
    iterator = getattr(loader, "_iterator", None)
    if iterator is not None:
        iterator._shutdown_workers()  # noqa: SLF001 - the loader offers no public way
        loader._iterator = None  # noqa: SLF001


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
    settings = record["settings"]
    network = FrozenQcNet(
        settings["encoder"], settings["decoder"], False, settings["voidHead"],
        settings["zoomConditioning"], settings["dropout"],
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
    for index, (_, targets, _, _) in enumerate(loader):
        isPresent, isKnown = unpack(targets.to(device))
        present = present + (isPresent & isKnown).sum((0, 2, 3))
        known = known + isKnown.sum((0, 2, 3))
        if index + 1 >= _FREQUENCY_BATCHES:
            break
    return positiveWeightsFrom(present, known, cap)


def _named(values: list[float]) -> str:
    """Format one value per channel."""
    return ", ".join(f"{name} {value:.1f}" for name, value in zip(TARGET_NAMES, values, strict=True))
