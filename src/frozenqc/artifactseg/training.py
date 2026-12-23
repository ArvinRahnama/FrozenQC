"""The training engine for the frozen-section artifact model.

Purpose:
    Fit one architecture on one tile dataset, reproducibly, and keep everything a
    later reader needs to say what was run.

    It reuses this project's existing optimizer, scheduler, mixed-precision,
    checkpoint and early-stopping machinery rather than growing a second copy.
    What it adds is the parts a segmentation run needs and a bag-level run does
    not: an epoch hook so synthetic tiles are recomposited each epoch, a
    confusion accumulator over ignored pixels, and model selection on macro Dice
    over the artifact classes rather than on loss.

    **Selection is on validation macro Dice over supported artifact classes, not
    on validation loss and not on accuracy.** Loss is dominated by the abundant
    classes and would select a model that is excellent at tissue; accuracy would
    do the same only worse. Restricting the average to classes with actual
    ground-truth support stops a model being rewarded for the classes nobody
    tested.

    **Every run gets its own directory, keyed by a fingerprint of what produced
    it.** Two runs that differ in any input cannot overwrite each other, and a run
    can be found again from its configuration rather than from when it happened.

Responsibilities:
    Sequencing the fit. No model construction, no loss maths, no data loading
    policy, no metric definitions.

Dependencies:
    torch (imported lazily), NumPy, and the artifactseg/training/utils layers.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from frozenqc.artifactseg.augment import TileAugmenter
from frozenqc.artifactseg.constants import ARTIFACT_CLASSES, CLASS_COUNT, IGNORE_INDEX
from frozenqc.artifactseg.dataset import ArtifactTileDataset, SlideWindowSampler
from frozenqc.artifactseg.metrics import ConfusionAccumulator
from frozenqc.artifactseg.models import SegmentationReport
from frozenqc.core.exceptions import ResearchPlatformError
from frozenqc.training.checkpoints import CheckpointManager

# Batches between progress lines. At batch size 8 that is 1600 tiles, about two
# minutes of work -- frequent enough to see a stall, rare enough that a 40-epoch
# run adds a few hundred lines rather than tens of thousands.
_PROGRESS_EVERY = 200
from frozenqc.training.early_stopping import EarlyStopping
from frozenqc.utils.logging import getLogger

_logger = getLogger(__name__)

# Input standardisation. ImageNet statistics, because every registered encoder is
# ImageNet-pretrained and its first layer expects that distribution -- the same
# reasoning, and the same constants, as the existing artifact stage. Recorded
# here rather than looked up so a run never depends on an encoder registry being
# reachable.
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

CHECKPOINT_BEST = "best.pt"
CHECKPOINT_LAST = "last.pt"


@dataclass(frozen=True, slots=True)
class TrainingSettings:
    """Everything that decides what a run does.

    Attributes:
        epochs: Maximum epochs.
        batchSize: Tiles per forward pass.
        accumulation: Forward passes per optimiser step, so an effective batch
            larger than the card allows is still reachable.
        numWorkers: Dataloader worker processes.
        amp: Use mixed precision on CUDA.
        precision: ``auto``, ``fp32``, ``fp16`` or ``bf16``.
        device: ``auto``, ``cuda`` or ``cpu``.
        gradClipNorm: Maximum gradient norm; 0 disables clipping.
        earlyStoppingPatience: Epochs without improvement before stopping.
        seed: Base seed for every random source.
        validateEvery: Epochs between validation passes.
    """

    epochs: int = 40
    batchSize: int = 8
    accumulation: int = 1
    numWorkers: int = 4
    amp: bool = True
    precision: str = "auto"
    device: str = "auto"
    gradClipNorm: float = 5.0
    earlyStoppingPatience: int = 8
    seed: int = 42
    validateEvery: int = 1


@dataclass(frozen=True, slots=True)
class EpochRecord:
    """One epoch's outcome.

    Attributes:
        epoch: Zero-based epoch index.
        trainLoss: Mean training loss.
        validationLoss: Mean validation loss, or ``None`` if not validated.
        macroDice: Validation macro Dice over supported artifact classes.
        perClassDice: Validation Dice per class name.
        learningRate: Learning rate at the end of the epoch.
        seconds: Wall-clock time.
    """

    epoch: int
    trainLoss: float
    validationLoss: float | None
    macroDice: float | None
    perClassDice: dict[str, float]
    learningRate: float
    seconds: float

    def toDict(self) -> dict[str, Any]:
        """Return a JSON-safe record."""
        return {
            "epoch": self.epoch,
            "trainLoss": self.trainLoss,
            "validationLoss": self.validationLoss,
            "macroDice": self.macroDice,
            "perClassDice": self.perClassDice,
            "learningRate": self.learningRate,
            "seconds": self.seconds,
        }


@dataclass(frozen=True, slots=True)
class TrainingResult:
    """What a completed run produced.

    Attributes:
        experimentId: Fingerprint-derived identifier of the run.
        directory: Where the checkpoints and history were written.
        bestEpoch: Epoch with the best validation score.
        bestScore: That score.
        history: Every epoch, in order.
        stoppedEarly: Whether early stopping ended the run.
        report: The validation metric panel at the best epoch.
    """

    experimentId: str
    directory: Path
    bestEpoch: int
    bestScore: float
    history: tuple[EpochRecord, ...]
    stoppedEarly: bool
    report: SegmentationReport | None = None


class AugmentedTiles:
    """Wraps a tile dataset with augmentation and array conversion.

    Kept separate from the dataset so the dataset stays a pure description of
    what a tile *is*, and augmentation stays a training-time decision that the
    validation and test paths simply do not apply.
    """

    def __init__(
        self,
        dataset: ArtifactTileDataset,
        augmenter: TileAugmenter | None,
        seed: int,
    ) -> None:
        """Initialise the wrapper.

        Args:
            dataset: The underlying tile dataset.
            augmenter: The augmenter, or ``None`` to pass tiles through. Always
                ``None`` for validation and test.
            seed: Base seed for augmentation draws.
        """
        self._dataset = dataset
        self._augmenter = augmenter
        self._seed = seed
        self._epoch = 0

    def __len__(self) -> int:
        """Return the number of tiles."""
        return len(self._dataset)

    @property
    def specs(self):
        """Return the underlying tile specifications, for the sampler."""
        return self._dataset.specs

    def setEpoch(self, epoch: int) -> None:
        """Propagate the epoch, so composites and augmentations both advance."""
        self._epoch = int(epoch)
        self._dataset.setEpoch(epoch)

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """Return one augmented ``(image, labels)`` pair as arrays."""
        sample = self._dataset[index]
        image, labels = sample.image, sample.labels
        if self._augmenter is not None:
            rng = np.random.default_rng(
                (self._seed * 31 + self._epoch * 1_000_003 + index) % (2**63 - 1)
            )
            image, labels = self._augmenter.apply(image, labels, rng)
        return np.ascontiguousarray(image), np.ascontiguousarray(labels)


def initialiseWorker(workerId: int) -> None:
    """Cap OpenCV's thread pool inside a dataloader worker.

    A spawned worker starts with OpenCV's default, which is every core. With a
    dozen workers each compositing a tile that is a dozen times the core count in
    threads, all contending -- slower than doing the work single-threaded. One
    thread each is right here: the parallelism is already the workers themselves.
    """
    import cv2

    cv2.setNumThreads(1)


def collateTiles(batch: list[tuple[np.ndarray, np.ndarray]]) -> tuple[Any, Any]:
    """Collate augmented tiles into compact ``uint8`` tensors.

    **Deliberately not standardised here, and deliberately not widened.** With
    dataloader workers, whatever this returns is shipped to the main process
    through shared memory -- on Windows, a page-file-backed file mapping per
    batch. Converting to ``float32`` and ``int64`` in the worker made each batch
    41 MB instead of 8 MB, and the mappings exhausted the paging file: every run
    with workers died with "Couldn't open shared file mapping ... error code
    1455", at any batch size, with tens of gigabytes of commit still free.

    ``uint8`` carries exactly the same information. Widening it and subtracting
    the mean is arithmetic the GPU does far faster anyway, so
    :func:`standardise` does it there, after the transfer.

    Args:
        batch: ``(image, labels)`` array pairs.

    Returns:
        A ``(B, H, W, 3)`` ``uint8`` image tensor and a ``(B, H, W)`` ``uint8``
        label tensor, five times smaller in transit than their widened forms.
    """
    import torch

    images = np.stack([item[0] for item in batch])
    labels = np.stack([item[1] for item in batch])
    return torch.from_numpy(images), torch.from_numpy(labels)


def standardise(images: Any, device: str) -> Any:
    """Move a ``uint8`` batch to the device and apply ImageNet standardisation.

    The counterpart to :func:`collateTiles`. Kept here, beside the constants, so
    training and inference cannot drift apart in how they normalise -- which is
    the one thing an ImageNet-pretrained encoder is genuinely sensitive to.

    Args:
        images: A ``(B, H, W, 3)`` ``uint8`` tensor.
        device: Torch device to standardise on.

    Returns:
        A ``(B, 3, H, W)`` ``float32`` standardised tensor on ``device``.
    """
    import torch

    tensor = images.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    return tensor.sub_(mean).div_(std)


class ArtifactSegTrainer:
    """Fits one segmentation model, with checkpointing and early stopping."""

    def __init__(
        self,
        model: Any,
        loss: Any,
        optimizer: Any,
        scheduler: Any,
        amp: Any,
        checkpoints: CheckpointManager,
        settings: TrainingSettings,
        experimentId: str,
    ) -> None:
        """Initialise the trainer with fully-constructed collaborators."""
        self._model = model
        self._loss = loss
        self._optimizer = optimizer
        self._scheduler = scheduler
        self._amp = amp
        self._checkpoints = checkpoints
        self._settings = settings
        self._experimentId = experimentId

    def fit(
        self,
        trainTiles: AugmentedTiles,
        validationTiles: AugmentedTiles | None,
        resume: bool = False,
    ) -> TrainingResult:
        """Run the fit.

        Args:
            trainTiles: Training tiles, augmented.
            validationTiles: Validation tiles, unaugmented, or ``None`` to train
                without selection -- which is permitted only for a smoke test and
                is logged as such, because a run with no validation has no basis
                for choosing a checkpoint.
            resume: Continue from the last checkpoint if one exists.

        Returns:
            The result, including the epoch history.

        Raises:
            ResearchPlatformError: If the training set is empty.
        """
        import time

        if len(trainTiles) == 0:
            raise ResearchPlatformError(
                "The artifact training set is empty. Mine the clean pool "
                "(frozenqc artifactseg pool) or add annotations before training."
            )
        if validationTiles is None or len(validationTiles) == 0:
            _logger.warning(
                "No validation tiles: the run will train for its full schedule and "
                "the last checkpoint will be kept. This is a smoke test, not a "
                "model selection."
            )

        device = self._device()
        self._model.to(device)
        startEpoch = 0
        history: list[EpochRecord] = []
        best = float("-inf")
        bestEpoch = -1
        if resume:
            startEpoch, best, bestEpoch, history = self._restore(device)

        trainSampler = SlideWindowSampler(
            trainTiles.specs, slidesPerWindow=16, seed=self._settings.seed
        )
        trainLoader = self._loader(trainTiles, sampler=trainSampler)
        # Validation is read in dataset order, which is already slide-grouped, so
        # it needs no sampler and no shuffling: the metric does not depend on the
        # order and the order that costs least is the natural one.
        #
        # It gets HALF the workers and does not keep them. Every worker is a
        # spawned process that re-imports torch and commits about 1.8 GB before
        # it reads a tile, and a persistent validation pool holds that for the
        # whole run to be used once an epoch. On the machine this was written
        # for, `numWorkers: 4` meant nine resident processes and 24 GB of commit
        # against a 39.7 GB limit -- 1.3 GB of headroom, and runs died mid-epoch
        # with a two-megabyte allocation failure. Releasing the validation
        # workers between epochs returns 7.4 GB to the training loop, which is
        # where almost all the time is spent.
        #
        # The cost is respawning them once an epoch, seconds against the tens of
        # minutes an epoch takes, and nothing about the metric changes.
        validationLoader = (
            self._loader(
                validationTiles,
                workers=max(1, self._settings.numWorkers // 2),
                persistent=False,
            )
            if validationTiles is not None and len(validationTiles)
            else None
        )
        stopper = EarlyStopping(self._settings.earlyStoppingPatience, mode="max")
        stoppedEarly = False
        report: SegmentationReport | None = None

        for epoch in range(startEpoch, self._settings.epochs):
            started = time.time()
            trainTiles.setEpoch(epoch)
            trainSampler.setEpoch(epoch)
            trainLoss = self._trainEpoch(trainLoader, device)

            validationLoss: float | None = None
            macroDice: float | None = None
            perClassDice: dict[str, float] = {}
            isBest = False
            if validationLoader is not None and (epoch + 1) % self._settings.validateEvery == 0:
                validationLoss, epochReport = self._validate(validationLoader, device)
                macroDice = epochReport.macroDice()
                perClassDice = {
                    metric.className: metric.dice
                    for metric in epochReport.perClass
                    if metric.classIndex in ARTIFACT_CLASSES
                }
                isBest = macroDice > best
                if isBest:
                    best, bestEpoch, report = macroDice, epoch, epochReport

            learningRate = float(self._optimizer.param_groups[0]["lr"])
            self._scheduler.step(validationLoss if validationLoss is not None else trainLoss)
            record = EpochRecord(
                epoch=epoch,
                trainLoss=trainLoss,
                validationLoss=validationLoss,
                macroDice=macroDice,
                perClassDice=perClassDice,
                learningRate=learningRate,
                seconds=time.time() - started,
            )
            history.append(record)
            # After the append, never before it. Writing the best checkpoint from
            # inside the branch above saved a history that stopped one epoch short
            # of the weights beside it, so anything reading that checkpoint on its
            # own -- the export, in particular -- described the previous best and
            # labelled this epoch's weights with it.
            if isBest:
                self._save(CHECKPOINT_BEST, epoch, best, bestEpoch, history)
                _logger.info("Epoch %d: new best macro Dice %.4f.", epoch, best)
            _logger.info(
                "Epoch %d/%d: train %.4f%s lr %.2e (%.1f s)",
                epoch + 1,
                self._settings.epochs,
                trainLoss,
                (
                    f" val {validationLoss:.4f} dice {macroDice:.4f}"
                    if validationLoss is not None and macroDice is not None
                    else ""
                ),
                learningRate,
                record.seconds,
            )
            self._save(CHECKPOINT_LAST, epoch, best, bestEpoch, history)
            if macroDice is not None and stopper.step(macroDice):
                _logger.info(
                    "Early stopping at epoch %d: no improvement for %d epochs.",
                    epoch,
                    self._settings.earlyStoppingPatience,
                )
                stoppedEarly = True
                break

        return TrainingResult(
            experimentId=self._experimentId,
            directory=self._checkpoints.path(CHECKPOINT_LAST).parent,
            bestEpoch=bestEpoch,
            bestScore=best if bestEpoch >= 0 else float("nan"),
            history=tuple(history),
            stoppedEarly=stoppedEarly,
            report=report,
        )

    def _logProgress(self, phase: str, step: int, batches: int, started: float) -> None:
        """Log how far through a phase this is, and how fast.

        One line per epoch is not enough to tell a slow epoch from a hung
        process. That distinction cost several hours of guesswork on an epoch
        that had been measured at 32 minutes and then ran past four hours, so the
        rate is now observable while it happens rather than inferable afterwards.
        """
        elapsed = time.perf_counter() - started
        rate = step / elapsed if elapsed > 0 else 0.0
        remaining = (batches - step) / rate if rate > 0 else float("nan")
        _logger.info(
            "  %s %d/%d batches, %.2f batch/s, %.1f min elapsed, ~%.1f min left.",
            phase,
            step,
            batches,
            rate,
            elapsed / 60.0,
            remaining / 60.0,
        )

    def _trainEpoch(self, loader: Any, device: str) -> float:
        """Run one training epoch and return the mean loss.

        Progress is logged every :data:`_PROGRESS_EVERY` batches. Without it the
        only output is one line per epoch, which makes a slow epoch and a hung
        process indistinguishable -- an epoch that had been measured at 32
        minutes ran for over four hours with nothing to read but silence, and
        every diagnosis of it was guesswork. A rate and an estimate cost one log
        line per few hundred batches.
        """
        self._model.train()
        self._optimizer.zero_grad(set_to_none=True)
        total = 0.0
        seen = 0
        accumulation = max(1, self._settings.accumulation)
        started = time.perf_counter()
        batches = len(loader)
        for step, (images, labels) in enumerate(loader):
            if step and step % _PROGRESS_EVERY == 0:
                self._logProgress("train", step, batches, started)
            images = standardise(images, device)
            labels = labels.to(device, non_blocking=True).long()
            with self._amp.autocast():
                logits = self._model(images)
                loss = self._loss(logits, labels) / accumulation
            self._amp.backward(loss)
            if (step + 1) % accumulation == 0:
                self._amp.optimizerStep(self._optimizer, self._clip())
                self._optimizer.zero_grad(set_to_none=True)
            total += float(loss.detach()) * accumulation * images.shape[0]
            seen += images.shape[0]
        # A trailing partial accumulation group would otherwise be discarded,
        # silently dropping up to accumulation-1 batches of gradient every epoch.
        if len(loader) % accumulation:
            self._amp.optimizerStep(self._optimizer, self._clip())
            self._optimizer.zero_grad(set_to_none=True)
        return total / max(seen, 1)

    def _clip(self) -> Any:
        """Return the gradient-clipping callable, or ``None`` when disabled.

        The mixed-precision context needs a callable rather than a norm, because
        with a loss scaler the gradients must be unscaled before they are clipped
        and only it knows whether that is necessary.
        """
        import torch

        norm = self._settings.gradClipNorm
        if norm <= 0:
            return None
        return lambda: torch.nn.utils.clip_grad_norm_(self._model.parameters(), norm)

    def _validate(self, loader: Any, device: str) -> tuple[float, SegmentationReport]:
        """Run one validation pass and return the loss and the metric panel."""
        import torch

        self._model.eval()
        confusion = ConfusionAccumulator(CLASS_COUNT, IGNORE_INDEX)
        total = 0.0
        seen = 0
        started = time.perf_counter()
        batches = len(loader)
        with torch.no_grad():
            for step, (images, labels) in enumerate(loader):
                if step and step % _PROGRESS_EVERY == 0:
                    self._logProgress("validate", step, batches, started)
                images = standardise(images, device)
                labels = labels.to(device, non_blocking=True).long()
                with self._amp.autocast():
                    logits = self._model(images)
                    loss = self._loss(logits, labels)
                predicted = logits.argmax(dim=1)
                confusion.update(labels.cpu().numpy(), predicted.cpu().numpy())
                total += float(loss.detach()) * images.shape[0]
                seen += images.shape[0]
        matrix = confusion.matrix
        report = SegmentationReport(
            split="validation",
            provenance="mixed",
            tileCount=seen,
            slideCount=0,
            perClass=confusion.perClass(),
            confusion=matrix,
        )
        return total / max(seen, 1), report

    def _loader(
        self,
        tiles: AugmentedTiles,
        sampler: Any = None,
        workers: int | None = None,
        persistent: bool | None = None,
    ) -> Any:
        """Build a dataloader over the tiles.

        Training uses a :class:`SlideWindowSampler` rather than ``shuffle=True``.
        A uniform shuffle touches more slides between repeats than any handle
        cache can hold, so every tile costs a slide open -- measured at over ten
        minutes for four hundred tiles. The sampler shuffles within a rolling
        window of slides instead, which keeps batches mixed and the cache warm.

        Args:
            tiles: The dataset to read.
            sampler: Optional sampler; ``None`` reads in dataset order.
            workers: Worker processes. Defaults to the configured count.
            persistent: Whether to keep workers alive between epochs. Defaults to
                keeping them whenever there are any.
        """
        import torch

        count = self._settings.numWorkers if workers is None else max(0, workers)
        keep = (count > 0) if persistent is None else (persistent and count > 0)
        return torch.utils.data.DataLoader(
            tiles,
            batch_size=self._settings.batchSize,
            sampler=sampler,
            num_workers=count,
            collate_fn=collateTiles,
            worker_init_fn=initialiseWorker if count > 0 else None,
            pin_memory=self._device() == "cuda",
            drop_last=False,
            persistent_workers=keep,
        )

    def _device(self) -> str:
        """Return the resolved device string."""
        from frozenqc.utils.device import resolveDevice

        return resolveDevice(self._settings.device).deviceType

    def _save(
        self,
        filename: str,
        epoch: int,
        best: float,
        bestEpoch: int,
        history: list[EpochRecord],
    ) -> None:
        """Write a checkpoint carrying everything a resume needs."""
        self._checkpoints.save(
            filename,
            {
                "experimentId": self._experimentId,
                "epoch": epoch,
                "best": best,
                "bestEpoch": bestEpoch,
                "model": self._model.state_dict(),
                "optimizer": self._optimizer.state_dict(),
                "scheduler": self._scheduler.stateDict(),
                "amp": self._amp.stateDict(),
                "history": [record.toDict() for record in history],
                "loss": self._loss.asFingerprint(),
            },
        )

    def _restore(self, device: str) -> tuple[int, float, int, list[EpochRecord]]:
        """Reload the last checkpoint, returning where to continue from."""
        payload = self._checkpoints.load(CHECKPOINT_LAST)
        if payload is None:
            _logger.info("No checkpoint to resume from; starting a fresh run.")
            return 0, float("-inf"), -1, []
        self._model.load_state_dict(payload["model"])
        self._model.to(device)
        self._optimizer.load_state_dict(payload["optimizer"])
        self._scheduler.loadStateDict(payload.get("scheduler"))
        self._amp.loadStateDict(payload.get("amp"))
        history = [
            EpochRecord(
                epoch=int(record["epoch"]),
                trainLoss=float(record["trainLoss"]),
                validationLoss=record.get("validationLoss"),
                macroDice=record.get("macroDice"),
                perClassDice=dict(record.get("perClassDice", {})),
                learningRate=float(record.get("learningRate", 0.0)),
                seconds=float(record.get("seconds", 0.0)),
            )
            for record in payload.get("history", [])
        ]
        resumeFrom = int(payload["epoch"]) + 1
        _logger.info("Resuming %s from epoch %d.", self._experimentId, resumeFrom)
        return (
            resumeFrom,
            float(payload.get("best", float("-inf"))),
            int(payload.get("bestEpoch", -1)),
            history,
        )
