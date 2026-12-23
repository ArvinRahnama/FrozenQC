"""Learning-rate scheduler factory.

Purpose:
    Construct the configured LR scheduler (none, cosine, warmup-cosine, one-cycle,
    plateau or polynomial) and wrap it in a uniform handle so the trainer steps
    every scheduler the same way (TRAINING_ENGINE.md -> Learning Rate Scheduler).
    Plateau is the only scheduler that consumes the monitored metric; the handle
    hides that difference.

Responsibilities:
    Object construction and a thin stepping/serialisation wrapper. No training
    loop logic.

Dependencies:
    Standard library, torch, and the config/training layers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from torch.optim import Optimizer
from torch.optim import lr_scheduler as scheduling

from frozenqc.config.models import SchedulerConfig
from frozenqc.training.constants import MODE_MIN

_NONE = "none"
_COSINE = "cosine"
_WARMUP_COSINE = "warmup_cosine"
_ONECYCLE = "onecycle"
_PLATEAU = "plateau"
_POLYNOMIAL = "polynomial"
_WARMUP_START_FACTOR = 0.01


@dataclass(slots=True)
class SchedulerHandle:
    """Uniform stepping/serialisation wrapper around a torch scheduler.

    Attributes:
        scheduler: The wrapped scheduler, or ``None`` when scheduling is off.
        needsMetric: Whether the scheduler steps on the monitored metric
            (``plateau``) rather than once per epoch.
    """

    scheduler: Any
    needsMetric: bool

    def step(self, monitorValue: float) -> None:
        """Advance the scheduler by one epoch (passing the metric to plateau)."""
        if self.scheduler is None:
            return
        if self.needsMetric:
            self.scheduler.step(monitorValue)
        else:
            self.scheduler.step()

    def stateDict(self) -> dict[str, Any] | None:
        """Return the scheduler state for checkpointing, or ``None``."""
        return None if self.scheduler is None else self.scheduler.state_dict()

    def loadStateDict(self, state: dict[str, Any] | None) -> None:
        """Restore the scheduler state from a checkpoint, if both exist."""
        if self.scheduler is not None and state is not None:
            self.scheduler.load_state_dict(state)


def buildScheduler(
    config: SchedulerConfig, optimizer: Optimizer, numEpochs: int, mode: str
) -> SchedulerHandle:
    """Construct the configured scheduler for a fixed number of epochs.

    Args:
        config: The scheduler configuration.
        optimizer: The optimizer whose learning rate is scheduled.
        numEpochs: Total number of training epochs.
        mode: ``"min"`` or ``"max"`` for the plateau scheduler's direction.

    Returns:
        A :class:`SchedulerHandle` wrapping the scheduler (or ``None``).
    """
    baseLr = float(optimizer.param_groups[0]["lr"])
    minLr = baseLr * config.minLrRatio
    if config.name == _NONE:
        return SchedulerHandle(None, needsMetric=False)
    if config.name == _PLATEAU:
        plateau = scheduling.ReduceLROnPlateau(
            optimizer,
            mode="min" if mode == MODE_MIN else "max",
            factor=config.plateauFactor,
            patience=config.plateauPatience,
        )
        return SchedulerHandle(plateau, needsMetric=True)
    return SchedulerHandle(_buildEpochScheduler(config, optimizer, numEpochs, minLr), False)


def _buildEpochScheduler(
    config: SchedulerConfig, optimizer: Optimizer, numEpochs: int, minLr: float
) -> Any:
    """Build a scheduler that steps once per epoch."""
    if config.name == _WARMUP_COSINE and config.warmupEpochs > 0:
        return _warmupCosine(config, optimizer, numEpochs, minLr)
    if config.name in (_COSINE, _WARMUP_COSINE):
        return scheduling.CosineAnnealingLR(optimizer, T_max=numEpochs, eta_min=minLr)
    if config.name == _ONECYCLE:
        maxLr = float(optimizer.param_groups[0]["lr"])
        return scheduling.OneCycleLR(optimizer, max_lr=maxLr, total_steps=numEpochs)
    return scheduling.PolynomialLR(optimizer, total_iters=numEpochs, power=config.polyPower)


def _warmupCosine(
    config: SchedulerConfig, optimizer: Optimizer, numEpochs: int, minLr: float
) -> Any:
    """Build a linear-warmup-then-cosine schedule."""
    warmup = scheduling.LinearLR(
        optimizer, start_factor=_WARMUP_START_FACTOR, total_iters=config.warmupEpochs
    )
    cosineEpochs = max(numEpochs - config.warmupEpochs, 1)
    cosine = scheduling.CosineAnnealingLR(optimizer, T_max=cosineEpochs, eta_min=minLr)
    return scheduling.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[config.warmupEpochs]
    )
