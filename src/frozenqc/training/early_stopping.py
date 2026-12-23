"""Early stopping.

Purpose:
    Halt training when the monitored validation metric stops improving for a
    configured number of epochs, preserving compute and guarding against
    overfitting (TRAINING_ENGINE.md -> Early Stopping). The best checkpoint is
    written separately by the trainer, so stopping never loses the best model.

Responsibilities:
    Track the best monitored value and the number of epochs without improvement.
    No checkpoint I/O.

Dependencies:
    Standard library and the training constants.
"""

from __future__ import annotations

import math

from frozenqc.training.constants import MODE_MAX


class EarlyStopping:
    """Signals when the monitored metric has stagnated for ``patience`` epochs."""

    def __init__(self, patience: int, mode: str) -> None:
        """Initialise the early-stopping tracker.

        Args:
            patience: Epochs without improvement tolerated before stopping.
                ``0`` disables early stopping entirely.
            mode: ``"max"`` if a higher metric is better, ``"min"`` otherwise.
        """
        self._patience = patience
        self._maximise = mode == MODE_MAX
        self._enabled = patience > 0
        self._best: float | None = None
        self._badEpochs = 0

    def step(self, value: float) -> bool:
        """Record the epoch's monitored value and report whether to stop.

        Args:
            value: The monitored metric for the just-finished epoch. ``nan`` is
                treated as no improvement.

        Returns:
            ``True`` if training should stop now, ``False`` otherwise.
        """
        if not self._enabled:
            return False
        if math.isnan(value) or not self._isImprovement(value):
            self._badEpochs += 1
        else:
            self._best = value
            self._badEpochs = 0
        return self._badEpochs >= self._patience

    def _isImprovement(self, value: float) -> bool:
        """Return whether ``value`` improves on the best seen so far."""
        if self._best is None:
            return True
        return value > self._best if self._maximise else value < self._best
