"""Checkpoint persistence.

Purpose:
    Save and load full training checkpoints so runs are recoverable and the best
    model by each criterion is always retained (TRAINING_ENGINE.md ->
    Checkpoints / Resume). Every checkpoint bundles the model, optimizer,
    scheduler and scaler state plus the epoch, metrics, configuration, seed and
    experiment metadata.

    An epoch's ``last`` and ``best_*`` checkpoints hold the same state, so only
    ``last`` is serialised; the bests are file copies of it (:meth:`copyFrom`).
    Serialising a ~4 MB payload up to four times per epoch is pure overhead at
    ``training.numEpochs`` in the hundreds.

Responsibilities:
    Serialise and deserialise checkpoint payloads to disk. Deciding *which*
    checkpoint to write and restoring state into live objects belong to the
    trainer.

Dependencies:
    Standard library, torch, and the core layer.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from frozenqc.core.exceptions import CheckpointError
from frozenqc.utils.logging import getLogger

_logger = getLogger(__name__)


class CheckpointManager:
    """Reads and writes training checkpoints under one experiment directory."""

    def __init__(self, directory: Path) -> None:
        """Initialise the manager.

        Args:
            directory: Directory the checkpoints for this run live in.
        """
        self._dir = directory

    def path(self, filename: str) -> Path:
        """Return the full path for a checkpoint file name."""
        return self._dir / filename

    def exists(self, filename: str) -> bool:
        """Return whether a checkpoint file exists."""
        return self.path(filename).is_file()

    def save(self, filename: str, payload: dict[str, Any]) -> Path:
        """Serialise a checkpoint payload to disk.

        Args:
            filename: Checkpoint file name (e.g. ``"best_auc.pt"``).
            payload: The full checkpoint state to persist.

        Returns:
            The path the checkpoint was written to.
        """
        import torch

        self._dir.mkdir(parents=True, exist_ok=True)
        path = self.path(filename)
        torch.save(payload, path)
        return path

    def copyFrom(self, source: str, filename: str) -> Path:
        """Duplicate an already-written checkpoint under a second name.

        Used for the ``best_*`` checkpoints, whose payload is identical to the
        epoch's ``last``: a file copy avoids re-serialising the same tensors.

        Args:
            source: File name of the checkpoint to copy from.
            filename: File name of the copy to write.

        Returns:
            The path the copy was written to.

        Raises:
            CheckpointError: If the source checkpoint is missing or unreadable.
        """
        sourcePath = self.path(source)
        if not sourcePath.is_file():
            raise CheckpointError(f"Cannot copy missing checkpoint {sourcePath}.")
        path = self.path(filename)
        try:
            shutil.copyfile(sourcePath, path)
        except OSError as error:
            raise CheckpointError(f"Could not copy {sourcePath} to {path}: {error}.") from error
        return path

    def load(self, filename: str) -> dict[str, Any] | None:
        """Load a checkpoint payload, or ``None`` if it does not exist.

        Args:
            filename: Checkpoint file name.

        Returns:
            The deserialised payload, or ``None`` when absent.

        Raises:
            CheckpointError: If the file exists but cannot be deserialised.
        """
        import torch

        path = self.path(filename)
        if not path.is_file():
            return None
        try:
            payload: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=False)
        except (OSError, RuntimeError, EOFError) as error:
            raise CheckpointError(f"Could not load checkpoint {path}: {error}.") from error
        _logger.info("Loaded checkpoint %s (epoch %s).", path, payload.get("epoch"))
        return payload
