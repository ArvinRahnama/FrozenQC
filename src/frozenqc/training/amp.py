"""Automatic mixed precision for training.

Purpose:
    Wrap the mixed-precision plumbing the training loop needs: the autocast
    context, loss scaling for FP16, gradient unscaling before clipping, and the
    optimizer step (TRAINING_ENGINE.md -> Mixed Precision / Gradient Strategy).
    bf16 and FP32 need no gradient scaler; only FP16 does.

Responsibilities:
    Encapsulate AMP state and the scale/step dance. No knowledge of the model or
    the data.

Dependencies:
    Standard library, torch, and the shared feature-runtime autocast helpers.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from frozenqc.features.runtime import autocastContext, resolveAutocastDtype


class AmpContext:
    """Holds the autocast dtype and (for FP16) the gradient scaler."""

    def __init__(self, deviceType: str, dtype: Any, scaler: Any) -> None:
        """Initialise the AMP context.

        Args:
            deviceType: ``"cuda"`` or ``"cpu"``.
            dtype: Autocast dtype, or ``None`` for full FP32.
            scaler: A ``GradScaler`` when FP16 scaling is required, else ``None``.
        """
        self._deviceType = deviceType
        self._dtype = dtype
        self._scaler = scaler

    def autocast(self) -> Any:
        """Return the autocast context (a no-op context in FP32)."""
        return autocastContext(self._deviceType, self._dtype)

    def backward(self, loss: torch.Tensor) -> None:
        """Scale (if needed) and back-propagate the loss."""
        if self._scaler is not None:
            self._scaler.scale(loss).backward()
        else:
            loss.backward()

    def optimizerStep(
        self, optimizer: torch.optim.Optimizer, clip: Callable[[], None] | None
    ) -> None:
        """Unscale, optionally clip gradients, and step the optimizer."""
        if self._scaler is not None:
            if clip is not None:
                self._scaler.unscale_(optimizer)
                clip()
            self._scaler.step(optimizer)
            self._scaler.update()
        else:
            if clip is not None:
                clip()
            optimizer.step()

    def stateDict(self) -> dict[str, Any] | None:
        """Return the scaler state for checkpointing, or ``None`` in FP32/bf16."""
        return self._scaler.state_dict() if self._scaler is not None else None

    def loadStateDict(self, state: dict[str, Any] | None) -> None:
        """Restore the scaler state from a checkpoint, if both exist."""
        if self._scaler is not None and state is not None:
            self._scaler.load_state_dict(state)


def buildAmp(enabled: bool, deviceType: str, precision: str) -> AmpContext:
    """Construct an :class:`AmpContext` for the requested precision.

    Args:
        enabled: Whether mixed precision is requested at all.
        deviceType: Resolved device type (``"cuda"`` or ``"cpu"``).
        precision: ``"auto"``, ``"fp32"``, ``"fp16"`` or ``"bf16"``.

    Returns:
        A ready :class:`AmpContext`; FP32 (a no-op) when disabled or on CPU.
    """
    dtype = resolveAutocastDtype(deviceType, precision) if enabled else None
    needsScaler = deviceType == "cuda" and dtype is torch.float16
    scaler = torch.cuda.amp.GradScaler() if needsScaler else None
    return AmpContext(deviceType, dtype, scaler)
