"""Shared inference-runtime helpers for foundation-model extractors.

Purpose:
    Provide the small pieces of inference plumbing every backend needs
    identically: resolving the mixed-precision autocast dtype, wrapping a forward
    pass in an autocast (or no-op) context, and validating that the produced
    embeddings have the expected dimension and only finite values.

Responsibilities:
    Pure helpers. No model loading and no coordinate handling.

Dependencies:
    Standard library, NumPy, and torch (imported lazily).
"""

from __future__ import annotations

import contextlib
from typing import Any

import numpy as np

from frozenqc.core.exceptions import EmbeddingError


def resolveAutocastDtype(device: str, precision: str) -> Any:
    """Resolve the autocast dtype, or ``None`` for full FP32 (e.g. on CPU).

    Args:
        device: Resolved device type (``"cuda"`` or ``"cpu"``).
        precision: ``"auto"``, ``"fp32"``, ``"fp16"`` or ``"bf16"``. ``"auto"``
            prefers bf16 on hardware that supports it, else fp16.

    Returns:
        A torch dtype for autocast, or ``None`` when full FP32 should be used.
    """
    if device != "cuda" or precision == "fp32":
        return None
    import torch

    if precision == "fp16":
        return torch.float16
    if precision == "bf16":
        return torch.bfloat16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def autocastContext(deviceType: str, dtype: Any) -> Any:
    """Return an autocast context for ``dtype`` or a no-op context when ``None``."""
    if dtype is None:
        return contextlib.nullcontext()
    import torch

    return torch.autocast(device_type=deviceType, dtype=dtype)


def validateEmbeddings(name: str, vectors: np.ndarray, embeddingDim: int) -> None:
    """Reject embeddings with the wrong dimension or non-finite values.

    Args:
        name: Model name, for error messages.
        vectors: The ``(N, D)`` embedding array to check.
        embeddingDim: The expected dimensionality ``D``.

    Raises:
        EmbeddingError: If the shape is wrong or any value is NaN/Inf.
    """
    if vectors.ndim != 2 or vectors.shape[1] != embeddingDim:
        raise EmbeddingError(
            f"{name}: expected embedding dimension {embeddingDim}, "
            f"got array of shape {tuple(vectors.shape)}."
        )
    if not np.isfinite(vectors).all():
        raise EmbeddingError(f"{name}: produced non-finite (NaN/Inf) embeddings.")
