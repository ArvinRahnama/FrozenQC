"""Deterministic seeding for reproducible experiments.

Purpose:
    Seed every relevant random number generator (Python, NumPy, PyTorch, CUDA)
    from a single entry point so that experiments are reproducible (see
    "Randomness Policy" and "Deterministic Mode").

Responsibilities:
    Seed RNGs and optionally enable deterministic algorithms. NumPy and torch
    are imported lazily and skipped gracefully if unavailable, so seeding works
    even in the lightweight dataset-only commands.

Dependencies:
    Standard library; numpy and torch imported lazily when present.

Example:
    >>> seedEverything(42)
"""

from __future__ import annotations

import os
import random

from frozenqc.utils.logging import getLogger

_logger = getLogger(__name__)


def seedEverything(seed: int, deterministic: bool = True) -> None:
    """Seed all available random number generators.

    Args:
        seed: The integer seed applied to every RNG.
        deterministic: If ``True``, request deterministic algorithms from
            PyTorch and cuDNN where supported.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    _seedNumpy(seed)
    _seedTorch(seed, deterministic)
    _logger.info("Seeded all RNGs with seed=%d (deterministic=%s)", seed, deterministic)


def _seedNumpy(seed: int) -> None:
    """Seed NumPy if it is importable."""
    try:
        import numpy as np
    except ImportError:
        return
    np.random.seed(seed)


def _seedTorch(seed: int, deterministic: bool) -> None:
    """Seed PyTorch (CPU and CUDA) if it is importable."""
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
