"""Preprocessing domain data contracts.

Purpose:
    Represent a computed tissue mask together with the geometry needed to map
    between mask pixels and level-0 slide coordinates, so patch coordinates can
    be tested for tissue coverage.

Responsibilities:
    Hold the mask and its geometry; expose pure derived accessors. No detection
    logic (that lives in :mod:`frozenqc.preprocessing.tissue`).

Dependencies:
    Standard library and NumPy.

Example:
    >>> mask.tissueFraction  # doctest: +SKIP
    0.42
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True, eq=False)
class TissueMask:
    """A binary tissue mask computed at a downsampled scale.

    Equality is disabled because the mask is a NumPy array; masks are compared by
    identity, never by value.

    Attributes:
        mask: Boolean array of shape ``(height, width)``; ``True`` marks tissue.
        downsampleX: Level-0 pixels per mask pixel in X.
        downsampleY: Level-0 pixels per mask pixel in Y.
    """

    mask: np.ndarray
    downsampleX: float
    downsampleY: float

    @property
    def width(self) -> int:
        """Return the mask width in pixels."""
        return int(self.mask.shape[1])

    @property
    def height(self) -> int:
        """Return the mask height in pixels."""
        return int(self.mask.shape[0])

    @property
    def tissueFraction(self) -> float:
        """Return the fraction of mask pixels marked as tissue."""
        if self.mask.size == 0:
            return 0.0
        return float(self.mask.mean())
