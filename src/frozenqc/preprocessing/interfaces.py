"""Preprocessing interfaces.

Purpose:
    Declare the tissue-detector abstraction so the tissue-mask service and the
    patching layer depend on a contract rather than a specific algorithm, keeping
    detection methods interchangeable via configuration.

Responsibilities:
    Define protocols only.

Dependencies:
    Standard library and NumPy (typing).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    import numpy as np


@runtime_checkable
class TissueDetector(Protocol):
    """Classifies pixels of an RGB image as tissue or background."""

    def detect(self, rgbImage: np.ndarray) -> np.ndarray:
        """Return a boolean tissue mask for an ``(H, W, 3)`` RGB image."""
        ...
