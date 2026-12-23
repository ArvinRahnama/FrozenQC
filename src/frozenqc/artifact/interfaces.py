"""Detector abstraction for the artifact-rejection stage.

Purpose:
    Define the narrow contract an artifact detector must satisfy so the scoring
    service and use case depend on the abstraction, not on GrandQC or on any
    particular model. Two implement it: the GrandQC backend, and this project's
    own frozen-section detector.

Responsibilities:
    Declare the protocol only. No maths and no I/O.

Dependencies:
    Standard library, NumPy.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class ArtifactDetector(Protocol):
    """Segments slide imagery into this project's artifact-class vocabulary."""

    @property
    def name(self) -> str:
        """Return the canonical method name (e.g. ``"frozen"``)."""

    @property
    def inputMpp(self) -> float:
        """Return the resolution, in microns per pixel, the detector expects.

        The scoring service reads each slide at this resolution rather than at
        the patch resolution: these detectors segment context, not cells, and
        running them at 0.5 um/px would be both slower and out of their trained
        regime.
        """

    def asFingerprint(self) -> dict[str, object]:
        """Return the detector's identity and parameters for cache fingerprinting."""

    def segment(self, image: np.ndarray) -> np.ndarray:
        """Return a per-pixel class map for one RGB image.

        Args:
            image: An ``(H, W, 3)`` ``uint8`` RGB image at :attr:`inputMpp`.

        Returns:
            An ``(H, W)`` ``uint8`` array of class indices drawn from
            :data:`frozenqc.artifact.constants.CLASS_NAMES`. A detector that cannot
            see a class simply never emits it; it must not renumber the others.
        """
