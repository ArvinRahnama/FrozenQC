"""This project's rule-based frozen-section artifact detector.

Purpose:
    Name the two defects no published QC model can. GrandQC covers folds, dark
    spots and foreign objects, pen, bubbles and slide edges, and out-of-focus,
    but it was trained on FFPE diagnostic slides and has no class for
    ice-crystal artifact or for tears -- precisely the damage a frozen section
    suffers. Against this cohort it maps such damage onto whichever of its
    classes looks nearest, usually ``darkSpot``.

    This detector fills that gap without a learned model. Both defects are gaps
    in the section that differ in how the gap is distributed, so they are
    separable by local tissue density alone (:mod:`frozenqc.artifact.frozen_rules`),
    and ink is separable by the same rule tissue detection already uses. No
    frozen-section QC dataset exists to fine-tune on, and a detector that needs
    fitting before it can answer is a detector that cannot be used on a cold
    checkout -- so this one is deterministic, has no weights, and costs nothing
    but the read that has already happened.

    What it does not do is the other half. It has no opinion on folds, bubbles
    or focus, and reports background there rather than guessing. Those are
    GrandQC's classes, and GrandQC is the default for that reason; this detector
    is the choice when a cohort's dominant defect is freezing damage rather than
    the FFPE failures GrandQC was built for.

Responsibilities:
    The detector contract over the frozen-section rules. The image analysis
    itself belongs to :mod:`frozenqc.artifact.frozen_rules`.

Dependencies:
    Standard library, NumPy, and the artifact layer.
"""

from __future__ import annotations

from dataclasses import asdict

import numpy as np

from frozenqc.artifact.constants import METHOD_FROZEN
from frozenqc.artifact.frozen_rules import FrozenRuleParameters, labelFrozenArtifacts
from frozenqc.utils.logging import getLogger

_logger = getLogger(__name__)

# The rules are calibrated in detector pixels at this resolution: a
# ``densityWindow`` of 15 spans 22.5 um here, a few cell diameters, which is
# what makes it average over single vacuoles without blurring a tear into its
# surroundings. Changing the resolution silently rescales every window.
_DETECTOR_MPP = 1.5


class FrozenArtifactDetector:
    """Segments frozen-section damage and ink by rule, with no model to fit."""

    def __init__(self, parameters: FrozenRuleParameters) -> None:
        """Initialise the detector.

        Args:
            parameters: The density and ink thresholds the rules apply.
        """
        self._parameters = parameters
        _logger.info("Frozen-section rule detector ready at %.2f um/px.", _DETECTOR_MPP)

    @property
    def name(self) -> str:
        """Return the canonical method name."""
        return METHOD_FROZEN

    @property
    def inputMpp(self) -> float:
        """Return the resolution the rules are calibrated for."""
        return _DETECTOR_MPP

    def asFingerprint(self) -> dict[str, object]:
        """Return the detector's identity and parameters for cache fingerprinting.

        The thresholds are part of the identity: they decide the class map
        outright, so loosening one must invalidate cached coverage exactly as
        swapping the detector would.
        """
        return {
            "method": METHOD_FROZEN,
            "inputMpp": _DETECTOR_MPP,
            "rules": dict(sorted(asdict(self._parameters).items())),
        }

    def segment(self, image: np.ndarray) -> np.ndarray:
        """Return a per-pixel class map in this project's vocabulary."""
        return labelFrozenArtifacts(image, self._parameters)
