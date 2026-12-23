"""Preprocessing layer factory.

Purpose:
    Construct the tissue detector and tissue-mask service from configuration,
    keeping construction out of business logic.

Responsibilities:
    Object construction only.

Dependencies:
    Standard library and the config/preprocessing layers.
"""

from __future__ import annotations

from frozenqc.config.models import TissueConfig
from frozenqc.preprocessing.service import TissueMaskService
from frozenqc.preprocessing.tissue import OpticalDensityTissueDetector


class TissueDetectorFactory:
    """Constructs tissue detectors and services."""

    @staticmethod
    def createDetector(config: TissueConfig) -> OpticalDensityTissueDetector:
        """Create the configured tissue detector."""
        return OpticalDensityTissueDetector(
            medianBlurKernel=config.medianBlurKernel,
            morphKernelSize=config.morphKernelSize,
            minComponentAreaFraction=config.minComponentAreaFraction,
            markerSaturation=config.markerSaturation,
            markerBlackValue=config.markerBlackValue,
            glassValue=config.glassValue,
        )

    @staticmethod
    def createService(config: TissueConfig) -> TissueMaskService:
        """Create a tissue-mask service backed by the configured detector."""
        return TissueMaskService(TissueDetectorFactory.createDetector(config))
