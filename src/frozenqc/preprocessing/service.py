"""Tissue-mask service.

Purpose:
    Coordinate producing a tissue mask for an open slide: fetch a downsampled
    thumbnail from the WSI layer, run the injected detector, and record the
    geometry mapping mask pixels back to level-0 coordinates.

Responsibilities:
    Orchestrate the detector and the slide handle. No detection maths and no
    OpenSlide access of its own.

Dependencies:
    Standard library and the core/preprocessing/wsi layers.

Example:
    >>> service = TissueMaskService(detector)
    >>> mask = service.compute(handle, maskMaxSize=2048)  # doctest: +SKIP
"""

from __future__ import annotations

from frozenqc.preprocessing.interfaces import TissueDetector
from frozenqc.preprocessing.models import TissueMask
from frozenqc.utils.logging import getLogger
from frozenqc.wsi.interfaces import SlideHandle

_logger = getLogger(__name__)


class TissueMaskService:
    """Computes a :class:`TissueMask` for an open slide."""

    def __init__(self, detector: TissueDetector) -> None:
        """Initialise the service.

        Args:
            detector: The injected tissue-detection strategy.
        """
        self._detector = detector

    def compute(self, handle: SlideHandle, maskMaxSize: int) -> TissueMask:
        """Compute the tissue mask at a downsampled scale.

        Args:
            handle: An open slide handle.
            maskMaxSize: Longest-side size (pixels) of the image the mask is
                computed on.

        Returns:
            The computed :class:`TissueMask` with its level-0 downsample factors.
        """
        thumbnail = handle.thumbnail(maskMaxSize)
        mask = self._detector.detect(thumbnail)
        metadata = handle.metadata
        downsampleX = metadata.width / mask.shape[1]
        downsampleY = metadata.height / mask.shape[0]
        _logger.debug(
            "Tissue mask %dx%d, downsample (%.2f, %.2f)",
            mask.shape[1],
            mask.shape[0],
            downsampleX,
            downsampleY,
        )
        return TissueMask(mask=mask, downsampleX=downsampleX, downsampleY=downsampleY)
