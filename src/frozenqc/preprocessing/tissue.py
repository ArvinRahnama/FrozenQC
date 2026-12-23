"""Tissue detection.

Purpose:
    Separate tissue from background/glass on a downsampled slide image. Tissue
    is detected by how much light it absorbs -- Otsu's threshold on optical
    density -- after slide-marking ink has been held out of the histogram.

    The obvious method, Otsu on HSV saturation, is wrong for this cohort and was
    actively inverting it. Otsu is a two-class method, but an ink-marked frozen
    slide has three populations. Measured on TCGA-06-0190-01A-01-BS1: glass sits
    at saturation 1.1, the pale frozen section at 51.0, and the ink at 163.0.
    The two-class split landed at 116, between the tissue and the ink, so the
    mask retained 0.1% of the real tissue and 99.9% of what it kept was ink. The
    pipeline was embedding the annotation and discarding the tumour. Across the
    cohort 84 of 800 slides were more than 80% ink inside their own tissue mask.

    Saturation cannot be rescued by a better threshold, because frozen sections
    are genuinely pale: the tissue on the worst slides sits at saturation 15-38,
    below any cut that still excludes glass. Optical density separates them
    cleanly instead -- tissue absorbs light and glass does not, however faint the
    stain. Measured over all 800 QC thumbnails, switching channel and excluding
    ink took mean tissue recall from 67.6% to 84.5% and the ink share of the
    retained mask from 13.2% to 0.3%, with one slide losing more than five
    points of recall.

Responsibilities:
    Compute a boolean tissue mask from an RGB image. No slide access, and no
    colour classification of ink (that is :mod:`frozenqc.preprocessing.marker`).

Dependencies:
    NumPy, OpenCV, and the core/preprocessing layers.

Example:
    >>> detector = OpticalDensityTissueDetector(
    ...     medianBlurKernel=7, morphKernelSize=5, minComponentAreaFraction=0.0005,
    ...     markerSaturation=0.30, markerBlackValue=0.20, glassValue=0.90)
    >>> mask = detector.detect(rgbImage)  # doctest: +SKIP
"""

from __future__ import annotations

import cv2
import numpy as np

from frozenqc.core.exceptions import TissueDetectionError
from frozenqc.preprocessing.constants import MASK_FOREGROUND
from frozenqc.preprocessing.marker import detectMarker
from frozenqc.utils.logging import getLogger

_logger = getLogger(__name__)
_MIN_BLUR_KERNEL = 3
_EIGHT_BIT_MAX = 255


class OpticalDensityTissueDetector:
    """Detects tissue by Otsu-thresholding optical density, ink held out."""

    def __init__(
        self,
        medianBlurKernel: int,
        morphKernelSize: int,
        minComponentAreaFraction: float,
        markerSaturation: float,
        markerBlackValue: float,
        glassValue: float,
    ) -> None:
        """Initialise the detector.

        Args:
            medianBlurKernel: Odd median-blur kernel size; values below 3 disable
                blurring. Even values are rounded up to the next odd number.
            morphKernelSize: Kernel size for morphological open/close.
            minComponentAreaFraction: Remove connected components smaller than
                this fraction of the total mask area.
            markerSaturation: Saturation floor above which a non-H&E hue counts
                as ink.
            markerBlackValue: Value ceiling below which a pixel counts as an
                opaque dark flood.
            glassValue: Value ceiling above which a pixel is bare glass.
        """
        self._blurKernel = _asOddOrZero(medianBlurKernel)
        self._morphKernel = max(1, morphKernelSize)
        self._minAreaFraction = minComponentAreaFraction
        self._markerSaturation = markerSaturation
        self._markerBlackValue = markerBlackValue
        self._glassValue = glassValue

    def detect(self, rgbImage: np.ndarray) -> np.ndarray:
        """Compute a boolean tissue mask.

        Args:
            rgbImage: An ``(H, W, 3)`` ``uint8`` RGB image.

        Returns:
            A boolean array of shape ``(H, W)`` where ``True`` marks tissue.

        Raises:
            TissueDetectionError: If ``rgbImage`` is not a 3-channel image.
        """
        if rgbImage.ndim != 3 or rgbImage.shape[2] != 3:
            raise TissueDetectionError(
                f"Expected an (H, W, 3) RGB image, got shape {rgbImage.shape}."
            )
        marker = self.detectMarker(rgbImage)
        density = self._opticalDensity(rgbImage)
        binary = self._threshold(density, marker)
        binary = self._applyMorphology(binary)
        mask = self._removeSmallComponents(binary > 0)
        _logger.debug(
            "Tissue mask computed: %.1f%% tissue, %.1f%% marker excluded",
            100.0 * float(mask.mean()),
            100.0 * float(marker.mean()),
        )
        return mask

    def detectMarker(self, rgbImage: np.ndarray) -> np.ndarray:
        """Return the slide-marking ink mask this detector will exclude."""
        return detectMarker(
            rgbImage, self._markerSaturation, self._markerBlackValue, self._glassValue
        )

    def _opticalDensity(self, rgbImage: np.ndarray) -> np.ndarray:
        """Return blurred inverted luminance: how much light each pixel absorbs."""
        grey = cv2.cvtColor(rgbImage, cv2.COLOR_RGB2GRAY)
        if self._blurKernel:
            grey = cv2.medianBlur(grey, self._blurKernel)
        return (_EIGHT_BIT_MAX - grey).astype(np.uint8)

    def _threshold(self, density: np.ndarray, marker: np.ndarray) -> np.ndarray:
        """Otsu-threshold density over the non-marker pixels only.

        Feeding the marker pixels to Otsu is what broke the previous detector:
        a dense third population drags a two-class threshold past the tissue.
        Excluding them leaves the bimodal glass/tissue split the method assumes.
        """
        candidate = ~marker
        values = density[candidate]
        if values.size == 0:
            return np.zeros(density.shape, dtype=np.uint8)
        threshold, _ = cv2.threshold(
            values.reshape(-1, 1), 0, MASK_FOREGROUND, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        # Strictly greater, matching cv2.THRESH_BINARY's own semantics. It also
        # keeps the degenerate case sane: on a perfectly bimodal histogram OpenCV
        # returns a threshold of 0, and ``>=`` would then keep every pixel
        # including the glass.
        keep = (density > threshold) & candidate
        return keep.astype(np.uint8) * MASK_FOREGROUND

    def _applyMorphology(self, binary: np.ndarray) -> np.ndarray:
        """Close then open the binary mask to fill holes and remove speckle."""
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self._morphKernel, self._morphKernel)
        )
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        return cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel)

    def _removeSmallComponents(self, mask: np.ndarray) -> np.ndarray:
        """Drop connected components smaller than the configured area fraction."""
        if self._minAreaFraction <= 0.0:
            return mask
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        minArea = self._minAreaFraction * mask.size
        keep = np.zeros(mask.shape, dtype=bool)
        for label in range(1, count):
            if stats[label, cv2.CC_STAT_AREA] >= minArea:
                keep |= labels == label
        return keep


def _asOddOrZero(kernel: int) -> int:
    """Return an odd kernel size >= 3, 0 to disable, rounding even values up."""
    if kernel < _MIN_BLUR_KERNEL:
        return 0
    return kernel if kernel % 2 == 1 else kernel + 1
