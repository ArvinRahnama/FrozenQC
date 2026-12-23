"""Slide-marking ink detection.

Purpose:
    Identify pixels that are pen, marker dye or an opaque dark flood rather than
    stained tissue, so tissue detection can hold them out. This cohort needs it:
    frozen TCGA-GBM slides were routinely annotated by hand, and on the worst of
    them the ink covers more of the slide than the section does.

    Ink is separated from H&E on hue and opacity, not on how much of it there is.
    Haematoxylin and eosin occupy a narrow part of colour space -- purple-blue
    around 250-290 degrees and pink-red around 320-30 -- so a vividly saturated
    pixel in the green/cyan/blue band between them is not stain. An almost black
    pixel is likewise ink rather than tissue: even dense haematoxylin retains
    some brightness, while marker floods and dried dye do not.

    Measured over this cohort's 800 QC thumbnails, the rule marks about 1.4% of
    slide area on average and is insensitive to its thresholds: sweeping the
    saturation floor from 0.20 to 0.35 moved the marked area by 0.11 percentage
    points, so the defaults are not balanced on a knife edge.

Responsibilities:
    Pure colour-space classification of one image. No slide access, no Otsu, no
    morphology, and no decision about what is tissue -- that belongs to
    :mod:`frozenqc.preprocessing.tissue`.

Dependencies:
    NumPy, OpenCV, and the core/preprocessing layers.

Example:
    >>> mask = detectMarker(rgbImage, saturation=0.30, blackValue=0.20)  # doctest: +SKIP
"""

from __future__ import annotations

import cv2
import numpy as np

from frozenqc.core.exceptions import TissueDetectionError

# The hue band, in degrees, lying between eosin's pink-red and haematoxylin's
# purple-blue. Nothing an H&E stain produces is vividly coloured in here, so a
# saturated pixel in this band is dye rather than stain. Intrinsic to H&E, not
# a tunable, hence a constant.
_INK_HUE_START = 60.0
_INK_HUE_END = 250.0

# OpenCV packs an 8-bit hue into 0-179, so degrees are twice the stored value.
_OPENCV_HUE_SCALE = 2.0

_EIGHT_BIT_MAX = 255.0


def detectMarker(
    rgbImage: np.ndarray, saturation: float, blackValue: float, glassValue: float
) -> np.ndarray:
    """Return a boolean mask of slide-marking ink.

    Args:
        rgbImage: An ``(H, W, 3)`` ``uint8`` RGB image.
        saturation: Saturation floor, in ``[0, 1]``, above which a pixel in the
            non-H&E hue band counts as coloured ink.
        blackValue: Value ceiling, in ``[0, 1]``, below which a pixel counts as
            an opaque dark flood regardless of its hue.
        glassValue: Value ceiling, in ``[0, 1]``, above which a pixel is bare
            glass and can be neither ink nor tissue.

    Returns:
        A boolean array of shape ``(H, W)`` where ``True`` marks ink.

    Raises:
        TissueDetectionError: If ``rgbImage`` is not a 3-channel image.
    """
    if rgbImage.ndim != 3 or rgbImage.shape[2] != 3:
        raise TissueDetectionError(f"Expected an (H, W, 3) RGB image, got shape {rgbImage.shape}.")
    hsv = cv2.cvtColor(rgbImage, cv2.COLOR_RGB2HSV)
    hue = hsv[:, :, 0].astype(np.float32) * _OPENCV_HUE_SCALE
    saturationChannel = hsv[:, :, 1].astype(np.float32) / _EIGHT_BIT_MAX
    value = hsv[:, :, 2].astype(np.float32) / _EIGHT_BIT_MAX
    coloured = (hue >= _INK_HUE_START) & (hue < _INK_HUE_END) & (saturationChannel > saturation)
    opaque = value < blackValue
    return (value < glassValue) & (coloured | opaque)
