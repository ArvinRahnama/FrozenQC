"""Constants for the preprocessing layer.

Purpose:
    Hold fixed values intrinsic to the tissue-detection algorithms. Tunable
    thresholds live in configuration, not here.

Dependencies:
    Standard library only.
"""

from __future__ import annotations

from typing import Final

# Channel index of saturation in an OpenCV HSV image.
HSV_SATURATION_CHANNEL: Final[int] = 1

# Value written into an 8-bit binary mask for foreground pixels.
MASK_FOREGROUND: Final[int] = 255
