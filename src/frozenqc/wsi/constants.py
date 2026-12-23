"""Constants for the WSI layer.

Purpose:
    Centralise the OpenSlide property keys and default geometry values used when
    reading slide metadata.

Dependencies:
    Standard library only.
"""

from __future__ import annotations

from typing import Final

# OpenSlide standardised property keys.
PROP_VENDOR: Final[str] = "openslide.vendor"
PROP_OBJECTIVE_POWER: Final[str] = "openslide.objective-power"
PROP_MPP_X: Final[str] = "openslide.mpp-x"
PROP_MPP_Y: Final[str] = "openslide.mpp-y"

# Longest-side default (pixels) for generated thumbnails / tissue-mask images.
DEFAULT_THUMBNAIL_MAX_SIZE: Final[int] = 2048

# Ceiling on a single ``read_region`` call issued while building a thumbnail.
# Thumbnails are assembled in strips so that a shallow slide pyramid cannot
# force a whole-level decode; see ``OpenSlideHandle.thumbnail``.
THUMBNAIL_READ_BUDGET_BYTES: Final[int] = 256 * 1024 * 1024

# Number of channels expected in an RGB region.
RGB_CHANNELS: Final[int] = 3
