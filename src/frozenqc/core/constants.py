"""Project-wide constants that are not user-tunable."""

from __future__ import annotations

from typing import Final

PROJECT_NAME: Final[str] = "FrozenQC"
PROJECT_SLUG: Final[str] = "frozenqc"

TEXT_ENCODING: Final[str] = "utf-8"

# Longest side, in pixels, accepted for any overview image. A platform limit
# (such an array already costs about 200 MB), not a research parameter.
MAX_THUMBNAIL_MAX_SIZE: Final[int] = 8192
