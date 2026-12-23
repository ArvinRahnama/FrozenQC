"""WSI layer factory.

Purpose:
    Construct the slide reader. Centralising construction keeps the choice of
    reader implementation out of business logic and allows a future reader to be
    substituted without touching callers.

Responsibilities:
    Object construction only.

Dependencies:
    Standard library and the WSI layer.
"""

from __future__ import annotations

from frozenqc.wsi.reader import OpenSlideReader


class SlideReaderFactory:
    """Constructs slide readers."""

    @staticmethod
    def create() -> OpenSlideReader:
        """Create the default OpenSlide-backed reader."""
        return OpenSlideReader()
