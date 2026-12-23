"""WSI reader interfaces.

Purpose:
    Declare the abstractions through which the rest of the platform reads slides,
    so that tissue detection and patching depend on a contract rather than on
    OpenSlide directly. This makes the OpenSlide dependency swappable and enables
    testing with in-memory fakes.

Responsibilities:
    Define protocols only. The concrete OpenSlide implementation lives in
    :mod:`frozenqc.wsi.reader`.

Dependencies:
    Standard library, NumPy (typing only), and the WSI model layer.
"""

from __future__ import annotations

from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from frozenqc.wsi.models import SlideMetadata

if TYPE_CHECKING:
    import numpy as np


@runtime_checkable
class SlideHandle(Protocol):
    """An open slide from which regions and thumbnails can be read."""

    @property
    def metadata(self) -> SlideMetadata:
        """Return the slide metadata."""
        ...

    def readRegion(
        self, location: tuple[int, int], level: int, size: tuple[int, int]
    ) -> np.ndarray:
        """Read an RGB region.

        Args:
            location: Top-left ``(x, y)`` in level-0 coordinates.
            level: Pyramid level to read from.
            size: ``(width, height)`` in pixels at ``level``.

        Returns:
            An ``(H, W, 3)`` ``uint8`` RGB array.
        """
        ...

    def thumbnail(self, maxSize: int) -> np.ndarray:
        """Return an RGB thumbnail whose longest side is at most ``maxSize``."""
        ...

    def close(self) -> None:
        """Release the underlying slide resources."""
        ...

    def __enter__(self) -> SlideHandle:
        """Enter a context that releases the slide on exit."""
        ...

    def __exit__(
        self,
        excType: type[BaseException] | None,
        excValue: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release the slide on context exit."""
        ...


@runtime_checkable
class SlideReader(Protocol):
    """Opens slide files into :class:`SlideHandle` instances."""

    def open(self, path: Path) -> SlideHandle:
        """Open the slide at ``path`` and return a handle."""
        ...
