"""OpenSlide-backed slide reader.

Purpose:
    Provide the one and only adapter to the OpenSlide library. Isolating
    OpenSlide behind :class:`frozenqc.wsi.interfaces.SlideReader` keeps the vendor
    dependency swappable and confines all format-specific handling to a single
    place ("only one component is allowed to communicate with OpenSlide").

Responsibilities:
    Open slides, expose metadata, read RGB regions and thumbnails, release
    resources. No tissue detection, patching or normalisation.

Dependencies:
    Standard library, OpenSlide, NumPy, Pillow, and the WSI/core layers.

Example:
    >>> reader = OpenSlideReader()
    >>> with reader.open(Path("slide.svs")) as handle:  # doctest: +SKIP
    ...     region = handle.readRegion((0, 0), 0, (256, 256))
"""

from __future__ import annotations

from math import ceil
from pathlib import Path
from types import TracebackType

import numpy as np
import openslide
from PIL import Image

from frozenqc.core.exceptions import SlideOpenError, SlideReadError
from frozenqc.utils.logging import getLogger
from frozenqc.wsi.constants import (
    PROP_MPP_X,
    PROP_MPP_Y,
    PROP_OBJECTIVE_POWER,
    PROP_VENDOR,
    THUMBNAIL_READ_BUDGET_BYTES,
)
from frozenqc.wsi.models import SlideMetadata

_logger = getLogger(__name__)


def _thumbnailStripRows(levelWidth: int, levelHeight: int, targetHeight: int) -> int:
    """Return the output rows per strip that keep one region read within budget.

    Args:
        levelWidth: Width (pixels) of the pyramid level being read.
        levelHeight: Height (pixels) of the pyramid level being read.
        targetHeight: Height (pixels) of the finished thumbnail.

    Returns:
        A strip height in output rows, at least ``1``.
    """
    sourceRowsPerOutputRow = max(1.0, levelHeight / targetHeight)
    bytesPerOutputRow = levelWidth * sourceRowsPerOutputRow * 4
    return max(1, int(THUMBNAIL_READ_BUDGET_BYTES / bytesPerOutputRow))


class OpenSlideHandle:
    """A single open slide backed by an :class:`openslide.OpenSlide` object."""

    def __init__(self, handle: openslide.OpenSlide) -> None:
        """Wrap an already-open OpenSlide handle.

        Args:
            handle: The open OpenSlide object owned by this wrapper.
        """
        self._handle = handle
        self._metadata = _extractMetadata(handle)

    @property
    def metadata(self) -> SlideMetadata:
        """Return the slide metadata."""
        return self._metadata

    def readRegion(
        self, location: tuple[int, int], level: int, size: tuple[int, int]
    ) -> np.ndarray:
        """Read an RGB region as an ``(H, W, 3)`` ``uint8`` array.

        Args:
            location: Top-left ``(x, y)`` in level-0 coordinates.
            level: Pyramid level to read from.
            size: ``(width, height)`` in pixels at ``level``.

        Returns:
            The region as an RGB ``uint8`` array.

        Raises:
            SlideReadError: If OpenSlide fails to read the region.
        """
        try:
            image = self._handle.read_region(location, level, size)
        except (openslide.OpenSlideError, OSError) as error:
            raise SlideReadError(
                f"Failed to read region at {location} level {level} size {size}: {error}."
            ) from error
        return np.asarray(image.convert("RGB"))

    def thumbnail(self, maxSize: int) -> np.ndarray:
        """Return an RGB thumbnail whose longest side is at most ``maxSize``.

        The source level is decoded in horizontal strips rather than via
        ``openslide.OpenSlide.get_thumbnail``, which reads a whole pyramid
        level in one allocation. Many frozen-section slides in this cohort
        carry only two levels, so a ``maxSize`` above level 1's resolution
        leaves no intermediate level to serve the request and the whole of
        level 0 would be decoded -- over 20 GB on the largest slide here,
        then copied again by ``convert`` and ``tobytes``.

        Args:
            maxSize: Longest side (pixels) of the returned thumbnail. The
                slide is never upsampled, so the result may be smaller.

        Returns:
            The thumbnail as an ``(H, W, 3)`` RGB ``uint8`` array.

        Raises:
            SlideReadError: If OpenSlide fails to read a strip.
        """
        width, height = self._handle.dimensions
        scale = min(maxSize / width, maxSize / height, 1.0)
        targetWidth = max(1, round(width * scale))
        targetHeight = max(1, round(height * scale))
        level = self._handle.get_best_level_for_downsample(1.0 / scale) if scale < 1.0 else 0
        levelWidth, levelHeight = self._handle.level_dimensions[level]
        downsample = self._handle.level_downsamples[level]
        stripRows = _thumbnailStripRows(levelWidth, levelHeight, targetHeight)
        thumbnail = np.empty((targetHeight, targetWidth, 3), dtype=np.uint8)
        try:
            for top in range(0, targetHeight, stripRows):
                bottom = min(top + stripRows, targetHeight)
                sourceTop = int(top * levelHeight / targetHeight)
                sourceBottom = min(levelHeight, ceil(bottom * levelHeight / targetHeight))
                region = self._handle.read_region(
                    (0, int(sourceTop * downsample)),
                    level,
                    (levelWidth, max(1, sourceBottom - sourceTop)),
                )
                strip = region.convert("RGB").resize(
                    (targetWidth, bottom - top), Image.Resampling.LANCZOS
                )
                thumbnail[top:bottom] = np.asarray(strip)
        except (openslide.OpenSlideError, OSError) as error:
            raise SlideReadError(f"Failed to read thumbnail: {error}.") from error
        return thumbnail

    def close(self) -> None:
        """Release the underlying OpenSlide resources."""
        self._handle.close()

    def __enter__(self) -> OpenSlideHandle:
        return self

    def __exit__(
        self,
        excType: type[BaseException] | None,
        excValue: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


class OpenSlideReader:
    """Opens ``.svs`` (and other OpenSlide-supported) slides."""

    def open(self, path: Path) -> OpenSlideHandle:
        """Open the slide at ``path``.

        Args:
            path: Path to the slide file.

        Returns:
            An :class:`OpenSlideHandle`.

        Raises:
            SlideOpenError: If the file is missing or cannot be opened.
        """
        if not path.is_file():
            raise SlideOpenError(f"Slide file not found: {path}.")
        try:
            handle = openslide.OpenSlide(str(path))
        except (openslide.OpenSlideError, OSError) as error:
            raise SlideOpenError(f"Cannot open slide {path}: {error}.") from error
        _applyProcessCache(handle)
        _logger.debug("Opened slide %s", path.name)
        return OpenSlideHandle(handle)



# One tile cache shared by every slide this process opens, and the ceiling on it.
#
# OpenSlide gives each handle its own cache by default -- 32 MB apiece in the
# versions this project runs against. That is invisible until something opens
# many slides at once, and then it is the dominant memory term: twelve dataloader
# workers holding thirty-two handles each is nearly four hundred caches, and the
# process dies with a host-side "bad allocation" long before the GPU is troubled.
#
# A single shared cache per process bounds the total regardless of how many
# handles are open, which is what makes many-worker training possible at all.
# Sized generously enough that sequential reads still hit, small enough that a
# dozen workers cost a couple of gigabytes between them.
_PROCESS_CACHE_BYTES = 128 * 1024 * 1024
_processCache: object | None = None


def _applyProcessCache(handle: openslide.OpenSlide) -> None:
    """Point a freshly-opened slide at this process's shared tile cache.

    Silently skipped where the installed OpenSlide is too old to support a
    shared cache: the handle then keeps its own, which is the previous behaviour
    and correct, merely less frugal.
    """
    global _processCache
    if not hasattr(openslide, "OpenSlideCache"):  # pragma: no cover - version guard
        return
    try:
        if _processCache is None:
            _processCache = openslide.OpenSlideCache(_PROCESS_CACHE_BYTES)
        handle.set_cache(_processCache)
    except (AttributeError, openslide.OpenSlideError, OSError):  # pragma: no cover
        _logger.debug("Shared slide cache unavailable; each handle keeps its own.")

def _extractMetadata(handle: openslide.OpenSlide) -> SlideMetadata:
    """Build :class:`SlideMetadata` from an open OpenSlide handle."""
    properties = handle.properties
    return SlideMetadata(
        vendor=properties.get(PROP_VENDOR),
        objectivePower=_readFloat(properties, PROP_OBJECTIVE_POWER),
        mppX=_readFloat(properties, PROP_MPP_X),
        mppY=_readFloat(properties, PROP_MPP_Y),
        levelCount=int(handle.level_count),
        levelDimensions=tuple((int(w), int(h)) for w, h in handle.level_dimensions),
        levelDownsamples=tuple(float(downsample) for downsample in handle.level_downsamples),
    )


def _readFloat(properties: object, key: str) -> float | None:
    """Return a float property value, or ``None`` if absent or unparseable."""
    raw = properties.get(key) if hasattr(properties, "get") else None
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None
