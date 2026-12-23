"""Whole-slide reading at the QC detectors' working resolution.

Purpose:
    Materialise a whole slide as one RGB image at the resolution an artifact
    detector expects. The detectors segment context rather than cells, so they
    run far below the patch resolution and need the slide as a single image.

    Two traps sit in the way, and both are about memory rather than arithmetic.

    ``get_thumbnail`` decodes level 0 whatever size is asked for, which on a
    66000 x 28000 slide is minutes of work per slide and hours across the cohort.
    Reading the nearest pyramid level and rescaling from there is the same
    picture for a fraction of the cost.

    But at the resolution these detectors want, the nearest usable level often
    *is* level 0. 1.5 um/px against a native 0.5 is a scale of 3.0, and a 20x
    slide's level 1 sits at 4.0, past the target -- so level 0 must be decoded.
    Reading it in one call materialises the whole level twice over, once as
    OpenSlide's RGBA buffer and once as the RGB array: on a 90000 x 30000 slide
    that is roughly 19 GB, and it raises ``MemoryError`` on a 32 GB machine
    before a single pixel is segmented. So the read is banded -- each band is
    decoded, downsampled and dropped, and only the small output survives.

Responsibilities:
    Level selection, banded reading and rescaling. No segmentation, no
    thresholding, no caching.

Dependencies:
    Standard library, NumPy, OpenCV, and the core/wsi layers.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from frozenqc.core.exceptions import ArtifactError
from frozenqc.utils.logging import getLogger
from frozenqc.wsi.interfaces import SlideHandle
from frozenqc.wsi.magnification import bestLevelForDownsample, nativeMppOf

_logger = getLogger(__name__)

# Source pixels decoded at once. Each band costs roughly seven bytes a pixel
# while it is alive (OpenSlide's RGBA buffer plus the RGB array it converts to),
# so 64 megapixels is about 450 MB in flight -- large enough that banding costs
# nothing in speed, small enough to be invisible against 32 GB.
#
# This is part of the OUTPUT, not just a memory knob: each band is downsampled
# on its own, so the boundaries decide which source rows are averaged together.
# Changing it changes the image the detector sees, and with it every cached
# class map. Treat it as fixed.
_MAX_BAND_PIXELS = 64_000_000


def readSlideAtMpp(
    handle: SlideHandle, targetMpp: float, workers: int = 1
) -> tuple[np.ndarray, float]:
    """Read a whole slide as one RGB image at approximately ``targetMpp``.

    Args:
        handle: An open slide handle.
        targetMpp: The desired microns per pixel.
        workers: Threads decoding bands concurrently (``1`` = serial). This read
            is where the QC stage spends its time -- 324 s of a 360 s stage on
            TCGA-02-0001-01C-01-BS1, against 36 s for the segmentation network
            it feeds -- and it is JPEG decoding, which OpenSlide performs with
            the GIL released. The image produced does not depend on this.

    Returns:
        A ``(H, W, 3)`` ``uint8`` RGB image, and the level-0 pixels per output
        pixel it actually represents (so callers can map coordinates onto it).

    Raises:
        ArtifactError: If the slide reports no resolution, or the requested
            resolution is not positive.
    """
    if targetMpp <= 0:
        raise ArtifactError(f"Target MPP must be positive, got {targetMpp}.")
    metadata = handle.metadata
    resolved = nativeMppOf(metadata)
    if resolved is None:
        raise ArtifactError(
            "Slide reports neither microns-per-pixel nor objective power, so it "
            "cannot be read at a fixed QC resolution."
        )
    nativeMpp, _ = resolved
    scale = targetMpp / nativeMpp
    level = bestLevelForDownsample(metadata.levelDownsamples, scale)
    levelScale = float(metadata.levelDownsamples[level])
    levelWidth, levelHeight = metadata.levelDimensions[level]
    residual = scale / levelScale
    if abs(residual - 1.0) <= 1e-3:
        width, height = levelWidth, levelHeight
    else:
        width = max(1, int(round(levelWidth / residual)))
        height = max(1, int(round(levelHeight / residual)))
    image = _readScaled(
        handle, level, levelScale, (levelWidth, levelHeight), (width, height), workers
    )
    return image, scale


def _readScaled(
    handle: SlideHandle,
    level: int,
    levelScale: float,
    source: tuple[int, int],
    target: tuple[int, int],
    workers: int = 1,
) -> np.ndarray:
    """Read a pyramid level in row bands, downsampling each band as it arrives.

    Args:
        handle: An open slide handle.
        level: The pyramid level to read.
        levelScale: That level's downsample relative to level 0, needed because
            ``readRegion`` locates its origin in level-0 coordinates.
        source: ``(width, height)`` of the level being read.
        target: ``(width, height)`` of the image to produce.
        workers: Threads decoding bands concurrently.

    Returns:
        A ``(target_height, target_width, 3)`` ``uint8`` RGB image.
    """
    sourceWidth, sourceHeight = source
    targetWidth, targetHeight = target
    # Band height does NOT depend on the worker count. Each band is downsampled
    # independently, so where the boundaries fall decides which source rows are
    # averaged together, and sizing bands per worker would make the image a
    # function of how many threads happened to be configured -- measured as a
    # real difference, not a rounding one. Threads change only how many of these
    # fixed bands are in flight at once.
    workers = max(1, workers)
    bandRows = max(1, min(sourceHeight, _MAX_BAND_PIXELS // max(1, sourceWidth)))
    bands = _bandPlan(sourceHeight, targetHeight, bandRows)
    if len(bands) > 1:
        _logger.debug(
            "Reading level %d (%d x %d) as %d band(s) of %d rows across %d thread(s).",
            level,
            sourceWidth,
            sourceHeight,
            len(bands),
            bandRows,
            workers,
        )
    interpolation = cv2.INTER_AREA if targetWidth < sourceWidth else cv2.INTER_LINEAR
    output = np.empty((targetHeight, targetWidth, 3), dtype=np.uint8)

    def readBand(band: tuple[int, int, int, int]) -> None:
        """Decode one band straight into its own rows of the output."""
        start, end, targetStart, targetEnd = band
        pixels = handle.readRegion(
            (0, int(round(start * levelScale))), level, (sourceWidth, end - start)
        )
        if (targetWidth, targetEnd - targetStart) == (pixels.shape[1], pixels.shape[0]):
            output[targetStart:targetEnd] = pixels
        else:
            output[targetStart:targetEnd] = cv2.resize(
                pixels, (targetWidth, targetEnd - targetStart), interpolation=interpolation
            )

    if workers == 1 or len(bands) == 1:
        for band in bands:
            readBand(band)
        return output
    # Bands write to disjoint row ranges of a pre-allocated array, so there is
    # nothing to lock and nothing to reassemble afterwards.
    with ThreadPoolExecutor(max_workers=min(workers, len(bands))) as pool:
        for _ in pool.map(readBand, bands):
            pass
    return output


def _bandPlan(
    sourceHeight: int, targetHeight: int, bandRows: int
) -> list[tuple[int, int, int, int]]:
    """Return the ``(start, end, targetStart, targetEnd)`` ranges of each band.

    Bands are mapped through the *target* grid rather than accumulated, so
    rounding cannot leave a seam of unwritten rows between them.
    """
    plan: list[tuple[int, int, int, int]] = []
    for start in range(0, sourceHeight, bandRows):
        end = min(start + bandRows, sourceHeight)
        targetStart = int(round(start * targetHeight / sourceHeight))
        targetEnd = (
            targetHeight if end == sourceHeight else int(round(end * targetHeight / sourceHeight))
        )
        if targetEnd > targetStart:
            plan.append((start, end, targetStart, targetEnd))
    return plan
