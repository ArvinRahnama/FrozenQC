"""Turning annotated regions into pixel label maps.

Purpose:
    Rasterise the polygons an annotator drew into the ``uint8`` class map the
    loss reads, in a specific tile's frame.

    **Everything nobody drew on is ``IGNORE``, never ``tissue``.** This is the
    single most important line in sparse-annotation training and it is easy to
    get wrong by omission. If unannotated pixels defaulted to a class, then an
    annotator who marked one fold on a slide would be asserting that the entire
    rest of the slide is fold-free -- which they did not look at and did not
    claim. Training on that teaches the model to suppress every artifact outside
    the few that happened to be drawn.

    The consequence is that an annotator must be able to say "this area is
    clean", explicitly, by drawing a ``tissue`` region. The annotation tool
    offers that as a first-class class for exactly this reason, and a slide with
    no ``tissue`` regions contributes no negative evidence at all.

    **Overlaps resolve by class priority, not by drawing order**, so two
    annotators who drew the same two regions in a different sequence produce the
    same labels.

Responsibilities:
    Pure geometry and rasterisation. No I/O, no slide access, no annotation
    policy.

Dependencies:
    NumPy, OpenCV, and the artifactseg layer.
"""

from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np

from frozenqc.artifactseg.constants import IGNORE_INDEX, LABEL_PRIORITY
from frozenqc.artifactseg.models import AnnotationRegion, AnnotationShape

# Rank of each class in the priority order; lower wins an overlap.
_PRIORITY_RANK: dict[int, int] = {
    classIndex: rank for rank, classIndex in enumerate(LABEL_PRIORITY)
}

# Rank assigned to a pixel nothing has been said about. Above every real class,
# so any statement beats silence.
_IGNORE_RANK = len(LABEL_PRIORITY) + 1


def rasteriseRegions(
    regions: Iterable[AnnotationRegion],
    origin: tuple[int, int],
    size: tuple[int, int],
    scale: float,
) -> np.ndarray:
    """Return the label map of a tile, given the regions overlapping it.

    Args:
        regions: Annotated regions, in level-0 coordinates. Regions that miss the
            tile entirely are skipped cheaply by their bounding box.
        origin: Level-0 ``(x, y)`` of the tile's top-left corner.
        size: ``(width, height)`` of the output map, in tile pixels.
        scale: Level-0 pixels per tile pixel. For a tile read at 0.5 um/px from a
            slide whose level 0 is 0.25 um/px, this is 2.

    Returns:
        An ``(H, W)`` ``uint8`` map of class indices, with
        :data:`IGNORE_INDEX` wherever no region applies.
    """
    width, height = size
    labels = np.full((height, width), IGNORE_INDEX, dtype=np.uint8)
    ranks = np.full((height, width), _IGNORE_RANK, dtype=np.int16)
    originX, originY = origin
    tileRight = originX + width * scale
    tileBottom = originY + height * scale

    for region in regions:
        left, top, right, bottom = region.bounds
        if right < originX or left > tileRight or bottom < originY or top > tileBottom:
            continue
        mask = _regionMask(region, origin, size, scale)
        if mask is None or not mask.any():
            continue
        rank = _PRIORITY_RANK[region.classIndex]
        wins = mask & (ranks > rank)
        labels[wins] = region.classIndex
        ranks[wins] = rank
    return labels


def _regionMask(
    region: AnnotationRegion,
    origin: tuple[int, int],
    size: tuple[int, int],
    scale: float,
) -> np.ndarray | None:
    """Return the boolean mask of one region in a tile's frame, or ``None``."""
    width, height = size
    originX, originY = origin
    points = np.asarray(region.geometry, dtype=np.float64).reshape(-1, 2)
    local = np.empty_like(points)
    local[:, 0] = (points[:, 0] - originX) / scale
    local[:, 1] = (points[:, 1] - originY) / scale

    canvas = np.zeros((height, width), dtype=np.uint8)
    if region.shape is AnnotationShape.RECTANGLE:
        x0, y0 = local.min(axis=0)
        x1, y1 = local.max(axis=0)
        cv2.rectangle(
            canvas,
            (int(np.floor(x0)), int(np.floor(y0))),
            (int(np.ceil(x1)), int(np.ceil(y1))),
            1,
            -1,
        )
        return canvas.astype(bool)
    if region.shape is AnnotationShape.MASK:
        if region.mask is None:
            return None
        return _placeMask(region, origin, size, scale)
    if local.shape[0] < 3:
        return None
    cv2.fillPoly(canvas, [np.round(local).astype(np.int32)], 1)
    return canvas.astype(bool)


def _placeMask(
    region: AnnotationRegion,
    origin: tuple[int, int],
    size: tuple[int, int],
    scale: float,
) -> np.ndarray:
    """Return a stored bitmap resampled into the tile's frame."""
    width, height = size
    originX, originY = origin
    left, top, right, bottom = region.bounds
    stored = np.asarray(region.mask, dtype=np.uint8)
    targetWidth = max(1, int(round((right - left) / scale)))
    targetHeight = max(1, int(round((bottom - top) / scale)))
    # Nearest neighbour: a label mask must not acquire intermediate values, and
    # a half-class pixel has no meaning to resolve.
    resized = cv2.resize(
        stored, (targetWidth, targetHeight), interpolation=cv2.INTER_NEAREST
    ).astype(bool)
    canvas = np.zeros((height, width), dtype=bool)
    offsetX = int(round((left - originX) / scale))
    offsetY = int(round((top - originY) / scale))
    sourceX0 = max(0, -offsetX)
    sourceY0 = max(0, -offsetY)
    targetX0 = max(0, offsetX)
    targetY0 = max(0, offsetY)
    copyWidth = min(targetWidth - sourceX0, width - targetX0)
    copyHeight = min(targetHeight - sourceY0, height - targetY0)
    if copyWidth <= 0 or copyHeight <= 0:
        return canvas
    canvas[targetY0 : targetY0 + copyHeight, targetX0 : targetX0 + copyWidth] = resized[
        sourceY0 : sourceY0 + copyHeight, sourceX0 : sourceX0 + copyWidth
    ]
    return canvas


def labelledFraction(labels: np.ndarray) -> float:
    """Return the share of a label map that carries any statement at all."""
    array = np.asarray(labels)
    return float((array != IGNORE_INDEX).mean()) if array.size else 0.0
