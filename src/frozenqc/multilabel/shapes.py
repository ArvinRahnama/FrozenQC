"""Removing findings whose size or shape the artifact cannot have.

Purpose:
    A network judges pixels and now and then marks a few that make no sense together: a
    fold the size of three cells, or a blurred patch smaller than what could be told to
    be blurred. Sizes come from the taxonomy. Folds are also asked to be long and
    narrow, or large.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from frozenqc.multilabel.taxonomy import CHANNEL_NAMES, CLASSES, bit

# Classes processed side by side. Each needs a label image of four bytes per pixel,
# so this is bounded by memory, not by cores.
CLASS_THREADS = 3
_FOLD = CHANNEL_NAMES.index("fold")
_FOLD_LENGTH_MICRONS = 150.0
_FOLD_ASPECT = 2.0
# A crumpled corner is no strip. Beyond this area any shape is believed.
_FOLD_ANY_SHAPE_MICRONS2 = 60_000.0


def implausible(mask: np.ndarray, channel: int, mpp: float) -> np.ndarray | None:
    """Return the regions of one class that are too small or wrongly shaped.

    Args:
        mask: Boolean map of the class.
        channel: Which class.
        mpp: Microns per pixel of the map.

    Returns:
        A boolean map, or ``None`` if every region is plausible.
    """
    if not mask.any():
        return None
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    area = stats[:, cv2.CC_STAT_AREA] * mpp**2
    wrong = area < CLASSES[channel].smallest
    if channel == _FOLD:
        for index in np.flatnonzero(~wrong & (area < _FOLD_ANY_SHAPE_MICRONS2)):
            if index == 0:
                continue
            x, y, w, h = stats[index, :4]
            points = np.argwhere(labels[y : y + h, x : x + w] == index).astype(np.float32)
            length, width = sorted(cv2.minAreaRect(points)[1], reverse=True)
            length, width = length + 1.0, width + 1.0
            wrong[index] = length * mpp < _FOLD_LENGTH_MICRONS or length < _FOLD_ASPECT * width
    wrong[0] = False
    return wrong[labels] if wrong.any() else None


def removeImplausible(bits: np.ndarray, mpp: float) -> np.ndarray:
    """Return packed masks without implausible regions.

    Ice voids are left alone: they are small by definition.
    """
    result = bits.copy()

    def check(channel: int) -> np.ndarray | None:
        return implausible((bits & np.uint16(bit(channel))) != 0, channel, mpp)

    with ThreadPoolExecutor(CLASS_THREADS) as pool:
        for item, wrong in zip(CLASSES, pool.map(check, range(len(CLASSES))), strict=True):
            if wrong is not None:
                result[wrong] &= ~np.uint16(bit(item.id))
    return result
