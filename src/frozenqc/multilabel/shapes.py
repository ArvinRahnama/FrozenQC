"""Removing findings too small to be the artifact they claim to be.

Purpose:
    A network judges pixels and now and then marks a few that make no sense together: a
    fold the size of a cell, or a blurred patch smaller than what could be told to be
    blurred. Sizes come from the taxonomy. Stricter sizes for folds and fragments, and
    asking folds to be long and narrow, were tried and took away true findings.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from frozenqc.multilabel.taxonomy import CLASSES, bit

# Classes processed side by side. Each needs a label image of four bytes per pixel,
# so this is bounded by memory, not by cores.
CLASS_THREADS = 3


def implausible(mask: np.ndarray, channel: int, mpp: float) -> np.ndarray | None:
    """Return the regions of one class that are too small.

    Args:
        mask: Boolean map of the class.
        channel: Which class.
        mpp: Microns per pixel of the map.

    Returns:
        A boolean map, or ``None`` if every region is plausible.
    """
    if not mask.any():
        return None
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    area = stats[:, cv2.CC_STAT_AREA] * mpp**2
    wrong = area < CLASSES[channel].smallest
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
