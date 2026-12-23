"""Closing and opening with large discs, quickly.

Purpose:
    OpenCV slides its kernel over every pixel, so a disc sixty pixels wide takes a
    quarter of a second on a large canvas. Growing a mask by a disc is the same as
    asking which pixels are nearer to it than the radius, and distances cost the same
    whatever the radius.
"""

from __future__ import annotations

import cv2
import numpy as np

# Below this diameter sliding the kernel is faster.
_SLIDING_LIMIT = 13


def _grow(mask: np.ndarray, radius: float) -> np.ndarray:
    """Return the pixels within a distance of the mask."""
    if not mask.any():
        return np.zeros(mask.shape, dtype=bool)
    away = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return away <= radius


def _slide(mask: np.ndarray, operation: int, side: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))
    return cv2.morphologyEx(mask.astype(np.uint8), operation, kernel) > 0


def closeDisc(mask: np.ndarray, side: int) -> np.ndarray:
    """Fill gaps narrower than a disc of an odd diameter in pixels."""
    mask = mask.astype(bool)
    if side < _SLIDING_LIMIT:
        return _slide(mask, cv2.MORPH_CLOSE, side)
    # The kernel OpenCV builds for this side reaches this far from its centre.
    radius = (side - 1) / 2.0 + 0.3
    # Beyond the picture nothing is known, so its edge must not eat into the mask.
    grown = _grow(mask, radius)
    return ~_grow(~grown, radius)


def openDisc(mask: np.ndarray, side: int) -> np.ndarray:
    """Drop everything a disc of an odd diameter in pixels does not fit into."""
    mask = mask.astype(bool)
    if side < _SLIDING_LIMIT:
        return _slide(mask, cv2.MORPH_OPEN, side)
    # The kernel OpenCV builds for this side reaches this far from its centre.
    radius = (side - 1) / 2.0 + 0.3
    return _grow(~_grow(~mask, radius), radius)
