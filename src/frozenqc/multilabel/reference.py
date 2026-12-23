"""The normal colour of a slide, as something the network can compare with.

Purpose:
    "Too pale" and "too dark" mean nothing by themselves. Laboratories stain
    differently, and a colour that is normal on one slide is a defect on another. A
    view shows a few millimetres at most, so the network is given five colours that
    sum up the whole section, from its palest tissue to its densest.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from frozenqc.core.constants import TEXT_ENCODING
from frozenqc.multilabel.voids import opticalDensity
from frozenqc.preprocessing.marker import detectMarker

SHADES = 5
_EDGES = (0.05, 0.2, 0.4, 0.6, 0.8, 0.95)
# Used where a picture holds too little tissue to tell: average H&E.
DEFAULT_REFERENCE = np.array(
    [[226, 204, 222], [212, 178, 206], [196, 150, 188], [174, 122, 168], [142, 90, 144]], dtype=np.uint8
)


def measureReference(rgb: np.ndarray) -> np.ndarray:
    """Return five ``uint8`` RGB colours from palest to densest tissue.

    Args:
        rgb: A picture of the section; an overview of the whole slide is best.
    """
    density = opticalDensity(rgb)
    ink = detectMarker(rgb, 0.30, 0.20, 0.90)
    if ink.any():
        ink = cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    tissue = (density > 0.10) & ~ink
    values = density[tissue]
    if values.size < 500:
        return DEFAULT_REFERENCE.copy()
    colours = rgb[tissue]
    limits = np.quantile(values, _EDGES)
    result = np.empty((SHADES, 3), dtype=np.uint8)
    for shade, (low, high) in enumerate(zip(limits[:-1], limits[1:], strict=True)):
        chosen = colours[(values >= low) & (values <= high)]
        result[shade] = np.round(chosen.mean(axis=0))
    return result


class ReferenceStore:
    """References of many slides in one small file."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._known: dict[str, list[list[int]]] = {}
        if path.is_file():
            self._known = json.loads(path.read_text(encoding=TEXT_ENCODING))

    def get(self, slideId: str) -> np.ndarray:
        """Return a slide's reference, or average H&E if it was never measured."""
        known = self._known.get(slideId)
        return DEFAULT_REFERENCE.copy() if known is None else np.array(known, dtype=np.uint8)

    def measure(self, slideIds: Iterable[str], overviewOf: Callable[[str], np.ndarray], threads: int = 10) -> int:
        """Measure the slides that are missing and return how many there were."""
        missing = [slideId for slideId in dict.fromkeys(slideIds) if slideId not in self._known]
        with ThreadPoolExecutor(threads) as pool:
            found = pool.map(lambda slideId: measureReference(overviewOf(slideId)), missing)
            for slideId, reference in zip(missing, found, strict=True):
                self._known[slideId] = reference.tolist()
        if missing:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            partial = self._path.with_suffix(".partial")
            partial.write_text(json.dumps(self._known), encoding=TEXT_ENCODING)
            partial.replace(self._path)
        return len(missing)
