"""Reading a slide at any zoom.

Purpose:
    A view is a square of tissue seen at a chosen resolution. The same 512 px can
    show 128 um at a 40x zoom or 4 mm at a glance, and the network is trained on all
    of them. Pixels are read from the pyramid level just finer than needed, so a
    wide view costs no more than a close one.
"""

from __future__ import annotations

from collections import OrderedDict

import cv2
import numpy as np

from frozenqc.artifactseg.dataset import SlideAccess
from frozenqc.wsi.interfaces import SlideHandle, SlideReader
from frozenqc.wsi.magnification import bestLevelForDownsample

# Shown beyond the edge of the scan: the colour of empty glass.
GLASS = 244
# A view may be enlarged this much. More would invent detail the scan lacks.
MAX_ENLARGEMENT = 1.25


def readView(
    handle: SlideHandle, left: float, top: float, sizePx: int, mpp: float, nativeMpp: float
) -> np.ndarray:
    """Read one square view.

    Args:
        handle: The open slide.
        left: Level-0 x of the view's left edge; may lie outside the slide.
        top: Level-0 y of the view's top edge.
        sizePx: Side of the returned image.
        mpp: Microns per pixel of the returned image.
        nativeMpp: Level-0 microns per pixel.

    Returns:
        An ``(sizePx, sizePx, 3)`` ``uint8`` RGB image. Area outside the scan is glass.
    """
    scale = mpp / nativeMpp
    level = bestLevelForDownsample(handle.metadata.levelDownsamples, scale)
    down = handle.metadata.levelDownsamples[level]
    width, height = handle.metadata.levelDimensions[level]
    side = max(1, int(round(sizePx * scale / down)))
    x, y = int(round(left / down)), int(round(top / down))
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + side, width), min(y + side, height)
    if x1 <= x0 or y1 <= y0:
        return np.full((sizePx, sizePx, 3), GLASS, dtype=np.uint8)
    part = handle.readRegion((int(round(x0 * down)), int(round(y0 * down))), level, (x1 - x0, y1 - y0))
    if part.shape[:2] != (side, side):
        whole = np.full((side, side, 3), GLASS, dtype=np.uint8)
        whole[y0 - y : y1 - y, x0 - x : x1 - x] = part
        part = whole
    if side != sizePx:
        method = cv2.INTER_AREA if side > sizePx else cv2.INTER_LINEAR
        part = cv2.resize(part, (sizePx, sizePx), interpolation=method)
    return part


class ViewReader:
    """Reads views from many slides, keeping the most recently used ones open."""

    def __init__(self, reader: SlideReader, slides: dict[str, SlideAccess], maxOpen: int = 32) -> None:
        self._reader = reader
        self.slides = slides
        self._maxOpen = maxOpen
        self._open: OrderedDict[str, SlideHandle] = OrderedDict()

    def handle(self, slideId: str) -> SlideHandle:
        """Return an open slide."""
        if slideId in self._open:
            self._open.move_to_end(slideId)
        else:
            while len(self._open) >= self._maxOpen:
                self._open.popitem(last=False)[1].close()
            self._open[slideId] = self._reader.open(self.slides[slideId].path)
        return self._open[slideId]

    def read(self, slideId: str, centreX: float, centreY: float, sizePx: int, mpp: float) -> np.ndarray:
        """Read a view centred on a level-0 position."""
        native = self.slides[slideId].nativeMpp
        half = sizePx * mpp / native / 2.0
        return readView(self.handle(slideId), centreX - half, centreY - half, sizePx, mpp, native)

    def __getstate__(self) -> dict:
        """Drop open slides: a loader process has to open its own."""
        return {**self.__dict__, "_open": OrderedDict()}
