"""Ice-damage labels for wide views, measured once at fine resolution.

Purpose:
    Ice voids are a few microns wide and vanish in a wide view, so what a wide view
    should be taught about ice has to be measured close up. This measures whole
    slides at 1 um/px with the two ice rules and keeps the outcome at 4 um/px:
    where both rules call damage, and where they disagree.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from frozenqc.artifactseg.cleanpool import CleanTileScreen, measureVacuolation
from frozenqc.artifactseg.synthetic.base import tissueMaskOf
from frozenqc.multilabel.views import readView
from frozenqc.multilabel.voids import VoidParameters, measureVoids
from frozenqc.utils.hashing import hashMapping
from frozenqc.wsi.interfaces import SlideHandle

MEASURE_MPP = 1.0
MAP_MPP = 4.0
AGREED, DISPUTED = 1, 2
_BLOCK = 1024
_MARGIN = 96
_FACTOR = int(MAP_MPP / MEASURE_MPP)


def measureSlide(
    handle: SlideHandle, nativeMpp: float, screen: CleanTileScreen, voids: VoidParameters
) -> np.ndarray:
    """Return the ice map of one slide: 0 none, 1 both rules, 2 disputed."""
    width, height = handle.metadata.levelDimensions[0]
    scale = MEASURE_MPP / nativeMpp
    columns, rows = int(np.ceil(width / scale / _BLOCK)), int(np.ceil(height / scale / _BLOCK))
    side = _BLOCK // _FACTOR
    result = np.zeros((rows * side, columns * side), dtype=np.uint8)
    glance = readOverview(handle)
    for row in range(rows):
        for column in range(columns):
            if not _hasTissue(glance, column, row, columns, rows, width / scale, height / scale):
                continue
            left, top = (column * _BLOCK - _MARGIN) * scale, (row * _BLOCK - _MARGIN) * scale
            image = readView(handle, left, top, _BLOCK + 2 * _MARGIN, MEASURE_MPP, nativeMpp)
            density = measureVacuolation(tissueMaskOf(image), MEASURE_MPP, screen)
            found = measureVoids(image, MEASURE_MPP, voids).field
            agreed = density.damaged & found
            disputed = (density.damaged | density.uncertain | found) & ~agreed
            inner = slice(_MARGIN, _MARGIN + _BLOCK)
            share = [
                cv2.resize(mask[inner, inner].astype(np.float32), (side, side), interpolation=cv2.INTER_AREA)
                for mask in (agreed, disputed)
            ]
            cell = np.zeros((side, side), dtype=np.uint8)
            cell[share[0] + share[1] >= 0.5] = DISPUTED
            cell[share[0] >= 0.5] = AGREED
            result[row * side : (row + 1) * side, column * side : (column + 1) * side] = cell
    return result


def readOverview(handle: SlideHandle) -> np.ndarray:
    """Return the grey thumbnail used to skip empty glass."""
    return cv2.cvtColor(handle.thumbnail(2048), cv2.COLOR_RGB2GRAY)


def _hasTissue(
    glance: np.ndarray, column: int, row: int, columns: int, rows: int, width: float, height: float
) -> bool:
    """Return whether a block holds anything darker than glass."""
    y0, y1 = (int(edge * _BLOCK / height * glance.shape[0]) for edge in (row, row + 1))
    x0, x1 = (int(edge * _BLOCK / width * glance.shape[1]) for edge in (column, column + 1))
    part = glance[y0 : max(y1, y0 + 1), x0 : max(x1, x0 + 1)]
    return part.size > 0 and float((part < np.percentile(glance, 95) - 12).mean()) > 0.02


class IceMapStore:
    """Ice maps on disk, one per slide, separate for every rule setting."""

    def __init__(self, cacheDir: Path, screen: CleanTileScreen, voids: VoidParameters) -> None:
        import dataclasses

        key = hashMapping(
            {
                "screen": [screen.solidDensity, screen.uncertainDensity, screen.vacuoleOpeningMicrons],
                "voids": dataclasses.asdict(voids),
                "mpp": [MEASURE_MPP, MAP_MPP],
            }
        )[:12]
        self.directory = cacheDir / "multilabel" / "icemaps" / key
        self._recent: dict[str, np.ndarray] = {}

    def path(self, slideId: str) -> Path:
        """Return where a slide's map is kept."""
        return self.directory / f"{slideId}.png"

    def has(self, slideId: str) -> bool:
        """Return whether a slide has been measured."""
        return self.path(slideId).is_file()

    def write(self, slideId: str, iceMap: np.ndarray) -> None:
        """Store a map; it appears only once complete."""
        self.directory.mkdir(parents=True, exist_ok=True)
        partial = self.directory / f"{slideId}.partial.png"
        cv2.imwrite(str(partial), iceMap)
        partial.replace(self.path(slideId))

    def crop(self, slideId: str, leftUm: float, topUm: float, sizePx: int, mpp: float) -> np.ndarray:
        """Return the labels under a view, by position in microns from the slide corner."""
        iceMap = self._load(slideId)
        steps = (np.arange(sizePx) + 0.5) * mpp
        rows = ((topUm + steps) / MAP_MPP).astype(int)
        columns = ((leftUm + steps) / MAP_MPP).astype(int)
        inside = np.ix_(rows.clip(0, iceMap.shape[0] - 1), columns.clip(0, iceMap.shape[1] - 1))
        values = iceMap[inside]
        values[(rows < 0) | (rows >= iceMap.shape[0])] = 0
        values[:, (columns < 0) | (columns >= iceMap.shape[1])] = 0
        return values

    def _load(self, slideId: str) -> np.ndarray:
        if slideId not in self._recent:
            if len(self._recent) >= 24:
                self._recent.pop(next(iter(self._recent)))
            iceMap = cv2.imread(str(self.path(slideId)), cv2.IMREAD_GRAYSCALE)
            if iceMap is None:
                raise FileNotFoundError(self.path(slideId))
            self._recent[slideId] = iceMap
        return self._recent[slideId]
