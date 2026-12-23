"""Labels measured on whole slides, kept on disk and read back under any view."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

_KEPT = 24


class LabelMapStore:
    """Small label maps, one per slide."""

    def __init__(self, directory: Path, mpp: float) -> None:
        """Initialise the store.

        Args:
            directory: Where the maps are. Different definitions need different ones.
            mpp: Microns per map pixel.
        """
        self.directory = directory
        self._mpp = mpp
        self._recent: dict[str, np.ndarray] = {}

    def path(self, slideId: str) -> Path:
        """Return where a slide's map is kept."""
        return self.directory / f"{slideId}.png"

    def has(self, slideId: str) -> bool:
        """Return whether a slide has been measured."""
        return self.path(slideId).is_file()

    def write(self, slideId: str, labels: np.ndarray) -> None:
        """Store a map; it appears only once complete."""
        self.directory.mkdir(parents=True, exist_ok=True)
        partial = self.directory / f"{slideId}.partial.png"
        cv2.imwrite(str(partial), labels)
        partial.replace(self.path(slideId))

    def load(self, slideId: str) -> np.ndarray:
        """Return a slide's whole map."""
        if slideId not in self._recent:
            if len(self._recent) >= _KEPT:
                self._recent.pop(next(iter(self._recent)))
            labels = cv2.imread(str(self.path(slideId)), cv2.IMREAD_GRAYSCALE)
            if labels is None:
                raise FileNotFoundError(self.path(slideId))
            self._recent[slideId] = labels
        return self._recent[slideId]

    def crop(self, slideId: str, leftUm: float, topUm: float, sizePx: int, mpp: float) -> np.ndarray:
        """Return the labels under a view, by position in microns from the slide corner."""
        labels = self.load(slideId)
        steps = (np.arange(sizePx) + 0.5) * mpp
        rows = np.floor((topUm + steps) / self._mpp).astype(int)
        columns = np.floor((leftUm + steps) / self._mpp).astype(int)
        values = labels[np.ix_(rows.clip(0, labels.shape[0] - 1), columns.clip(0, labels.shape[1] - 1))]
        values[(rows < 0) | (rows >= labels.shape[0])] = 0
        values[:, (columns < 0) | (columns >= labels.shape[1])] = 0
        return values

    def share(
        self, slideId: str, value: int, leftUm: float, topUm: float, sizePx: int, mpp: float
    ) -> np.ndarray:
        """Return how strongly one label covers each pixel of a view, with smooth edges."""
        labels = (self.load(slideId) == value).astype(np.float32)
        ratio = mpp / self._mpp
        shift = [edge / self._mpp + 0.5 * ratio - 0.5 for edge in (leftUm, topUm)]
        matrix = np.array([[ratio, 0.0, shift[0]], [0.0, ratio, shift[1]]])
        return cv2.warpAffine(
            labels, matrix, (sizePx, sizePx), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
