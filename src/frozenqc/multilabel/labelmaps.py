"""Labels measured on whole slides, kept on disk and read back under any view."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

# One cache for the whole process. Loader threads work on the same few slides, and a
# cache each would hold the same maps ten times over.
_KEPT = 40
_recent: OrderedDict[Path, np.ndarray] = OrderedDict()
_lock = Lock()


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
        with _lock:
            _recent.pop(self.path(slideId), None)

    def load(self, slideId: str) -> np.ndarray:
        """Return a slide's whole map."""
        path = self.path(slideId)
        with _lock:
            if path in _recent:
                _recent.move_to_end(path)
                return _recent[path]
        labels = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if labels is None:
            raise FileNotFoundError(path)
        labels.setflags(write=False)
        with _lock:
            _recent[path] = labels
            while len(_recent) > _KEPT:
                _recent.popitem(last=False)
        return labels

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
