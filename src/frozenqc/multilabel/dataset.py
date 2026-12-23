"""Views for the multi-label model, read from slides on demand at any zoom."""

from __future__ import annotations

import itertools
import pickle
import queue
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np

from frozenqc.artifactseg.dataset import TileSpec
from frozenqc.multilabel.foldmaps import FOLD, MAP_MPP
from frozenqc.multilabel.labelmaps import LabelMapStore
from frozenqc.multilabel.targets import MultiLabelAugmenter, MultiLabelCompositor
from frozenqc.multilabel.taxonomy import VOID_ZOOM
from frozenqc.multilabel.views import MAX_ENLARGEMENT, ViewReader

# Half an octave either way, so the network meets every zoom and not six of them.
_ZOOM_JITTER = 0.45
# How far a view may slide off the mined tile, as a share of its own width.
_POSITION_JITTER = 0.35
# Mined positions are the corners of 256 um tiles.
_MINED_MICRONS = 256.0
# Real folds are rare enough to be missed by chance. This share of the training views
# wide enough to show one is placed on one.
_FOLD_SHARE = 0.35
_FOLD_ZOOM = 0.9


@dataclass(frozen=True, slots=True)
class ZoomPlan:
    """Which zooms are drawn, and how often."""

    zooms: tuple[float, ...]
    shares: tuple[float, ...]

    def draw(self, nativeMpp: float, rng: np.random.Generator) -> float:
        """Return a zoom this slide was scanned finely enough for."""
        limit = nativeMpp / MAX_ENLARGEMENT
        possible = [(z, s) for z, s in zip(self.zooms, self.shares, strict=True) if z >= limit]
        if not possible:
            return nativeMpp
        zooms, shares = zip(*possible, strict=True)
        zoom = rng.choice(zooms, p=np.array(shares) / sum(shares))
        zoom *= 2.0 ** rng.uniform(-_ZOOM_JITTER, _ZOOM_JITTER)
        return float(np.clip(zoom, max(limit, self.zooms[0]), self.zooms[-1]))


class MultiLabelViews:
    """A sequence of ``(image, targets, mpp, patientId)`` around mined positions.

    Training views are composed afresh every epoch, at a drawn zoom. With ``fixedZooms``
    the zoom goes round with the index and a view never changes, so every model is
    scored on the same images.
    """

    def __init__(
        self,
        specs: tuple[TileSpec, ...],
        reader: ViewReader,
        compositor: MultiLabelCompositor,
        iceMaps: LabelMapStore,
        foldMaps: LabelMapStore,
        sizePx: int,
        seed: int,
        plan: ZoomPlan | None = None,
        fixedZooms: tuple[float, ...] = (),
        augmenter: MultiLabelAugmenter | None = None,
    ) -> None:
        self.specs = specs
        self._reader = reader
        self._compositor = compositor
        self._iceMaps = iceMaps
        self._foldMaps = foldMaps
        self._sizePx = sizePx
        self._seed = seed
        self._plan = plan
        self._fixedZooms = fixedZooms
        self._augmenter = augmenter

    def __len__(self) -> int:
        """Return the number of positions."""
        return len(self.specs)

    def __getitem__(self, key: int | tuple[int, int]) -> tuple[np.ndarray, np.ndarray, float, str]:
        """Return one view.

        Args:
            key: An index, or ``(epoch, index)``. The sampler sends the epoch with
                every index because loader processes outlive an epoch and would
                otherwise keep composing the first one.
        """
        epoch, index = key if isinstance(key, tuple) else (0, key)
        spec = self.specs[index]
        native = self._reader.slides[spec.slideId].nativeMpp
        rng = np.random.default_rng([self._seed, epoch, index])
        mpp = self._plan.draw(native, rng) if self._plan else self._fixedZooms[index % len(self._fixedZooms)]
        span = self._sizePx * mpp
        shift = rng.uniform(-_POSITION_JITTER, _POSITION_JITTER, 2) * span
        x, y = (edge * native + _MINED_MICRONS / 2 for edge in (spec.x, spec.y))
        folded = mpp >= _FOLD_ZOOM and self._foldMaps.has(spec.slideId)
        if folded and self._plan and rng.random() < _FOLD_SHARE:
            x, y = self._onFold(spec.slideId, rng, (x, y))
        x, y = x + shift[0], y + shift[1]
        image = self._reader.read(spec.slideId, x / native, y / native, self._sizePx, mpp)
        ice = None
        if mpp > VOID_ZOOM[1] and self._iceMaps.has(spec.slideId):
            ice = self._iceMaps.crop(spec.slideId, x - span / 2, y - span / 2, self._sizePx, mpp)
        folds = None
        if folded:
            folds = self._foldMaps.share(spec.slideId, FOLD, x - span / 2, y - span / 2, self._sizePx, mpp)
        tile = self._compositor.compose(image, mpp, rng, ice, folds)
        pixels, targets = tile.image, tile.targets
        if self._augmenter is not None:
            pixels, targets = self._augmenter.apply(pixels, targets, rng)
        return np.ascontiguousarray(pixels), np.ascontiguousarray(targets), mpp, spec.patientId


    def _onFold(
        self, slideId: str, rng: np.random.Generator, otherwise: tuple[float, float]
    ) -> tuple[float, float]:
        """Return a point on a measured fold of the slide, in microns."""
        ys, xs = np.nonzero(self._foldMaps.load(slideId) == FOLD)
        if not xs.size:
            return otherwise
        pick = int(rng.integers(xs.size))
        return (xs[pick] + 0.5) * MAP_MPP, (ys[pick] + 0.5) * MAP_MPP


class EpochSampler:
    """Draws a fixed number of positions per epoch, mixing a window of slides at a time.

    Opening a slide is slow and holding it open is cheap, so positions are shuffled
    within groups of slides rather than across the cohort. Yields ``(epoch, index)``.
    """

    def __init__(
        self, specs: tuple[TileSpec, ...], tilesPerEpoch: int, seed: int, slidesPerWindow: int = 16
    ) -> None:
        self._bySlide: dict[str, list[int]] = {}
        for index, spec in enumerate(specs):
            self._bySlide.setdefault(spec.slideId, []).append(index)
        self._count = min(tilesPerEpoch, len(specs)) if tilesPerEpoch > 0 else len(specs)
        self._total = len(specs)
        self._seed = seed
        self._window = slidesPerWindow
        self.epoch = 0

    def __len__(self) -> int:
        """Return how many views one epoch yields."""
        return self._count

    def __iter__(self):
        """Yield the epoch's positions."""
        rng = np.random.default_rng([self._seed, self.epoch])
        wanted = np.zeros(self._total, dtype=bool)
        wanted[rng.choice(self._total, self._count, replace=False)] = True
        slides = sorted(self._bySlide)
        rng.shuffle(slides)
        for start in range(0, len(slides), self._window):
            group = [
                index
                for slide in slides[start : start + self._window]
                for index in self._bySlide[slide]
                if wanted[index]
            ]
            rng.shuffle(group)
            yield from ((self.epoch, index) for index in group)


def collate(batch: list[tuple[np.ndarray, np.ndarray, float, str]]):
    """Stack a batch as compact integer tensors; widening happens on the GPU."""
    import torch

    images = torch.from_numpy(np.stack([item[0] for item in batch]))
    # Reinterpreted, not converted: sixteen bits are sixteen bits.
    targets = torch.from_numpy(np.stack([item[1] for item in batch]).view(np.int16))
    zooms = torch.tensor([item[2] for item in batch], dtype=torch.float32)
    return images, targets, zooms, [item[3] for item in batch]


class ThreadedLoader:
    """Prepares batches ahead of time on threads of this process.

    A loader made of processes would load the deep-learning libraries once per
    process, about 2 GB each on Windows, which this machine does not have to spare.
    Threads share them. Reading, resizing and filtering release the interpreter, so
    threads do run side by side.

    Every thread works on its own copy of the dataset, because open slides cannot be
    shared safely while others are being closed.
    """

    def __init__(
        self,
        dataset: Any,
        batchSize: int,
        threads: int,
        sampler: Any = None,
        join: Callable[[list[Any]], Any] = collate,
        ahead: int = 4,
    ) -> None:
        """Initialise the loader.

        Args:
            dataset: Anything indexable that can be pickled.
            batchSize: Items per batch.
            threads: Items prepared at the same time.
            sampler: Order of the items; ``None`` takes each once, in order, and keeps
                a last, smaller batch. With a sampler that batch is dropped.
            join: Turns a list of items into a batch.
            ahead: Batches kept ready.
        """
        self._copies = [pickle.loads(pickle.dumps(dataset)) for _ in range(max(1, threads))]
        self._count = len(dataset)
        self._batchSize = batchSize
        self._sampler = sampler
        self._join = join
        self._ahead = ahead

    def __len__(self) -> int:
        """Return the number of batches."""
        if self._sampler is not None:
            return len(self._sampler) // self._batchSize
        return -(-self._count // self._batchSize)

    def __iter__(self) -> Iterator[Any]:
        """Yield the batches in order."""
        order = iter(self._sampler if self._sampler is not None else range(self._count))
        free: queue.SimpleQueue = queue.SimpleQueue()
        for copy in self._copies:
            free.put(copy)

        def prepare(key: Any) -> Any:
            dataset = free.get()
            try:
                return dataset[key]
            finally:
                free.put(dataset)

        with ThreadPoolExecutor(len(self._copies)) as pool:
            waiting: deque[list[Any]] = deque()

            def refill() -> None:
                while len(waiting) < self._ahead:
                    keys = list(itertools.islice(order, self._batchSize))
                    if not keys or (self._sampler is not None and len(keys) < self._batchSize):
                        return
                    waiting.append([pool.submit(prepare, key) for key in keys])

            try:
                refill()
                while waiting:
                    batch = self._join([job.result() for job in waiting.popleft()])
                    refill()
                    yield batch
            finally:
                for jobs in waiting:
                    for job in jobs:
                        job.cancel()
