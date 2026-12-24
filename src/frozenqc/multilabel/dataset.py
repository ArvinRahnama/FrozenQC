"""Canvases for the multi-label model, read from slides on demand at any zoom.

Purpose:
    Close and wide views have to show the same artifacts, or the network could not learn
    to use one for the other. So artifacts are drawn once, into a canvas four views in
    size. Close views are cut from it, and the accompanying wide view shows the whole of
    it in its real surroundings.
"""

from __future__ import annotations

import itertools
import pickle
import queue
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from frozenqc.artifactseg.augment import TileAugmenter
from frozenqc.artifactseg.dataset import TileSpec
from frozenqc.multilabel.doubt import mistakenFolds
from frozenqc.multilabel.foldmaps import FOLD, MAP_MPP
from frozenqc.multilabel.inkmaps import INK
from frozenqc.multilabel.labelmaps import LabelMapStore
from frozenqc.multilabel.reference import ReferenceStore
from frozenqc.multilabel.targets import MultiLabelCompositor
from frozenqc.multilabel.taxonomy import TARGET_COUNT, VOID_ZOOM, bitsOf, hiddenBits
from frozenqc.multilabel.views import GLASS, MAX_ENLARGEMENT, ViewReader

# Half an octave either way, so the network meets every zoom and not six of them.
_ZOOM_JITTER = 0.45
# How far a view may slide off the mined tile, as a share of its own width.
_POSITION_JITTER = 0.35
# Mined positions are the corners of 256 um tiles.
_MINED_MICRONS = 256.0
# A canvas is this many views wide and high.
CANVAS_VIEWS = 2
# Close views start at multiples of this, so that they line up with their context.
CUT_STEP = 4
# Real folds are rare enough to be missed by chance. This share of the training
# canvases wide enough to show one is placed on one, and some are placed where an
# earlier model saw folds that are not there.
_FOLD_SHARE = 0.3
_MISTAKE_SHARE = 0.12
_FOLD_ZOOM = 0.9
# The same for real ink, on the third of the slides that have some.
_INK_SHARE = 0.25
# Coarsest view the network is ever given, with a little room for jitter.
_WIDEST_MPP = 8.8
# On slides, 4 um views get their context from 8, 2 from 4, and 0.5 from 2.
FIXED_WIDENING = {0.5: 4, 1.0: 2, 2.0: 2, 4.0: 2}
# Positions on slides too damaged to draw anything into.
SOURCE_WILD = "wild"
# Artifacts that hide or resemble each other are kept apart.
_DEALING_ORDER = (
    "fold", "markingDye", "outOfFocus", "tear", "stainDefect", "darkSpot", "compression", "bloodPooling",
    "iceCrystal", "bubbleEdge", "chatter", "fragmentation", "foreignObject",
)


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


@dataclass(frozen=True, slots=True, eq=False)
class CanvasSample:
    """A piece of tissue with drawn and measured artifacts, large enough for several views.

    Attributes:
        canvas: ``(1024, 1024, 3)`` picture the close views are cut from.
        targets: Its ``(1024, 1024, 2)`` packed labels.
        around: ``(512, 512, 3)`` wider view of the same place, showing the same artifacts.
        mpp: Microns per pixel of the canvas.
        widening: How many times coarser ``around`` is; 0 if there is no wider view.
        reference: The slide's five shades.
        patientId: Whose tissue it is.
    """

    canvas: np.ndarray
    targets: np.ndarray
    around: np.ndarray
    mpp: float
    widening: int
    reference: np.ndarray
    patientId: str


@dataclass(frozen=True, slots=True)
class LabelSources:
    """What was measured on the real slides."""

    ice: LabelMapStore
    folds: LabelMapStore
    ink: LabelMapStore
    doubts: LabelMapStore
    references: ReferenceStore


class CanvasDataset:
    """Canvases around chosen positions, at any zoom.

    Training canvases are composed afresh every epoch, at a drawn zoom. With
    ``fixedZooms`` the zoom goes round with the index, the artifacts are dealt out
    evenly, and a canvas never changes, so every model is scored on the same images.
    """

    def __init__(
        self,
        specs: tuple[TileSpec, ...],
        reader: ViewReader,
        compositor: MultiLabelCompositor,
        labels: LabelSources,
        viewPx: int,
        seed: int,
        plan: ZoomPlan | None = None,
        fixedZooms: tuple[float, ...] = (),
        colourJitter: TileAugmenter | None = None,
    ) -> None:
        self.specs = specs
        self._reader = reader
        self._compositor = compositor
        self._labels = labels
        self._viewPx = viewPx
        self._sizePx = CANVAS_VIEWS * viewPx
        self._seed = seed
        self._plan = plan
        self._fixedZooms = fixedZooms
        self._colourJitter = colourJitter

    def __len__(self) -> int:
        """Return the number of positions."""
        return len(self.specs)

    def __getitem__(self, key: int | tuple[int, int]) -> CanvasSample:
        """Return one canvas.

        Args:
            key: An index, or ``(epoch, index)``. The sampler sends the epoch with
                every index because the copies of the dataset outlive an epoch.
        """
        epoch, index = key if isinstance(key, tuple) else (0, key)
        spec = self.specs[index]
        slide = spec.slideId
        native = self._reader.slides[slide].nativeMpp
        rng = np.random.default_rng([self._seed, epoch, index])
        training = self._plan is not None
        mpp = self._plan.draw(native, rng) if training else self._fixedZooms[index % len(self._fixedZooms)]
        widening = drawWidening(mpp, rng) if training else FIXED_WIDENING.get(mpp, 0)
        x, y = self._place(spec, native, mpp, rng, training)
        span = self._sizePx * mpp
        left, top = x - span / 2, y - span / 2
        image = self._reader.read(slide, x / native, y / native, self._sizePx, mpp)
        labels = self._labels
        ice = folds = doubt = None
        if mpp > VOID_ZOOM[1] and labels.ice.has(slide):
            ice = labels.ice.crop(slide, left, top, self._sizePx, mpp)
        if mpp >= _FOLD_ZOOM and labels.folds.has(slide):
            folds = labels.folds.share(slide, FOLD, left, top, self._sizePx, mpp)
        if labels.doubts.has(slide):
            doubt = labels.doubts.crop(slide, left, top, self._sizePx, mpp)
        require = None
        if not training:
            # The zoom and the artifacts go round at different paces, so all pairs occur.
            require = dealtClasses(index // len(self._fixedZooms), hiddenBits(mpp))
        tile = self._compositor.compose(
            image, mpp, rng, ice, folds, doubt=doubt, require=require, untouched=spec.source == SOURCE_WILD
        )
        canvas, targets = tile.image, tile.targets
        around = np.full((self._viewPx, self._viewPx, 3), GLASS, dtype=np.uint8)
        if widening:
            inner = self._sizePx // widening
            small = cv2.resize(canvas, (inner, inner), interpolation=cv2.INTER_AREA)
            if inner == self._viewPx:
                around = small
            else:
                # Straight from the slide a picture may be read-only.
                around = self._reader.read(slide, x / native, y / native, self._viewPx, mpp * widening).copy()
                edge = (self._viewPx - inner) // 2
                around[edge : edge + inner, edge : edge + inner] = small
        reference = labels.references.get(slide)
        if training:
            canvas, around, reference = self._recolour((canvas, around, reference[None]), rng)
            reference = reference[0]
            turns, flip = int(rng.integers(4)), rng.random() < 0.5
            canvas, targets, around = (_turned(part, turns, flip) for part in (canvas, targets, around))
        return CanvasSample(
            np.ascontiguousarray(canvas), np.ascontiguousarray(targets), np.ascontiguousarray(around),
            mpp, widening, reference, spec.patientId,
        )

    def _place(
        self, spec: TileSpec, native: float, mpp: float, rng: np.random.Generator, training: bool
    ) -> tuple[float, float]:
        """Choose the centre of a canvas, in microns."""
        x, y = (edge * native + _MINED_MICRONS / 2 for edge in (spec.x, spec.y))
        where = self._wanted(spec.slideId, mpp, rng) if training else None
        if where is not None:
            ys, xs = np.nonzero(where)
            if xs.size:
                pick = int(rng.integers(xs.size))
                x, y = (xs[pick] + 0.5) * MAP_MPP, (ys[pick] + 0.5) * MAP_MPP
        reach = _POSITION_JITTER * self._sizePx * mpp
        return x + rng.uniform(-reach, reach), y + rng.uniform(-reach, reach)

    def _wanted(self, slideId: str, mpp: float, rng: np.random.Generator) -> np.ndarray | None:
        """Return where on a slide's label maps a canvas should go, or nothing in particular."""
        folds, ink, doubts = self._labels.folds, self._labels.ink, self._labels.doubts
        if ink.has(slideId) and rng.random() < _INK_SHARE:
            where = ink.load(slideId) == INK
            if where.any():
                return where
        if mpp >= _FOLD_ZOOM and folds.has(slideId):
            chance = rng.random()
            if chance < _FOLD_SHARE:
                return folds.load(slideId) == FOLD
            if chance < _FOLD_SHARE + _MISTAKE_SHARE and doubts.has(slideId):
                return mistakenFolds(doubts.load(slideId), folds.load(slideId))
        return None

    def _recolour(self, pictures: tuple[np.ndarray, ...], rng: np.random.Generator) -> list[np.ndarray]:
        """Change stain and tone of a canvas, its surroundings and its reference alike.

        The three have to change together: a slide stained more strongly has a more
        strongly stained reference.
        """
        jitter = self._colourJitter
        result = list(pictures)
        for change in (jitter._jitterStain, jitter._jitterTone):  # noqa: SLF001 - same package's own maths
            if rng.random() < jitter.policy.probability:
                seed = int(rng.integers(2**31))
                result = [change(picture, np.random.default_rng(seed)) for picture in result]
        return result


def _turned(picture: np.ndarray, turns: int, flip: bool) -> np.ndarray:
    """Rotate by quarter turns and mirror."""
    turned = np.rot90(picture, turns)
    return turned[:, ::-1] if flip else turned


def drawWidening(mpp: float, rng: np.random.Generator) -> int:
    """Return how much wider the accompanying view is, or 0 for none."""
    possible = [factor for factor in (2, 4) if mpp * factor <= _WIDEST_MPP]
    return int(rng.choice(possible)) if possible else 0


def dealtClasses(turn: int, hidden: int, count: int = 3) -> tuple[str, ...]:
    """Deal artifacts out in turn, so that every class occurs equally often.

    Args:
        turn: Number of the canvas.
        hidden: Bits of the classes its zoom cannot show.
        count: Artifacts per canvas.
    """
    visible = [name for name in _DEALING_ORDER if not hidden & bitsOf(name)]
    return tuple(visible[(turn * count + step) % len(visible)] for step in range(min(count, len(visible))))


def artifactPlaces(targets: np.ndarray, rng: np.random.Generator, most: int = 16) -> dict[int, np.ndarray]:
    """Return a few random points, as rows and columns, on every class that is present."""
    present = targets[..., 0] & ~targets[..., 1]
    places = {}
    for channel in range(TARGET_COUNT):
        spots = np.flatnonzero(present & np.uint16(1 << channel))
        if spots.size:
            chosen = spots[rng.integers(0, spots.size, min(most, spots.size))]
            places[channel] = np.stack(np.unravel_index(chosen, present.shape), axis=1)
    return places


class ViewFeed:
    """Cuts training views so that every step sees many different pieces of tissue.

    Preparing a canvas is slow, so each is used several times. Were its views used in the
    same step, a step would show one or two pieces of tissue, and a network learns little
    from that. So canvases wait in a pool, and each step takes one view from each of
    several of them.

    Small artifacts cover little of a canvas. Some views are therefore placed on an
    artifact, with every class that is present being equally likely, however small it is.

    Yields ``(batch, corners)``, where a corner is ``(canvas, y, x)``.
    """

    def __init__(
        self, canvases: ThreadedLoader, sampler: EpochSampler, batchSize: int, uses: int, kept: int,
        aimed: float, viewPx: int, seed: int,
    ) -> None:
        """Initialise the feed.

        Args:
            canvases: Yields one canvas at a time.
            sampler: Tells the epoch.
            batchSize: Views per step.
            uses: Views taken from one canvas in total.
            kept: Canvases waiting in the pool.
            aimed: Share of views placed on an artifact.
            viewPx: Side of a view.
            seed: Seed of the random draws.
        """
        self._canvases = canvases
        self._sampler = sampler
        self._batchSize = batchSize
        self._uses = uses
        self._kept = max(kept, batchSize)
        self._aimed = aimed
        self._viewPx = viewPx
        self._seed = seed

    def __len__(self) -> int:
        """Return the number of steps in an epoch."""
        return len(self._canvases) * self._uses // self._batchSize

    def __iter__(self) -> Iterator[tuple[CanvasBatch, list[tuple[int, int, int]]]]:
        """Yield the steps of an epoch."""
        rng = np.random.default_rng([self._seed, self._sampler.epoch, 11])
        pool: list[list[Any]] = []
        owed = steps = 0
        for canvas in self._canvases:
            pool.append([canvas, artifactPlaces(canvas.targets, rng), self._uses])
            if len(pool) <= self._kept:
                continue
            # From here on, as many views leave the pool as canvases bring in.
            owed += self._uses
            while owed >= self._batchSize and steps < len(self):
                owed -= self._batchSize
                steps += 1
                yield self._step(pool, rng)
        while steps < len(self):
            steps += 1
            yield self._step(pool, rng)

    def _step(
        self, pool: list[list[Any]], rng: np.random.Generator
    ) -> tuple[CanvasBatch, list[tuple[int, int, int]]]:
        """Take one view from each of several canvases."""
        # Those with most uses left go first, so that none is left over at the end.
        order = sorted(range(len(pool)), key=lambda row: (-pool[row][2], rng.random()))[: self._batchSize]
        corners = [(item, *self._corner(pool[row][1], rng)) for item, row in enumerate(order)]
        batch = collate([pool[row][0] for row in order])
        for row in order:
            pool[row][2] -= 1
        pool[:] = [entry for entry in pool if entry[2] > 0]
        return batch, corners

    def _corner(self, places: dict[int, np.ndarray], rng: np.random.Generator) -> tuple[int, int]:
        """Return the upper left corner of a view, on an artifact or anywhere."""
        reach = (CANVAS_VIEWS - 1) * self._viewPx
        corner = rng.integers(0, reach + 1, 2)
        if places and rng.random() < self._aimed:
            points = places[int(rng.choice(sorted(places)))]
            # The artifact may lie anywhere in the view, not always in its middle.
            corner = points[int(rng.integers(len(points)))] - rng.integers(0, self._viewPx, 2)
        y, x = (int(np.clip(edge, 0, reach)) // CUT_STEP * CUT_STEP for edge in corner)
        return y, x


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


@dataclass(frozen=True, slots=True, eq=False)
class CanvasBatch:
    """Several canvases as tensors; see :class:`CanvasSample`."""

    canvases: Any
    targets: Any
    around: Any
    mpp: Any
    widening: tuple[int, ...]
    references: Any
    patients: tuple[str, ...]


def collate(batch: list[CanvasSample]) -> CanvasBatch:
    """Stack canvases as compact integer tensors; widening happens on the GPU."""
    import torch

    return CanvasBatch(
        torch.from_numpy(np.stack([item.canvas for item in batch])),
        # Reinterpreted, not converted: sixteen bits are sixteen bits.
        torch.from_numpy(np.stack([item.targets for item in batch]).view(np.int16)),
        torch.from_numpy(np.stack([item.around for item in batch])),
        torch.tensor([item.mpp for item in batch], dtype=torch.float32),
        tuple(item.widening for item in batch),
        torch.from_numpy(np.stack([item.reference for item in batch])),
        tuple(item.patientId for item in batch),
    )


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
