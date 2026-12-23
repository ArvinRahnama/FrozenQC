"""Training-tile assembly for the frozen-section artifact model.

Purpose:
    Turn the clean pool and the annotation store into labelled tiles, on demand,
    at whichever ladder resolution is being trained.

    **Pixels are read, never stored.** A mined tile is four integers on disk and
    786 kB in memory, and re-reading it from the slide costs about ten
    milliseconds against a level-0 region. Materialising the training set instead
    would cost tens of gigabytes on a disk with 131 GB free, and -- worse -- would
    freeze the resolution into it, so the same pool could not serve the 2.0, 1.0
    and 0.5 um/px levels of the ladder. Reading on demand keeps one pool serving
    all three.

    **Synthetic tiles are composited fresh every epoch.** The recipe is derived
    from the epoch and the tile index rather than fixed, so the same clean tile
    carries different damage each time it is seen. That turns a pool of a few
    thousand clean tiles into an effectively unbounded training set, and it stops
    the model memorising particular composites. The cost is that a training run
    is only reproducible through its seed, not through a stored dataset -- which
    is why the seed is part of the experiment record.

    **This module deliberately does not import torch.** It implements the
    sequence protocol, which is all a ``DataLoader`` needs, so the dataset can be
    built and tested on a machine with no deep-learning stack installed. Tensor
    conversion belongs to the trainer.

Responsibilities:
    Tile specification, pixel reading, label assembly and provenance tracking.
    No compositing maths, no augmentation policy, no training.

Dependencies:
    Standard library, NumPy, OpenCV, and the artifactseg/wsi layers.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from frozenqc.artifactseg.constants import (
    CLASS_BACKGROUND,
    CLASS_COUNT,
    CLASS_TISSUE,
    IGNORE_INDEX,
    PROVENANCE_SYNTHETIC,
)
from frozenqc.artifactseg.cleanpool import CleanTileScreen, measureVacuolation
from frozenqc.artifactseg.maskcache import MaskPair, VacuolationMaskCache
from frozenqc.artifactseg.models import SlideAnnotations, TileSample
from frozenqc.artifactseg.raster import rasteriseRegions
from frozenqc.artifactseg.synthetic.base import tissueMaskOf
from frozenqc.artifactseg.synthetic.compositor import ArtifactCompositor
from frozenqc.utils.logging import getLogger
from frozenqc.wsi.interfaces import SlideHandle, SlideReader
from frozenqc.wsi.magnification import nativeMppOf

_logger = getLogger(__name__)

# Source of a tile's supervision, kept separate from its provenance: a tile can
# be synthetic-on-clean or drawn-by-a-human, and the sampler needs to mix them in
# a chosen ratio regardless of what provenance string each carries.
SOURCE_SYNTHETIC = "synthetic"
SOURCE_ANNOTATED = "annotated"


@dataclass(frozen=True, slots=True)
class SlideAccess:
    """Everything needed to read pixels from one slide.

    Attributes:
        slideId: The slide.
        patientId: Owning patient.
        path: Slide file path.
        nativeMpp: Level-0 microns per pixel.
    """

    slideId: str
    patientId: str
    path: Path
    nativeMpp: float


@dataclass(frozen=True, slots=True)
class TileSpec:
    """One tile to produce, before its pixels have been read.

    Attributes:
        slideId: Source slide.
        patientId: Source patient.
        x: Level-0 x of the tile's top-left corner.
        y: Level-0 y of the tile's top-left corner.
        source: :data:`SOURCE_SYNTHETIC` or :data:`SOURCE_ANNOTATED`.
    """

    slideId: str
    patientId: str
    x: int
    y: int
    source: str


class SlidePixelCache:
    """Opens slides lazily and keeps a bounded number of handles open.

    A dataloader worker touches a handful of slides repeatedly, so reopening per
    tile would dominate the read cost; keeping every slide in the cohort open at
    once would exhaust file handles. A small least-recently-used set is the right
    size for both.
    """

    def __init__(
        self, reader: SlideReader, slides: dict[str, SlideAccess], maxOpen: int = 32
    ) -> None:
        """Initialise the cache.

        Args:
            reader: The slide reader to open with.
            slides: Access records keyed by slide id.
            maxOpen: How many handles to keep open at once. Raised from 8 after
                measurement: opening a large SVS costs about a second, and a
                shuffled epoch touching more slides than the window means one
                open per tile. Sampling 400 tiles across 27 slides took over ten
                minutes at 8; it is seconds once the window covers the working
                set. Handles are cheap to hold and expensive to acquire.
        """
        self._reader = reader
        self._slides = slides
        self._maxOpen = max(1, maxOpen)
        self._open: dict[str, SlideHandle] = {}
        self._order: list[str] = []

    def access(self, slideId: str) -> SlideAccess:
        """Return the access record for a slide.

        Raises:
            KeyError: If the slide is not in this dataset.
        """
        if slideId not in self._slides:
            raise KeyError(f"Slide {slideId!r} is not part of this dataset.")
        return self._slides[slideId]

    def read(self, slideId: str, x: int, y: int, sizePx: int, mpp: float) -> np.ndarray:
        """Read one square tile at a target resolution.

        Args:
            slideId: The slide to read.
            x: Level-0 x of the tile's top-left corner.
            y: Level-0 y of the tile's top-left corner.
            sizePx: Output side length in pixels.
            mpp: Output microns per pixel.

        Returns:
            An ``(sizePx, sizePx, 3)`` ``uint8`` RGB tile.
        """
        access = self.access(slideId)
        handle = self._handle(slideId)
        scale = mpp / max(access.nativeMpp, 1e-6)
        level0Size = max(1, int(round(sizePx * scale)))
        region = handle.readRegion((int(x), int(y)), 0, (level0Size, level0Size))
        if region.shape[0] != sizePx or region.shape[1] != sizePx:
            # INTER_AREA when shrinking, which is the only correct choice for a
            # downsample: it averages the source pixels rather than sampling one,
            # and sampling one is how aliasing gets taught to a texture model.
            interpolation = (
                cv2.INTER_AREA if region.shape[0] > sizePx else cv2.INTER_LINEAR
            )
            region = cv2.resize(region, (sizePx, sizePx), interpolation=interpolation)
        return region

    def close(self) -> None:
        """Close every open handle."""
        for handle in self._open.values():
            handle.close()
        self._open.clear()
        self._order.clear()

    def __getstate__(self) -> dict:
        """Return picklable state, dropping every open handle.

        A dataloader worker is a separate process on Windows, so the dataset is
        pickled to reach it -- and an open slide handle wraps a ctypes pointer,
        which cannot be pickled at all. Without this the whole multi-worker path
        dies at startup with "ctypes objects containing pointers cannot be
        pickled", which is exactly what happened the first time it was run with
        more than zero workers.

        Dropping the handles is not merely a workaround, it is the correct
        semantics: a file handle belongs to the process that opened it, and a
        worker must open its own regardless. They reopen lazily on first use.
        """
        state = self.__dict__.copy()
        state["_open"] = {}
        state["_order"] = []
        return state

    def __setstate__(self, state: dict) -> None:
        """Restore in a worker process with no inherited handles."""
        self.__dict__.update(state)
        self._open = {}
        self._order = []

    def _handle(self, slideId: str) -> SlideHandle:
        """Return an open handle for a slide, opening or evicting as needed."""
        handle = self._open.get(slideId)
        if handle is not None:
            self._order.remove(slideId)
            self._order.append(slideId)
            return handle
        while len(self._order) >= self._maxOpen:
            evicted = self._order.pop(0)
            self._open.pop(evicted).close()
        handle = self._reader.open(self._slides[slideId].path)
        self._open[slideId] = handle
        self._order.append(slideId)
        return handle


class ArtifactTileDataset:
    """Produces labelled tiles from the clean pool and the annotation store.

    Implements the sequence protocol only, so it can be handed straight to a
    PyTorch ``DataLoader`` without this module depending on torch.
    """

    def __init__(
        self,
        specs: tuple[TileSpec, ...],
        pixels: SlidePixelCache,
        compositor: ArtifactCompositor,
        annotations: dict[str, SlideAnnotations],
        tileSize: int,
        mpp: float,
        seed: int,
        minLabelledFraction: float = 0.02,
        screen: CleanTileScreen | None = None,
        maskCache: VacuolationMaskCache | None = None,
    ) -> None:
        """Initialise the dataset.

        Args:
            specs: The tiles to produce, in a fixed order.
            pixels: The pixel reader.
            compositor: The synthetic compositor, used for
                :data:`SOURCE_SYNTHETIC` specs.
            annotations: Loaded annotations keyed by slide id, used for
                :data:`SOURCE_ANNOTATED` specs.
            tileSize: Output side length in pixels.
            mpp: Output microns per pixel.
            seed: Base seed. Combined with the epoch and the tile index to derive
                each tile's own generator, so a tile is reproducible from
                ``(seed, epoch, index)`` alone.
            minLabelledFraction: An annotated tile carrying less stated area than
                this is returned as all-ignore rather than as a mostly-blank
                example, so the batch is not padded with tiles that contribute
                almost no gradient.
            screen: The same screen the clean pool was mined with, used to
                measure each canvas's own freezing damage so it can be labelled
                rather than assumed absent. ``None`` reproduces the older
                behaviour -- every uncovered pixel called ``tissue`` -- which is
                what made the detector blind to ice crystal, so it is for
                replaying old experiments and nothing else.
            maskCache: Optional store for the vacuolation masks. They are a pure
                function of a fixed tile position, so without one they are
                recomputed every epoch -- measured at 30% of all dataloader
                time. The cache changes nothing about the labels, only how often
                they are derived.
        """
        self._specs = specs
        self._pixels = pixels
        self._compositor = compositor
        self._screen = screen
        self._maskCache = maskCache
        self._annotations = annotations
        self._tileSize = tileSize
        self._mpp = mpp
        self._seed = seed
        self._minLabelledFraction = minLabelledFraction
        self._epoch = 0

    def __len__(self) -> int:
        """Return the number of tiles."""
        return len(self._specs)

    def setEpoch(self, epoch: int) -> None:
        """Set the epoch, so synthetic tiles are recomposited differently.

        Called by the trainer before each epoch. Without it every epoch would
        show the model the same composites and the synthetic set would behave
        like a fixed dataset of its own size.
        """
        self._epoch = int(epoch)

    @property
    def specs(self) -> tuple[TileSpec, ...]:
        """Return the tile specifications, in order."""
        return self._specs

    def classCounts(self, sampleSize: int | None = None) -> np.ndarray:
        """Return per-class labelled-pixel counts over the dataset.

        Used to set the loss weights from the data rather than by assumption. A
        sample rather than the whole set by default, because compositing every
        tile to count its pixels costs as much as an epoch.

        Args:
            sampleSize: Tiles to sample. ``None`` uses all of them.

        Returns:
            A ``(CLASS_COUNT,)`` ``int64`` array.
        """
        indices: object = range(len(self._specs))
        if sampleSize is not None and sampleSize < len(self._specs):
            rng = np.random.default_rng(self._seed)
            # Sorted, so the sample is read slide by slide. Reading a scattered
            # sample in its scattered order reopens a slide per tile, which is
            # the difference between seconds and ten minutes.
            indices = np.sort(rng.choice(len(self._specs), size=sampleSize, replace=False))
        totals = np.zeros(CLASS_COUNT, dtype=np.int64)
        for index in indices:
            sample = self[int(index)]
            labels = sample.labels.ravel()
            stated = labels[labels != IGNORE_INDEX]
            if stated.size:
                totals += np.bincount(stated, minlength=CLASS_COUNT)[:CLASS_COUNT]
        return totals

    def __getitem__(self, index: int) -> TileSample:
        """Return one labelled tile."""
        spec = self._specs[index]
        image = self._pixels.read(spec.slideId, spec.x, spec.y, self._tileSize, self._mpp)
        if spec.source == SOURCE_SYNTHETIC:
            return self._synthetic(spec, image, index)
        return self._annotated(spec, image)

    def _synthetic(self, spec: TileSpec, image: np.ndarray, index: int) -> TileSample:
        """Composite artifacts into a clean tile and label them exactly."""
        # The seed is a pure function of (base seed, epoch, index), so any tile
        # in any epoch can be regenerated without replaying the run.
        rng = np.random.default_rng(
            (self._seed * 1_000_003 + self._epoch * 7919 + index) % (2**63 - 1)
        )
        tissue = tissueMaskOf(image)
        # The canvas is not clean; it is a real frozen section that passed a
        # screen. Measuring its freezing damage here, with the definition the
        # miner used, is what stops the label map from asserting that this
        # cohort's commonest defect is normal tissue.
        vacuolated = equivocal = None
        if self._screen is not None:
            masks = self._vacuolationOf(spec, tissue)
            vacuolated, equivocal = masks.damaged, masks.uncertain
        result = self._compositor.compose(image, rng, tissue, vacuolated, equivocal)
        return TileSample(
            slideId=spec.slideId,
            patientId=spec.patientId,
            x=spec.x,
            y=spec.y,
            mpp=self._mpp,
            image=result.image,
            labels=result.labels,
            provenance=PROVENANCE_SYNTHETIC,
            recipes=result.recipes,
        )

    def _vacuolationOf(self, spec: TileSpec, tissue: np.ndarray) -> MaskPair:
        """Return the canvas's freezing-damage masks, from cache where possible.

        The measurement depends only on the tile's pixels and the screen, and a
        synthetic tile is always read from the same pool position, so the answer
        cannot change between epochs. Deriving it once rather than forty times is
        the single largest saving available in this pipeline that does not move a
        label.
        """

        def measure() -> MaskPair:
            measured = measureVacuolation(tissue, self._mpp, self._screen)
            return MaskPair(damaged=measured.damaged, uncertain=measured.uncertain)

        if self._maskCache is None:
            return measure()
        return self._maskCache.get(spec.slideId, spec.x, spec.y, measure)

    def _annotated(self, spec: TileSpec, image: np.ndarray) -> TileSample:
        """Rasterise the annotations covering a tile."""
        annotations = self._annotations.get(spec.slideId)
        access = self._pixels.access(spec.slideId)
        scale = self._mpp / max(access.nativeMpp, 1e-6)
        if annotations is None:
            labels = np.full((self._tileSize, self._tileSize), IGNORE_INDEX, dtype=np.uint8)
            provenance = PROVENANCE_SYNTHETIC
        else:
            labels = rasteriseRegions(
                annotations.regions,
                (spec.x, spec.y),
                (self._tileSize, self._tileSize),
                scale,
            )
            provenance = _dominantProvenance(annotations, spec)
        stated = float((labels != IGNORE_INDEX).mean())
        if stated < self._minLabelledFraction:
            labels = np.full_like(labels, IGNORE_INDEX)
        return TileSample(
            slideId=spec.slideId,
            patientId=spec.patientId,
            x=spec.x,
            y=spec.y,
            mpp=self._mpp,
            image=image,
            labels=labels,
            provenance=provenance,
        )


def _dominantProvenance(annotations: SlideAnnotations, spec: TileSpec) -> str:
    """Return the weakest provenance contributing to a tile.

    Weakest, not strongest. A tile mixing an expert region and a machine-proposed
    one is only as trustworthy as its weakest part, and calling the whole tile
    expert because one polygon was would let machine proposals into a test set
    through the back door.
    """
    from frozenqc.artifactseg.constants import PROVENANCE_ORDER

    present = {region.provenance for region in annotations.regions}
    if not present:
        return PROVENANCE_SYNTHETIC
    return max(present, key=PROVENANCE_ORDER.index)


def buildSlideAccess(
    reader: SlideReader, slides: tuple[tuple[str, str, Path], ...]
) -> dict[str, SlideAccess]:
    """Open each slide once to record its native resolution.

    Args:
        reader: The slide reader.
        slides: ``(slideId, patientId, path)`` triples.

    Returns:
        Access records keyed by slide id. A slide whose resolution cannot be
        resolved is omitted with a warning rather than defaulted, because a wrong
        native resolution silently changes the physical size of every tile read
        from it.
    """
    access: dict[str, SlideAccess] = {}
    for slideId, patientId, path in slides:
        try:
            with reader.open(path) as handle:
                resolved = nativeMppOf(handle.metadata)
        except OSError as error:
            _logger.warning("Skipping %s: cannot open (%s).", slideId, error)
            continue
        if resolved is None:
            _logger.warning(
                "Skipping %s: reports neither microns-per-pixel nor objective power.", slideId
            )
            continue
        access[slideId] = SlideAccess(
            slideId=slideId, patientId=patientId, path=path, nativeMpp=resolved[0]
        )
    return access


def cleanTileSpecs(
    records: dict[str, dict], patients: dict[str, str], perSlideCap: int | None = None
) -> tuple[TileSpec, ...]:
    """Return synthetic tile specs from the clean-pool records.

    Args:
        records: Clean-pool payloads keyed by slide id.
        patients: Patient id keyed by slide id.
        perSlideCap: Most tiles to take from any one slide. Capping matters more
            than it looks: mining acceptance varies enormously between slides --
            some contribute hundreds of clean tiles and most contribute none --
            so an uncapped pool is dominated by a handful of unusually intact
            slides, and the model learns their particular tissue.

    Returns:
        The specs, ordered by slide then position so a run is deterministic.
    """
    specs: list[TileSpec] = []
    for slideId in sorted(records):
        tiles = records[slideId].get("tiles", [])
        if perSlideCap is not None:
            tiles = tiles[:perSlideCap]
        patientId = patients.get(slideId, "")
        specs.extend(
            TileSpec(
                slideId=slideId,
                patientId=patientId,
                x=int(tile["x"]),
                y=int(tile["y"]),
                source=SOURCE_SYNTHETIC,
            )
            for tile in tiles
        )
    return tuple(specs)


def annotatedTileSpecs(
    annotations: dict[str, SlideAnnotations],
    tileSize: int,
    mpp: float,
    nativeMpp: dict[str, float],
    stridePixels: int | None = None,
) -> tuple[TileSpec, ...]:
    """Return tile specs covering every annotated region.

    Tiles are laid on a grid over each region's bounding box rather than centred
    on it, so a large region contributes several tiles and a small one exactly
    one, and both are seen with their surrounding context.

    Args:
        annotations: Loaded annotations keyed by slide id.
        tileSize: Output side length in pixels.
        mpp: Output microns per pixel.
        nativeMpp: Level-0 resolution keyed by slide id.
        stridePixels: Step between tiles, in output pixels. Defaults to half the
            tile, giving 50% overlap so a region near a tile edge is also seen
            near a tile centre.

    Returns:
        The specs, de-duplicated and ordered.
    """
    step = stridePixels if stridePixels is not None else max(1, tileSize // 2)
    seen: set[tuple[str, int, int]] = set()
    specs: list[TileSpec] = []
    for slideId in sorted(annotations):
        record = annotations[slideId]
        scale = mpp / max(nativeMpp.get(slideId, mpp), 1e-6)
        level0Tile = int(round(tileSize * scale))
        level0Step = int(round(step * scale))
        for region in record.regions:
            left, top, right, bottom = region.bounds
            # Start half a tile before the region so its edge is not always at a
            # tile boundary, which would systematically deny the model context on
            # one side of every annotation.
            startX = left - level0Tile // 2
            startY = top - level0Tile // 2
            for y in range(startY, bottom + 1, max(1, level0Step)):
                for x in range(startX, right + 1, max(1, level0Step)):
                    key = (slideId, max(0, x), max(0, y))
                    if key in seen:
                        continue
                    seen.add(key)
                    specs.append(
                        TileSpec(
                            slideId=slideId,
                            patientId=record.patientId,
                            x=key[1],
                            y=key[2],
                            source=SOURCE_ANNOTATED,
                        )
                    )
    return tuple(specs)


def emptyLabels(tileSize: int) -> np.ndarray:
    """Return an all-ignore label map, for callers building a blank tile."""
    return np.full((tileSize, tileSize), IGNORE_INDEX, dtype=np.uint8)


def backgroundLabels(image: np.ndarray) -> np.ndarray:
    """Return a labels map asserting only tissue and background.

    Used where a tile is known to be clean but nothing else is claimed about it.
    """
    tissue = tissueMaskOf(image)
    return np.where(tissue, CLASS_TISSUE, CLASS_BACKGROUND).astype(np.uint8)


class SlideWindowSampler:
    """Yields tile indices shuffled within a rolling window of slides.

    A plain shuffle over a cohort-sized dataset is pathological here. Tiles are
    grouped by slide on disk, a slide is expensive to open and cheap to hold, and
    a uniformly shuffled epoch touches more distinct slides between repeats than
    any sane handle cache can hold -- so every tile costs a slide open.

    A plain slide-ordered pass fixes the I/O and breaks the statistics: with tens
    of tiles per slide, every batch would come from one slide and its gradients
    would be correlated.

    This is the middle. Slides are shuffled, then taken in windows of
    ``slidesPerWindow``; all the tiles of a window are shuffled together and
    emitted before the next window opens. Batches therefore mix that many slides,
    which is enough decorrelation for a batch of eight, while the handle cache
    only ever needs to hold one window.

    Implements the iterable-of-indices protocol a PyTorch ``DataLoader`` accepts
    as ``sampler``, without importing torch.
    """

    def __init__(
        self,
        specs: tuple[TileSpec, ...],
        slidesPerWindow: int = 16,
        seed: int = 0,
    ) -> None:
        """Initialise the sampler.

        Args:
            specs: The tile specifications, in dataset order.
            slidesPerWindow: Slides mixed together at any moment. Keep at or
                below the pixel cache's ``maxOpen``, or the window is larger than
                the cache and the thrashing returns.
            seed: Base seed; the order changes with the epoch.
        """
        self._bySlide: dict[str, list[int]] = {}
        for index, spec in enumerate(specs):
            self._bySlide.setdefault(spec.slideId, []).append(index)
        self._slidesPerWindow = max(1, slidesPerWindow)
        self._seed = seed
        self._epoch = 0
        self._length = len(specs)

    def setEpoch(self, epoch: int) -> None:
        """Change the order for a new epoch."""
        self._epoch = int(epoch)

    def __len__(self) -> int:
        """Return the number of indices yielded per epoch."""
        return self._length

    def __iter__(self):
        """Yield every tile index once, in window-shuffled order."""
        rng = np.random.default_rng((self._seed * 7919 + self._epoch) % (2**63 - 1))
        slides = sorted(self._bySlide)
        rng.shuffle(slides)
        for start in range(0, len(slides), self._slidesPerWindow):
            window = slides[start : start + self._slidesPerWindow]
            indices = [index for slideId in window for index in self._bySlide[slideId]]
            rng.shuffle(indices)
            yield from indices
