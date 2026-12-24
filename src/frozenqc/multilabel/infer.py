"""Whole-slide inference: one mask per artifact class, seen at several zooms.

Purpose:
    Walk the tissue of a slide at each zoom, combine what the network says about every
    spot, and write a separate mask for every class, an uncertainty map and
    coordinates that map back onto the slide.

    The wide views come first. They are few, and their answers are kept as small
    maps. The closest view then walks the slide row by row, and each finished row is
    combined with the wide answers for the same place.

    Overlapping artifacts stay separate because each class is a bit of its own in a
    ``uint16`` map, which also keeps thirteen masks of a large section in memory at
    two bytes per pixel.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as functional

from frozenqc.artifact.reader import readSlideAtMpp
from frozenqc.artifactseg.tiling import cosineWindow
from frozenqc.artifactseg.training import standardise
from frozenqc.config.models import MultiLabelConfig, TissueConfig
from frozenqc.core.exceptions import InvalidSlideError
from frozenqc.multilabel.context import LOGIT_LIMIT, WIDE_MAP_MPP, contextFor, noContext
from frozenqc.multilabel.fusion import Fusion, packLogits, unpackLogits, zoomKey
from frozenqc.multilabel.reference import measureReference
from frozenqc.multilabel.shapes import removeImplausible
from frozenqc.multilabel.taxonomy import CLASSES, TARGET_COUNT, VOID_CHANNEL, bit
from frozenqc.multilabel.views import MAX_ENLARGEMENT, readView
from frozenqc.preprocessing.factory import TissueDetectorFactory
from frozenqc.wsi.interfaces import SlideHandle
from frozenqc.wsi.magnification import nativeMppOf

_OVERVIEW_MPP = 8.0
# Section detection. A trace is this many grey levels below glass; traces closer than
# the joining distance belong together; smaller islands are dust; and gaps up to the
# closing distance are damage inside the section, not glass around it.
_MIN_TRACE = 6.0
_JOIN_MICRONS = 40.0
_CLOSE_MICRONS = 160.0
_MIN_SECTION_MICRONS2 = 100_000.0
# Rows of output that are combined at once.
_STRIP_ROWS = 64
SECTION_ONLY = sum(bit(item.id) for item in CLASSES if item.layer != "above") | bit(VOID_CHANNEL)
# Opaque artifacts, and what cannot be judged beneath them.
OPAQUE = sum(bit(item.id) for item in CLASSES if item.hides)
BENEATH = sum(bit(item.id) for item in CLASSES if item.layer == "section" and not item.hides) | bit(VOID_CHANNEL)


@dataclass(frozen=True, slots=True)
class OutputGrid:
    """A regular pixel grid laid over one slide.

    Attributes:
        width: Width in pixels.
        height: Height in pixels.
        scale: Level-0 pixels per grid pixel.
        nativeMpp: Level-0 microns per pixel.
    """

    width: int
    height: int
    scale: float
    nativeMpp: float

    @property
    def mpp(self) -> float:
        """Return the microns per grid pixel."""
        return self.scale * self.nativeMpp

    def toLevel0(self, x: float, y: float) -> tuple[int, int]:
        """Map a grid pixel corner to level-0 coordinates."""
        return int(round(x * self.scale)), int(round(y * self.scale))


@dataclass(frozen=True, slots=True, eq=False)
class SlideMaps:
    """Everything predicted for one slide, on the output grid.

    Attributes:
        grid: The output grid.
        bits: ``uint16`` map; bit k is class k, bit 13 the ice voids.
        entropy: ``uint8`` map of the largest binary entropy over the classes,
            255 meaning one bit.
        examined: Where the network was run.
        section: The tissue section, closed across its own gaps.
        zooms: The zooms that were combined.
        tiles: Number of views run.
        seconds: Wall-clock time.
        probabilities: Optional ``(C, H, W)`` ``uint8`` probabilities.
    """

    grid: OutputGrid
    bits: np.ndarray
    entropy: np.ndarray
    examined: np.ndarray
    section: np.ndarray
    zooms: tuple[float, ...]
    tiles: int
    seconds: float
    probabilities: np.ndarray | None = None


def tileOrigins(extent: int, size: int, stride: int) -> list[int]:
    """Return tile starts covering ``extent``; the last tile ends at the edge."""
    if extent <= size:
        return [0]
    starts = list(range(0, extent - size, stride))
    return [*starts, extent - size]


def _ellipse(microns: float, mpp: float) -> np.ndarray:
    """Return an elliptical kernel of a physical diameter."""
    side = int(max(3, round(microns / mpp))) | 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))


def sectionOf(overview: np.ndarray, mpp: float, stained: np.ndarray) -> np.ndarray:
    """Return the tissue section, including tissue reduced to a thin lace by ice.

    Any trace of material darker than the slide's own glass counts. Traces are
    joined over a few cells, specks are dropped, and what remains is closed over
    the widest gaps ice leaves.

    Args:
        overview: The slide at low resolution, RGB.
        mpp: Its microns per pixel.
        stained: Tissue and ink found by the ordinary detector; always included.
    """
    grey = cv2.cvtColor(overview, cv2.COLOR_RGB2GRAY).astype(np.float32)
    bright = grey[grey >= np.percentile(grey, 60)]
    glass = float(np.median(bright))
    noise = 1.4826 * float(np.median(np.abs(bright - glass)))
    trace = grey < glass - max(_MIN_TRACE, 4.0 * noise)
    joined = cv2.morphologyEx(trace.astype(np.uint8), cv2.MORPH_CLOSE, _ellipse(_JOIN_MICRONS, mpp))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    large = stats[:, cv2.CC_STAT_AREA] * mpp**2 >= _MIN_SECTION_MICRONS2
    large[0] = False
    material = (large[labels] | stained).astype(np.uint8)
    return cv2.morphologyEx(material, cv2.MORPH_CLOSE, _ellipse(_CLOSE_MICRONS, mpp)).astype(bool)


class PackedAnswers:
    """Answers kept in one byte each, unpacked only where they are looked at."""

    def __init__(self, packed: torch.Tensor) -> None:
        self._packed = packed
        self.shape = packed.shape
        self.device = packed.device

    def __getitem__(self, place: tuple[slice, ...]) -> torch.Tensor:
        """Return part of the answers as logits."""
        return unpackLogits(self._packed[place])


class RowBlender:
    """Blends overlapping tiles and hands over finished rows, holding one tile height."""

    def __init__(
        self,
        grid: OutputGrid,
        cell: int,
        device: str,
        sink: Callable[[int, torch.Tensor, torch.Tensor], None],
    ) -> None:
        """Initialise the blender.

        Args:
            grid: The grid the tiles lie on.
            cell: Tile side on that grid.
            device: Torch device.
            sink: Receives the first row, ``(14, rows, width)`` logits and a boolean
                map of where there were any.
        """
        self._grid = grid
        self._cell = cell
        self._sink = sink
        self._canvas = torch.zeros((TARGET_COUNT, cell, grid.width), device=device)
        self._weight = torch.zeros((cell, grid.width), device=device)
        self._window = torch.from_numpy(cosineWindow(cell)).to(device).float()
        self._top = 0

    def add(self, y: int, lefts: list[int], logits: torch.Tensor) -> None:
        """Add tiles of one row; rows must come from top to bottom."""
        while y > self._top:
            self._emit(min(y - self._top, self._cell))
        for left, item in zip(lefts, logits, strict=True):
            self._canvas[:, :, left : left + self._cell] += item * self._window
            self._weight[:, left : left + self._cell] += self._window

    def finish(self) -> None:
        """Hand over what is left."""
        while self._top < self._grid.height:
            self._emit(min(self._cell, self._grid.height - self._top))

    def _emit(self, rows: int) -> None:
        keep = min(rows, self._grid.height - self._top)
        # In thin strips: a whole row of tiles from a wide slide, times every class and
        # zoom, does not fit on a small graphics card.
        for start in range(0, keep, _STRIP_ROWS):
            strip = slice(start, min(start + _STRIP_ROWS, keep))
            weight = self._weight[strip]
            self._sink(self._top + start, self._canvas[:, strip] / weight.clamp_min(1e-6), weight > 0)
        self._canvas = torch.cat([self._canvas[:, rows:], torch.zeros_like(self._canvas[:, :rows])], 1)
        self._weight = torch.cat([self._weight[rows:], torch.zeros_like(self._weight[:rows])], 0)
        self._top += rows


class SlideSegmenter:
    """Runs a trained network over whole slides."""

    def __init__(
        self,
        network: Any,
        record: dict[str, Any],
        settings: MultiLabelConfig,
        tissue: TissueConfig,
        device: str,
    ) -> None:
        """Initialise the segmenter.

        Args:
            network: The trained network.
            record: Its ``model.json``. The view size, thresholds and the way zooms are
                combined come from there, not from the current configuration.
            settings: Inference settings.
            tissue: Tissue-detection settings.
            device: Torch device.
        """
        self._network = network
        self._settings = settings
        self._device = device
        self._detector = TissueDetectorFactory.createDetector(tissue)
        self._tileSize = int(record["settings"]["tileSize"])
        self._fusions = {key: Fusion.fromRecord(item) for key, item in record["fusions"].items()}
        self._zooms = max((item.zooms for item in self._fusions.values()), key=len)
        self._single = {
            float(zoom): (np.array(item["thresholds"]), np.array(item["temperatures"]))
            for zoom, item in record["singleZoom"].items()
        }
        self._bits = (1 << torch.arange(TARGET_COUNT, device=device, dtype=torch.int32)).view(-1, 1, 1)

    @torch.no_grad()
    def logits(
        self, images: torch.Tensor, mpp: float, reference: np.ndarray, context: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return ``(B, 14, H, W)`` logits for ``uint8`` views at one zoom.

        Args:
            images: The views.
            mpp: Their microns per pixel.
            reference: The five shades of the slide they are from.
            context: What a wider view said about each, if there was one.
        """
        count = images.shape[0]
        shades = torch.from_numpy(reference).to(self._device).float()[None].expand(count, -1, -1) / 255.0
        if context is None:
            context = noContext(count, images.shape[1], self._device)
        with torch.autocast(self._device, enabled=self._device == "cuda"):
            zooms = torch.full((count,), mpp, device=self._device)
            return self._network(standardise(images, self._device), zooms, shades, context).float()

    def segmentTile(self, rgb: np.ndarray, mpp: float) -> np.ndarray:
        """Return the packed masks of one picture taken at any zoom.

        Uses the picture alone, with the thresholds learned nearest to its zoom.
        """
        nearest = min(self._single, key=lambda zoom: abs(np.log2(zoom / mpp)))
        thresholds = torch.as_tensor(self._single[nearest][0], device=self._device).float()
        logits = self.logits(torch.from_numpy(rgb)[None], mpp, measureReference(rgb))[0]
        found = torch.sigmoid(logits) >= thresholds.view(-1, 1, 1)
        return (found.int() * self._bits).sum(0).cpu().numpy().astype(np.uint16)

    @property
    def thresholds(self) -> np.ndarray:
        """Return the thresholds used when every zoom is available."""
        return self._fusions[zoomKey(self._zooms)].thresholds

    def zoomsFrom(self, closest: float) -> tuple[float, ...]:
        """Return the zooms that are no closer than this many um per pixel."""
        return tuple(zoom for zoom in self._zooms if zoom >= closest)

    def usableZooms(self, nativeMpp: float) -> tuple[float, ...]:
        """Return the zooms a slide was scanned finely enough for.

        Raises:
            InvalidSlideError: If there are none.
        """
        zooms = tuple(zoom for zoom in self._zooms if zoom >= nativeMpp / MAX_ENLARGEMENT)
        if zoomKey(zooms) not in self._fusions:
            raise InvalidSlideError(f"The slide is scanned at {nativeMpp:.2f} um/px, too coarse for this model.")
        return zooms

    @torch.no_grad()
    def run(self, handle: SlideHandle, closest: float = 0.0) -> SlideMaps:
        """Segment one slide.

        Args:
            handle: The open slide.
            closest: Leave out views closer than this many um per pixel. Wide views
                alone take a few seconds.

        Raises:
            InvalidSlideError: If the slide reports no resolution or is scanned too
                coarsely for this model.
        """
        started = time.time()
        resolved = nativeMppOf(handle.metadata)
        if resolved is None:
            raise InvalidSlideError("The slide reports neither resolution nor magnification.")
        native = resolved[0]
        zooms = self.usableZooms(max(native, closest * MAX_ENLARGEMENT))
        fusion = self._fusions[zoomKey(zooms)]
        grid = self._grid(handle, max(self._settings.outputMpp, zooms[0]), native)
        section, examined, reference = self._tissue(handle, grid)
        count = 0
        wide: list[tuple[OutputGrid, torch.Tensor]] = []
        # From the widest view inwards, so that each can tell the next what it saw.
        for zoom in reversed(zooms[1:]):
            wideMap, tiles = self._wide(handle, zoom, grid, examined, reference, wide[0] if wide else None)
            wide.insert(0, wideMap)
            count += tiles

        bits = np.zeros((grid.height, grid.width), dtype=np.uint16)
        entropy = np.zeros((grid.height, grid.width), dtype=np.uint8)
        maps = (
            np.zeros((TARGET_COUNT, grid.height, grid.width), dtype=np.uint8)
            if self._settings.writeProbabilities
            else None
        )
        thresholds = torch.as_tensor(fusion.thresholds, device=self._device).float().view(-1, 1, 1)

        def combine(top: int, close: torch.Tensor, seen: torch.Tensor) -> None:
            """Turn finished rows of the closest view into output."""
            if not seen.any():
                return
            answers = [close, *(sampleRows(item, grid, top, close.shape[1], self._device) for item in wide)]
            values = fusion.combine(answers)
            rows = slice(top, top + close.shape[1])
            bits[rows] = (((values >= thresholds) * self._bits).sum(0) * seen).cpu().numpy().astype(np.uint16)
            p = values[:VOID_CHANNEL].clamp(1e-6, 1 - 1e-6)
            uncertain = -(p * p.log2() + (1 - p) * (1 - p).log2()).amax(0) * seen
            entropy[rows] = (uncertain * 255).byte().cpu().numpy()
            if maps is not None:
                maps[:, rows] = (values * seen * 255).byte().cpu().numpy()

        count += self._walk(handle, zooms[0], grid, examined, combine, reference, wide[0] if wide else None)
        bits[~section] &= ~np.uint16(SECTION_ONLY)
        clearBeneathOpaque(bits)
        bits[~examined] = 0
        entropy[~examined] = 0
        cleaned = removeImplausible(bits, grid.mpp)
        return SlideMaps(
            grid, cleaned, entropy, examined, section, zooms, count, time.time() - started, maps
        )

    @staticmethod
    def _grid(handle: SlideHandle, mpp: float, native: float) -> OutputGrid:
        """Return the grid of one resolution over the whole slide."""
        width, height = handle.metadata.levelDimensions[0]
        scale = mpp / native
        return OutputGrid(int(np.ceil(width / scale)), int(np.ceil(height / scale)), scale, native)

    def _wide(
        self,
        handle: SlideHandle,
        zoom: float,
        output: OutputGrid,
        examined: np.ndarray,
        reference: np.ndarray,
        wider: tuple[OutputGrid, torch.Tensor] | None,
    ) -> tuple[tuple[OutputGrid, torch.Tensor], int]:
        """Return the answers at a wide zoom as a small map, and the views it took."""
        grid = self._grid(handle, max(WIDE_MAP_MPP, zoom), output.nativeMpp)
        # Unseen places say "nothing here", which is what empty glass is.
        result = torch.full((TARGET_COUNT, grid.height, grid.width), -127, dtype=torch.int8)

        def keep(top: int, values: torch.Tensor, seen: torch.Tensor) -> None:
            packed = packLogits(torch.where(seen, values, torch.full_like(values, -LOGIT_LIMIT)))
            result[:, top : top + values.shape[1]] = packed.cpu()

        wanted = self._transfer(examined, output, grid)
        return (grid, result), self._walk(handle, zoom, grid, wanted, keep, reference, wider)

    @staticmethod
    def _transfer(mask: np.ndarray, source: OutputGrid, target: OutputGrid) -> np.ndarray:
        """Sample a mask of one grid at the pixel centres of another."""
        ratio = target.scale / source.scale
        rows = (((np.arange(target.height) + 0.5) * ratio).astype(int)).clip(0, mask.shape[0] - 1)
        columns = (((np.arange(target.width) + 0.5) * ratio).astype(int)).clip(0, mask.shape[1] - 1)
        return mask[np.ix_(rows, columns)]

    def _walk(
        self,
        handle: SlideHandle,
        zoom: float,
        grid: OutputGrid,
        wanted: np.ndarray,
        sink: Callable[[int, torch.Tensor, torch.Tensor], None],
        reference: np.ndarray,
        wider: tuple[OutputGrid, torch.Tensor] | None,
    ) -> int:
        """Run the network over the wanted area at one zoom and return the number of views."""
        factor = max(1, int(round(grid.mpp / zoom)))
        cell = self._tileSize // factor
        # Tiles may reach past the edge of a small slide; the map is padded for them.
        padded = OutputGrid(max(grid.width, cell), max(grid.height, cell), grid.scale, grid.nativeMpp)

        def trimmed(top: int, values: torch.Tensor, seen: torch.Tensor) -> None:
            rows = min(values.shape[1], grid.height - top)
            if rows > 0:
                sink(top, values[:, :rows, : grid.width], seen[:rows, : grid.width])

        blender = RowBlender(padded, cell, self._device, trimmed)
        stride = max(1, int(round(cell * (1.0 - self._settings.overlap))))
        lefts = tileOrigins(padded.width, cell, stride)
        rows = [
            (y, [x for x in lefts if wanted[y : y + cell, x : x + cell].any()])
            for y in tileOrigins(padded.height, cell, stride)
        ]
        count = 0
        for y, xs, images in self._read(handle, zoom, grid, rows):
            context = None
            if wider is not None:
                source, said = wider
                ratio = grid.scale / source.scale
                context = torch.stack(
                    [
                        contextFor(PackedAnswers(said), y * ratio, x * ratio, cell * ratio, self._tileSize)
                        for x in xs
                    ]
                ).to(self._device)
            logits = self.logits(images, zoom, reference, context).clamp(-LOGIT_LIMIT, LOGIT_LIMIT)
            blender.add(y, xs, functional.avg_pool2d(logits, factor) if factor > 1 else logits)
            count += len(xs)
        blender.finish()
        return count

    def _tissue(
        self, handle: SlideHandle, grid: OutputGrid
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the section, the wider area to examine, and the slide's own shades.

        Ordinary tissue detection leaves out ink and drops tissue so vacuolated that
        little stain is left, which are the parts of a slide with most to find.
        Both are added back.
        """
        overview, step = readSlideAtMpp(handle, _OVERVIEW_MPP, self._settings.readWorkers)
        mpp = step * grid.nativeMpp
        stained = self._detector.detect(overview) | self._detector.detectMarker(overview)
        section = sectionOf(overview, mpp, stained).astype(np.uint8)
        reach = int(max(1, round(self._settings.marginMicrons / mpp))) * 2 + 1
        wide = cv2.dilate(section, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach)))
        # Sampled at pixel centres, so the overview's own rounding of the slide size
        # cannot shift the mask.
        source = OutputGrid(section.shape[1], section.shape[0], step, grid.nativeMpp)
        return (
            self._transfer(section, source, grid).astype(bool),
            self._transfer(wide, source, grid).astype(bool),
            measureReference(overview),
        )

    def _read(
        self, handle: SlideHandle, zoom: float, grid: OutputGrid, rows: list[tuple[int, list[int]]]
    ) -> Iterator[tuple[int, list[int], torch.Tensor]]:
        """Yield batches of views from one row at a time, reading ahead in threads."""
        size = self._settings.batchSizeInference
        batches = [
            (y, row[start : start + size]) for y, row in rows for start in range(0, len(row), size)
        ]

        def readTile(x: int, y: int) -> np.ndarray:
            return readView(handle, x * grid.scale, y * grid.scale, self._tileSize, zoom, grid.nativeMpp)

        with ThreadPoolExecutor(self._settings.readWorkers) as pool:
            ahead = 4
            pending = [[pool.submit(readTile, x, y) for x in xs] for y, xs in batches[:ahead]]
            for index, (y, xs) in enumerate(batches):
                images = torch.from_numpy(np.stack([job.result() for job in pending.pop(0)]))
                if index + ahead < len(batches):
                    nextY, nextXs = batches[index + ahead]
                    pending.append([pool.submit(readTile, x, nextY) for x in nextXs])
                yield y, xs, images


def sampleRows(
    wide: tuple[OutputGrid, torch.Tensor], grid: OutputGrid, top: int, rows: int, device: str
) -> torch.Tensor:
    """Read a wide map, by interpolation, at some rows of the output grid."""
    source, values = wide
    ratio = grid.scale / source.scale

    def positions(first: int, count: int, limit: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        centre = (torch.arange(first, first + count, dtype=torch.float64) + 0.5) * ratio - 0.5
        centre = centre.clamp(0, limit - 1)
        low = centre.floor().long()
        return low, (low + 1).clamp_max(limit - 1), (centre - low).float()

    y0, y1, fy = positions(top, rows, source.height)
    x0, x1, fx = positions(0, grid.width, source.width)
    first = int(y0[0])
    strip = unpackLogits(values[:, first : int(y1[-1]) + 1].to(device))
    y0, y1, x0, x1 = (index.to(device) for index in (y0 - first, y1 - first, x0, x1))
    fy, fx = fy.to(device).view(1, -1, 1), fx.to(device).view(1, 1, -1)
    lines = strip[:, y0] * (1 - fy) + strip[:, y1] * fy
    return lines[:, :, x0] * (1 - fx) + lines[:, :, x1] * fx


def clearBeneathOpaque(bits: np.ndarray) -> None:
    """Withdraw, in place, every statement about tissue that ink or debris covers.

    The network is taught that nothing is known there, so what it says there means
    nothing. Left in, black ink was reported as a fold as well.
    """
    bits[(bits & np.uint16(OPAQUE)) != 0] &= ~np.uint16(BENEATH)
