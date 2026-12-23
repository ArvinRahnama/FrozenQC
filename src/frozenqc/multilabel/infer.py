"""Whole-slide inference: one mask per artifact class.

Purpose:
    Walk the tissue of a slide in overlapping tiles, blend the tile probabilities,
    and write a separate mask for every class, an uncertainty map and coordinates
    that map back onto the slide.

    Overlapping artifacts stay separate because each class is a bit of its own in a
    ``uint16`` map, which also keeps thirteen masks of a large section in memory at
    two bytes per pixel.

    Geometry: a tile covers ``round(tileSize * mpp / nativeMpp)`` level-0 pixels, as
    in training. The output grid is laid over the slide at ``scale`` level-0 pixels
    per output pixel, and every tile starts on a grid pixel.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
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
from frozenqc.multilabel.taxonomy import CLASSES, TARGET_COUNT, VOID_CHANNEL, bit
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
# A slide coarser than this cannot supply the detail the model was trained on.
_MAX_NATIVE_RATIO = 1.25
# Classes processed side by side. Each needs a label image of four bytes per pixel,
# so this is bounded by memory, not by cores.
CLASS_THREADS = 3
SECTION_ONLY = sum(bit(item.id) for item in CLASSES if item.layer != "above") | bit(VOID_CHANNEL)


@dataclass(frozen=True, slots=True)
class OutputGrid:
    """The output pixel grid of one slide.

    Attributes:
        width: Output width in pixels.
        height: Output height in pixels.
        scale: Level-0 pixels per output pixel.
        nativeMpp: Level-0 microns per pixel.
    """

    width: int
    height: int
    scale: float
    nativeMpp: float

    @property
    def mpp(self) -> float:
        """Return the exact microns per output pixel."""
        return self.scale * self.nativeMpp

    def toLevel0(self, x: float, y: float) -> tuple[int, int]:
        """Map an output pixel corner to level-0 coordinates."""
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
        tiles: Number of tiles run.
        seconds: Wall-clock time.
        probabilities: Optional ``(C, H, W)`` ``uint8`` probabilities.
    """

    grid: OutputGrid
    bits: np.ndarray
    entropy: np.ndarray
    examined: np.ndarray
    section: np.ndarray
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
            record: Its ``model.json``. Geometry, thresholds and temperatures come
                from there, not from the current configuration, so a model is always
                run the way it was trained.
            settings: Inference settings.
            tissue: Tissue-detection settings.
            device: Torch device.
        """
        self._network = network
        self._settings = settings
        self._device = device
        self._detector = TissueDetectorFactory.createDetector(tissue)
        self._tileSize = int(record["settings"]["tileSize"])
        self._mpp = float(record["settings"]["mpp"])
        self._factor = int(round(settings.outputMpp / self._mpp))
        self._cell = self._tileSize // self._factor
        shape = (1, TARGET_COUNT, 1, 1)
        self._thresholds = torch.tensor(record["thresholds"], device=device).view(shape).float()
        self._temperatures = torch.tensor(record["temperatures"], device=device).view(shape).float()
        self._window = torch.from_numpy(cosineWindow(self._cell)).to(device).float()
        self._bits = (1 << torch.arange(TARGET_COUNT, device=device, dtype=torch.int32)).view(-1, 1, 1)

    @torch.no_grad()
    def probabilities(self, images: torch.Tensor) -> torch.Tensor:
        """Return calibrated ``(B, 14, H, W)`` probabilities for ``uint8`` tiles."""
        with torch.autocast(self._device, enabled=self._device == "cuda"):
            logits = self._network(standardise(images, self._device))
        return torch.sigmoid(logits.float() / self._temperatures)

    def calibratedThresholds(self) -> torch.Tensor:
        """Return the thresholds on the calibrated scale.

        They were chosen on uncalibrated probabilities; scaling the logit moves the
        threshold with it, so the mask is the same either way.
        """
        return torch.sigmoid(torch.logit(self._thresholds.clamp(1e-4, 1 - 1e-4)) / self._temperatures)

    def segmentTile(self, rgb: np.ndarray) -> np.ndarray:
        """Return the packed masks of one tile at the model's resolution."""
        found = self.probabilities(torch.from_numpy(rgb)[None])[0] >= self.calibratedThresholds()[0]
        return (found.int() * self._bits).sum(0).cpu().numpy().astype(np.uint16)

    @torch.no_grad()
    def run(self, handle: SlideHandle) -> SlideMaps:
        """Segment one slide.

        Raises:
            InvalidSlideError: If the slide reports no resolution or is scanned too
                coarsely for this model.
        """
        started = time.time()
        resolved = nativeMppOf(handle.metadata)
        if resolved is None:
            raise InvalidSlideError("The slide reports neither resolution nor magnification.")
        native = resolved[0]
        if native > self._mpp * _MAX_NATIVE_RATIO:
            raise InvalidSlideError(
                f"The slide is scanned at {native:.2f} um/px; this model needs {self._mpp:.2f} or finer."
            )
        level0Tile = max(1, int(round(self._tileSize * self._mpp / native)))
        scale = level0Tile / self._cell
        slideWidth, slideHeight = handle.metadata.levelDimensions[0]
        grid = OutputGrid(
            max(self._cell, int(np.ceil(slideWidth / scale))),
            max(self._cell, int(np.ceil(slideHeight / scale))),
            scale, native,
        )
        section, examined = self._tissue(handle, grid)
        stride = max(1, int(round(self._cell * (1.0 - self._settings.overlap))))
        xs = tileOrigins(grid.width, self._cell, stride)
        rows = [
            (y, [x for x in xs if examined[y : y + self._cell, x : x + self._cell].any()])
            for y in tileOrigins(grid.height, self._cell, stride)
        ]
        bits = np.zeros((grid.height, grid.width), dtype=np.uint16)
        entropy = np.zeros((grid.height, grid.width), dtype=np.uint8)
        maps = (
            np.zeros((TARGET_COUNT, grid.height, grid.width), dtype=np.uint8)
            if self._settings.writeProbabilities
            else None
        )
        # Only as many rows as a tile is tall are on the GPU at once.
        canvas = torch.zeros((TARGET_COUNT, self._cell, grid.width), device=self._device)
        weight = torch.zeros((self._cell, grid.width), device=self._device)
        top = 0
        count = 0
        thresholds = self.calibratedThresholds()[0]

        def emit(rowCount: int) -> None:
            """Turn the finished rows at the top of the canvas into output."""
            nonlocal canvas, weight, top
            rowCount = min(rowCount, self._cell)
            seen = weight[:rowCount] > 0
            values = canvas[:, :rowCount] / weight[:rowCount].clamp_min(1e-6)
            packed = ((values >= thresholds) * self._bits).sum(0) * seen
            p = values[:VOID_CHANNEL].clamp(1e-6, 1 - 1e-6)
            uncertain = -(p * p.log2() + (1 - p) * (1 - p).log2()).amax(0) * seen
            end = min(top + rowCount, grid.height)
            keep = end - top
            bits[top:end] = packed[:keep].cpu().numpy().astype(np.uint16)
            entropy[top:end] = (uncertain[:keep] * 255).byte().cpu().numpy()
            if maps is not None:
                maps[:, top:end] = (values[:, :keep] * seen[:keep] * 255).byte().cpu().numpy()
            canvas = torch.cat([canvas[:, rowCount:], torch.zeros_like(canvas[:, :rowCount])], 1)
            weight = torch.cat([weight[rowCount:], torch.zeros_like(weight[:rowCount])], 0)
            top += rowCount

        for y, x, images in self._read(handle, grid, rows, level0Tile):
            while y > top:
                emit(y - top)
            values = functional.avg_pool2d(self.probabilities(images), self._factor) * self._window
            for item, left in enumerate(x):
                canvas[:, :, left : left + self._cell] += values[item]
                weight[:, left : left + self._cell] += self._window
            count += len(x)
        while top < grid.height:
            emit(min(self._cell, grid.height - top))

        bits[~section] &= ~np.uint16(SECTION_ONLY)
        bits[~examined] = 0
        entropy[~examined] = 0
        cleaned = removeSmallRegions(bits, self._settings.minRegionMicrons2 / grid.mpp**2)
        return SlideMaps(grid, cleaned, entropy, examined, section, count, time.time() - started, maps)

    def _tissue(self, handle: SlideHandle, grid: OutputGrid) -> tuple[np.ndarray, np.ndarray]:
        """Return the section and the wider area to examine, on the output grid.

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
        # Sampled at output pixel centres, so the overview's own rounding of the
        # slide size cannot shift the mask.
        columns = np.clip(((np.arange(grid.width) + 0.5) * grid.scale / step).astype(int), 0, section.shape[1] - 1)
        lines = np.clip(((np.arange(grid.height) + 0.5) * grid.scale / step).astype(int), 0, section.shape[0] - 1)
        index = np.ix_(lines, columns)
        return section[index].astype(bool), wide[index].astype(bool)

    def _read(
        self, handle: SlideHandle, grid: OutputGrid, rows: list[tuple[int, list[int]]], level0Tile: int
    ) -> Iterator[tuple[int, list[int], torch.Tensor]]:
        """Yield batches of tiles from one row at a time, reading ahead in threads."""
        size = self._settings.batchSizeInference
        batches = [
            (y, row[start : start + size]) for y, row in rows for start in range(0, len(row), size)
        ]

        def readTile(x: int, y: int) -> np.ndarray:
            tile = handle.readRegion(grid.toLevel0(x, y), 0, (level0Tile, level0Tile))
            if level0Tile != self._tileSize:
                method = cv2.INTER_AREA if level0Tile > self._tileSize else cv2.INTER_LINEAR
                tile = cv2.resize(tile, (self._tileSize, self._tileSize), interpolation=method)
            return tile

        with ThreadPoolExecutor(self._settings.readWorkers) as pool:
            ahead = 4
            pending = [[pool.submit(readTile, x, y) for x in xs] for y, xs in batches[:ahead]]
            for index, (y, xs) in enumerate(batches):
                images = torch.from_numpy(np.stack([job.result() for job in pending.pop(0)]))
                if index + ahead < len(batches):
                    nextY, nextXs = batches[index + ahead]
                    pending.append([pool.submit(readTile, x, nextY) for x in nextXs])
                yield y, xs, images


def removeSmallRegions(bits: np.ndarray, minPixels: float) -> np.ndarray:
    """Drop connected regions below an area from every artifact class.

    Ice voids are left alone: they are small by definition.
    """
    if minPixels <= 1:
        return bits.copy()

    def smallOnes(channel: int) -> np.ndarray | None:
        mask = (bits & np.uint16(bit(channel))) != 0
        if not mask.any():
            return None
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        small = stats[:, cv2.CC_STAT_AREA] < minPixels
        small[0] = False
        return small[labels] if small.any() else None

    result = bits.copy()
    with ThreadPoolExecutor(CLASS_THREADS) as pool:
        for item, small in zip(CLASSES, pool.map(smallOnes, range(len(CLASSES))), strict=True):
            if small is not None:
                result[small] &= ~np.uint16(bit(item.id))
    return result
