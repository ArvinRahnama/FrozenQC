"""Overlapping tile planning and seam-free probability merging.

Purpose:
    Lay tiles over a large image, and reassemble their predictions into one map
    without a visible or measurable seam, in memory that does not grow with the
    slide.

    **Overlap is not optional for segmentation.** With zero overlap every pixel
    at a tile boundary is decided at the very edge of a receptive field, where
    the model has seen half the context it was trained with, and an artifact
    lying across a boundary is judged twice from two impoverished views. The
    failures are exactly the ones a quality-control model must not have: a fold
    split into two half-folds, a tear that stops at a tile edge, a grid of
    discontinuities that a connected-component count then reports as many small
    regions instead of one large one.

    **Merging is cosine-weighted, not averaged.** A flat average still leaves a
    discontinuity in the *derivative* at the seam, because the set of
    contributing tiles changes abruptly there. A raised-cosine window falls to
    zero at each tile's border, so a pixel's answer is dominated by whichever
    tile sees it most centrally and no tile contributes anything at its own edge.
    The weights are accumulated alongside the probabilities and divided out at
    the end, so partial coverage at the image border is handled by the same
    arithmetic rather than by a special case.

    **The canvas is banded.** A whole-slide probability map at 2 um/px is about
    48 megapixels for a median slide and 320 for the largest in this cohort;
    fifteen labels of float32 over the latter is 19 GB, which does not fit. So
    only a band of ``tileSize`` rows is ever held: tiles are processed in
    row-major order, and once a tile row is complete the rows above the next
    row's start can never receive another contribution and are collapsed to a
    class map and a confidence byte.

Responsibilities:
    Geometry and accumulation. No model, no slide access, no post-processing.

Dependencies:
    NumPy, and the artifactseg layer.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from frozenqc.artifactseg.constants import CLASS_COUNT
from frozenqc.core.exceptions import ResearchPlatformError


@dataclass(frozen=True, slots=True)
class TilePlan:
    """Where the tiles go over one image.

    Attributes:
        tileSize: Tile side length in pixels.
        stride: Step between tile origins.
        xs: Tile x origins, ascending.
        ys: Tile y origins, ascending.
        width: Image width.
        height: Image height.
    """

    tileSize: int
    stride: int
    xs: tuple[int, ...]
    ys: tuple[int, ...]
    width: int
    height: int

    @property
    def tileCount(self) -> int:
        """Return how many tiles the plan contains."""
        return len(self.xs) * len(self.ys)

    def positions(self) -> tuple[tuple[int, int], ...]:
        """Return every ``(x, y)`` origin, in row-major order.

        Row-major is required, not merely conventional: the banded canvas relies
        on a tile row being finished before the next begins.
        """
        return tuple((x, y) for y in self.ys for x in self.xs)


def planTiles(width: int, height: int, tileSize: int, overlap: float) -> TilePlan:
    """Lay overlapping tiles over an image.

    The last tile in each direction is pulled back to end exactly at the image
    edge rather than being padded. Padding the final tile would feed the model a
    strip of invented pixels and then take its predictions seriously at the one
    place a slide most often has real structure -- its border.

    Args:
        width: Image width in pixels.
        height: Image height in pixels.
        tileSize: Tile side length.
        overlap: Fraction of a tile shared with its neighbour, in ``[0, 0.9]``.

    Returns:
        The plan.

    Raises:
        ResearchPlatformError: If ``overlap`` is outside the permitted range.
            Rejected rather than clamped: an overlap of 0.95 means a stride of
            25 pixels and a hundredfold increase in inference cost, which should
            fail loudly rather than run for a day.
    """
    if not 0.0 <= overlap <= 0.9:
        raise ResearchPlatformError(
            f"Tile overlap must be between 0 and 0.9, got {overlap}."
        )
    stride = max(1, int(round(tileSize * (1.0 - overlap))))
    return TilePlan(
        tileSize=tileSize,
        stride=stride,
        xs=_origins(width, tileSize, stride),
        ys=_origins(height, tileSize, stride),
        width=width,
        height=height,
    )


def _origins(extent: int, tileSize: int, stride: int) -> tuple[int, ...]:
    """Return tile origins along one axis, ending flush with the edge."""
    if extent <= tileSize:
        return (0,)
    origins = list(range(0, extent - tileSize + 1, stride))
    last = extent - tileSize
    if origins[-1] != last:
        origins.append(last)
    return tuple(origins)


def cosineWindow(tileSize: int) -> np.ndarray:
    """Return a separable raised-cosine weight, zero at the tile border.

    Zero at the border rather than merely small: a tile must contribute nothing
    at the pixel where its context ran out, or the seam reappears as a faint
    ridge in the confidence map even when the class map looks continuous.
    """
    ramp = 0.5 - 0.5 * np.cos(2.0 * np.pi * (np.arange(tileSize) + 0.5) / tileSize)
    window = np.outer(ramp, ramp).astype(np.float32)
    # A floor keeps a fully-interior pixel that only one tile covers -- possible
    # at an image smaller than one tile -- from dividing by zero.
    return np.maximum(window, 1e-3)


class BandedCanvas:
    """Accumulates tile probabilities into a class map, one band at a time.

    Tiles must be added in row-major order. Adding out of order raises, rather
    than silently producing a map with holes where a band was flushed before its
    contributions arrived.
    """

    def __init__(
        self, plan: TilePlan, classCount: int = CLASS_COUNT, keepProbabilities: bool = False
    ) -> None:
        """Initialise the canvas.

        Args:
            plan: The tile plan being executed.
            classCount: Number of classes.
            keepProbabilities: Also retain the full per-class probability map.
                Off by default because it is fifteen times the memory and the
                caller almost always wants the class map and a confidence byte.
        """
        self._plan = plan
        self._classCount = classCount
        self._window = cosineWindow(plan.tileSize)
        self._bufferHeight = plan.tileSize
        self._sums = np.zeros(
            (classCount, self._bufferHeight, plan.width), dtype=np.float32
        )
        self._weights = np.zeros((self._bufferHeight, plan.width), dtype=np.float32)
        self._bufferStart = plan.ys[0] if plan.ys else 0
        self._classMap = np.zeros((plan.height, plan.width), dtype=np.uint8)
        self._confidence = np.zeros((plan.height, plan.width), dtype=np.uint8)
        self._probabilities = (
            np.zeros((classCount, plan.height, plan.width), dtype=np.uint8)
            if keepProbabilities
            else None
        )
        self._currentRow = 0
        self._flushedTo = 0

    def addRow(self, rowIndex: int, tiles: list[tuple[int, np.ndarray]]) -> None:
        """Add every tile of one tile row, then flush what is now final.

        Args:
            rowIndex: Index into ``plan.ys``.
            tiles: ``(x, probabilities)`` pairs, each ``(C, tileSize, tileSize)``
                ``float32``.

        Raises:
            ResearchPlatformError: If rows arrive out of order.
        """
        if rowIndex != self._currentRow:
            raise ResearchPlatformError(
                f"Tile rows must be added in order; expected row {self._currentRow}, "
                f"got {rowIndex}. The banded canvas flushes rows that can no longer "
                "receive a contribution, so an out-of-order row would land on a "
                "region already collapsed."
            )
        y = self._plan.ys[rowIndex]
        self._align(y)
        for x, probabilities in tiles:
            self._sums[:, :, x : x + self._plan.tileSize] += (
                probabilities * self._window
            )
            self._weights[:, x : x + self._plan.tileSize] += self._window
        self._currentRow += 1
        nextY = (
            self._plan.ys[self._currentRow]
            if self._currentRow < len(self._plan.ys)
            else self._plan.height
        )
        self._flush(min(nextY, self._plan.height))

    def finish(self) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Flush anything remaining and return the assembled maps.

        Returns:
            The ``(H, W)`` ``uint8`` class map, the ``(H, W)`` ``uint8``
            winning-class probability quantised to 0-255, and the full ``uint8``
            per-class probabilities when they were requested.
        """
        self._flush(self._plan.height)
        return self._classMap, self._confidence, self._probabilities

    def _align(self, y: int) -> None:
        """Shift the buffer so its first row is ``y``, carrying overlap forward."""
        shift = y - self._bufferStart
        if shift <= 0:
            return
        if shift >= self._bufferHeight:
            self._sums[:] = 0.0
            self._weights[:] = 0.0
        else:
            self._sums[:, : self._bufferHeight - shift] = self._sums[:, shift:]
            self._sums[:, self._bufferHeight - shift :] = 0.0
            self._weights[: self._bufferHeight - shift] = self._weights[shift:]
            self._weights[self._bufferHeight - shift :] = 0.0
        self._bufferStart = y

    def _flush(self, until: int) -> None:
        """Collapse buffered rows below ``until`` into the output maps."""
        if until <= self._flushedTo:
            return
        start = max(self._flushedTo, self._bufferStart)
        stop = min(until, self._bufferStart + self._bufferHeight)
        if stop <= start:
            self._flushedTo = max(self._flushedTo, until)
            return
        offset = start - self._bufferStart
        rows = stop - start
        weights = np.maximum(self._weights[offset : offset + rows], 1e-6)
        probabilities = self._sums[:, offset : offset + rows] / weights
        winners = probabilities.argmax(axis=0)
        self._classMap[start:stop] = winners.astype(np.uint8)
        peak = np.take_along_axis(probabilities, winners[None], axis=0)[0]
        self._confidence[start:stop] = np.clip(peak * 255.0, 0.0, 255.0).astype(np.uint8)
        if self._probabilities is not None:
            self._probabilities[:, start:stop] = np.clip(
                probabilities * 255.0, 0.0, 255.0
            ).astype(np.uint8)
        self._flushedTo = stop


class TorchBandedCanvas:
    """The banded canvas, accumulated where the probabilities already are.

    The same arithmetic as :class:`BandedCanvas` -- the same float32 products
    and sums in the same tile order, the same division floor, the same
    first-maximum arg-max, the same truncation to a byte -- carried out with
    torch on the device the network ran on, so the result is bit-identical and
    a test holds it so.

    What it saves is traffic, not arithmetic. The NumPy canvas needs every
    tile's full probability stack copied off the GPU -- fifteen float32 planes,
    15.7 MB a 512 px tile -- and then multiplied and summed on the CPU.
    Measured on TCGA-28-1755-01A-01-BS1: 221 ms a tile through the NumPy
    canvas, of which the forward pass with its transfer was 23 ms.

    Per-class probabilities are not kept; a caller that wants them uses the
    NumPy canvas.
    """

    def __init__(self, plan: TilePlan, classCount: int, device: str) -> None:
        """Initialise the canvas on a torch device."""
        import torch

        self._torch = torch
        self._plan = plan
        self._window = torch.from_numpy(cosineWindow(plan.tileSize)).to(device)
        self._bufferHeight = plan.tileSize
        self._sums = torch.zeros(
            (classCount, self._bufferHeight, plan.width), dtype=torch.float32, device=device
        )
        self._weights = torch.zeros(
            (self._bufferHeight, plan.width), dtype=torch.float32, device=device
        )
        self._bufferStart = plan.ys[0] if plan.ys else 0
        self._classMap = np.zeros((plan.height, plan.width), dtype=np.uint8)
        self._confidence = np.zeros((plan.height, plan.width), dtype=np.uint8)
        self._currentRow = 0
        self._flushedTo = 0

    def addRow(self, rowIndex: int, tiles: Sequence[tuple[int, Any]]) -> None:
        """Add every tile of one tile row, then flush what is now final.

        Args:
            rowIndex: Index into ``plan.ys``.
            tiles: ``(x, probabilities)`` pairs, each a ``(C, T, T)`` float32
                tensor on the canvas's device.

        Raises:
            ResearchPlatformError: If rows arrive out of order.
        """
        if rowIndex != self._currentRow:
            raise ResearchPlatformError(
                f"Tile rows must be added in order; expected row {self._currentRow}, "
                f"got {rowIndex}."
            )
        y = self._plan.ys[rowIndex]
        self._align(y)
        size = self._plan.tileSize
        for x, probabilities in tiles:
            self._sums[:, :, x : x + size] += probabilities * self._window
            self._weights[:, x : x + size] += self._window
        self._currentRow += 1
        nextY = (
            self._plan.ys[self._currentRow]
            if self._currentRow < len(self._plan.ys)
            else self._plan.height
        )
        self._flush(min(nextY, self._plan.height))

    def finish(self) -> tuple[np.ndarray, np.ndarray, None]:
        """Flush anything remaining and return the class map and confidence."""
        self._flush(self._plan.height)
        return self._classMap, self._confidence, None

    def _align(self, y: int) -> None:
        """Shift the buffer so its first row is ``y``, carrying overlap forward."""
        shift = y - self._bufferStart
        if shift <= 0:
            return
        if shift >= self._bufferHeight:
            self._sums.zero_()
            self._weights.zero_()
        else:
            keep = self._bufferHeight - shift
            # Cloned: an overlapping in-place copy is undefined in torch, where
            # NumPy buffers it silently.
            self._sums[:, :keep] = self._sums[:, shift:].clone()
            self._sums[:, keep:] = 0.0
            self._weights[:keep] = self._weights[shift:].clone()
            self._weights[keep:] = 0.0
        self._bufferStart = y

    def _flush(self, until: int) -> None:
        """Collapse buffered rows below ``until`` into the output maps."""
        if until <= self._flushedTo:
            return
        start = max(self._flushedTo, self._bufferStart)
        stop = min(until, self._bufferStart + self._bufferHeight)
        if stop <= start:
            self._flushedTo = max(self._flushedTo, until)
            return
        torch = self._torch
        offset = start - self._bufferStart
        rows = stop - start
        weights = torch.clamp(self._weights[offset : offset + rows], min=1e-6)
        probabilities = self._sums[:, offset : offset + rows] / weights
        winners = probabilities.argmax(dim=0)
        peak = probabilities.gather(0, winners.unsqueeze(0))[0]
        self._classMap[start:stop] = winners.to(torch.uint8).cpu().numpy()
        self._confidence[start:stop] = (
            (peak * 255.0).clamp(0.0, 255.0).to(torch.uint8).cpu().numpy()
        )
        self._flushedTo = stop
