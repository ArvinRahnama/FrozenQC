"""Combining what the network sees at several zooms.

Purpose:
    Each artifact has zooms that show it best: single ice holes close up, a fold as a
    dark strip from afar. For every class a small logistic model weighs the network's
    answers at the available zooms. The weights cannot be negative, and a zoom at which
    a class cannot be recognised has none.

    They are learned on wide canvases: 2 mm of real validation tissue at full
    resolution, with artifacts drawn once and then viewed at every zoom, so all views
    show the same thing. Each patient is scored with weights learned without them.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as functional

from frozenqc.artifactseg.dataset import TileSpec
from frozenqc.multilabel.context import LOGIT_LIMIT, coarsen, contextFor
from frozenqc.multilabel.dataset import LabelSources, dealtClasses
from frozenqc.multilabel.foldmaps import FOLD
from frozenqc.multilabel.metrics import HistogramAccumulator, bestThresholds
from frozenqc.multilabel.targets import MultiLabelCompositor
from frozenqc.multilabel.taxonomy import TARGET_COUNT, bit, hiddenBits
from frozenqc.multilabel.views import ViewReader
from frozenqc.utils.hashing import hashMapping

CANVAS_PX = 4096
CANVAS_MPP = 0.5
SCORE_MPP = 2.0
_SCORE_PX = int(CANVAS_PX * CANVAS_MPP / SCORE_MPP)
_MINED_MICRONS = 256.0
# Logits are kept in one byte. Beyond the limit a probability is 0 or 1 for any purpose here.
_STEP = LOGIT_LIMIT / 127.0
_SAMPLES = 3000


def packLogits(logits: torch.Tensor) -> torch.Tensor:
    """Store logits in one byte each."""
    return (logits.clamp(-LOGIT_LIMIT, LOGIT_LIMIT) / _STEP).round().to(torch.int8)


def unpackLogits(packed: torch.Tensor) -> torch.Tensor:
    """Undo :func:`packLogits`."""
    return packed.float() * _STEP


def zoomKey(zooms: Sequence[float]) -> str:
    """Return the name of a combination of zooms."""
    return ",".join(f"{zoom:g}" for zoom in zooms)


@dataclass(frozen=True, slots=True)
class Fusion:
    """How the answers at some zooms are combined.

    Attributes:
        zooms: The zooms, closest first.
        weights: ``(zooms, 14)`` non-negative weights.
        bias: 14 offsets.
        thresholds: 14 probability thresholds for the combined answer.
    """

    zooms: tuple[float, ...]
    weights: np.ndarray
    bias: np.ndarray
    thresholds: np.ndarray

    def combine(self, logits: Sequence[torch.Tensor]) -> torch.Tensor:
        """Return calibrated probabilities from ``(14, H, W)`` logits, one per zoom."""
        total = torch.as_tensor(self.bias, device=logits[0].device).float().view(-1, 1, 1)
        for row, part in zip(self.weights, logits, strict=True):
            weight = torch.as_tensor(row, device=part.device).float().view(-1, 1, 1)
            total = total + weight * part.clamp(-LOGIT_LIMIT, LOGIT_LIMIT)
        return torch.sigmoid(total)

    def toRecord(self) -> dict[str, Any]:
        """Return a JSON-ready form."""
        return {
            "zooms": list(self.zooms),
            "weights": np.round(self.weights, 5).tolist(),
            "bias": np.round(self.bias, 5).tolist(),
            "thresholds": np.round(self.thresholds, 5).tolist(),
        }

    @classmethod
    def fromRecord(cls, record: dict[str, Any]) -> Fusion:
        """Undo :meth:`toRecord`."""
        return cls(
            tuple(record["zooms"]), np.array(record["weights"]), np.array(record["bias"]),
            np.array(record["thresholds"]),
        )


class WideCanvases:
    """Fixed 2 mm canvases with drawn artifacts, built once and kept on disk.

    Artifacts are dealt out in turn, so that every class is tested on many patients.
    """

    def __init__(
        self,
        specs: tuple[TileSpec, ...],
        reader: ViewReader,
        compositor: MultiLabelCompositor,
        labels: LabelSources,
        cacheDir: Path,
        seed: int,
        settings: dict[str, Any],
        zooms: Sequence[float],
        tile: int,
    ) -> None:
        """Initialise the canvases.

        Args:
            specs: Positions they are centred on.
            reader: Slide access.
            compositor: Draws the artifacts.
            labels: What was measured on the real slides.
            cacheDir: Where canvases are kept.
            seed: Seed of the drawing.
            settings: Whatever else decides how a canvas looks.
            zooms: Zooms the canvases will be viewed at.
            tile: Side of a view. A canvas smaller than this at some zoom is shown in
                its real surroundings, as the network is used to seeing.
        """
        self._labels = labels
        self.specs = specs
        self._wide = [zoom for zoom in zooms if CANVAS_PX * CANVAS_MPP / zoom < tile]
        self._tile = tile
        self._reader = reader
        self._compositor = compositor
        self._seed = seed
        key = hashMapping(
            {"specs": [dataclasses.astuple(s) for s in specs], "seed": seed, "size": CANVAS_PX, **settings}
        )[:12]
        self.directory = cacheDir / "multilabel" / "canvases" / key

    def __len__(self) -> int:
        """Return the number of canvases."""
        return len(self.specs)

    def __getitem__(self, index: int) -> WideCanvas:
        """Return one canvas, building it if it is not on disk."""
        spec = self.specs[index]
        native = self._reader.slides[spec.slideId].nativeMpp
        half = _MINED_MICRONS / 2 / native
        centre = (spec.x + half, spec.y + half)
        names = [self.directory / f"{index:03d}_{part}.png" for part in ("image", "present", "unknown")]
        if not all(name.is_file() for name in names):
            self._build(spec, centre, native, index, names)
        image = cv2.cvtColor(cv2.imread(str(names[0])), cv2.COLOR_BGR2RGB)
        present, unknown = (cv2.imread(str(name), cv2.IMREAD_UNCHANGED) for name in names[1:])
        around = {zoom: self._reader.read(spec.slideId, *centre, self._tile, zoom) for zoom in self._wide}
        reference = self._labels.references.get(spec.slideId)
        return WideCanvas(image, np.stack([present, unknown], axis=-1), around, reference, spec.patientId)

    def _build(
        self, spec: TileSpec, centre: tuple[float, float], native: float, index: int, names: list[Path]
    ) -> None:
        """Draw one canvas and write it."""
        image = self._reader.read(spec.slideId, *centre, CANVAS_PX, CANVAS_MPP)
        left, top = (edge * native - CANVAS_PX * CANVAS_MPP / 2 for edge in centre)
        place = (spec.slideId, left, top, CANVAS_PX, CANVAS_MPP)
        folds = doubt = None
        if self._labels.folds.has(spec.slideId):
            folds = self._labels.folds.share(spec.slideId, FOLD, *place[1:])
        if self._labels.doubts.has(spec.slideId):
            doubt = self._labels.doubts.crop(*place)
        tile = self._compositor.compose(
            image, CANVAS_MPP, np.random.default_rng([self._seed, index]), folds=folds, forEveryZoom=True,
            doubt=doubt, require=dealtClasses(index, 0),
        )
        self.directory.mkdir(parents=True, exist_ok=True)
        parts = (tile.image[..., ::-1], tile.targets[..., 0], tile.targets[..., 1])
        for name, part in zip(names, parts, strict=True):
            partial = name.with_suffix(".partial.png")
            cv2.imwrite(str(partial), np.ascontiguousarray(part), [cv2.IMWRITE_PNG_COMPRESSION, 1])
            partial.replace(name)


@dataclass(frozen=True, slots=True, eq=False)
class WideCanvas:
    """One test canvas: picture, packed labels, surroundings by zoom, shades, patient."""

    image: np.ndarray
    targets: np.ndarray
    around: dict[float, np.ndarray]
    reference: np.ndarray
    patientId: str


# Maps views of one zoom, with their contexts, to logits.
Predictor = Callable[[torch.Tensor, float, "torch.Tensor | None"], torch.Tensor]


def tiledLogits(
    predict: Predictor,
    image: np.ndarray,
    mpp: float,
    tile: int,
    batch: int,
    context: Callable[[int, int, int], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Run a network over a square image in overlapping tiles.

    Args:
        predict: Maps ``uint8`` tiles, a zoom and contexts to logits.
        image: The image, at ``mpp``.
        mpp: Its microns per pixel.
        tile: Largest tile side.
        batch: Tiles per step.
        context: Returns what a wider view said about the tile at ``(y, x)`` of a size.

    Returns:
        ``(14, H, W)`` logits on the network's device.
    """
    side = image.shape[0]
    size = min(tile, side)
    stride = max(1, size * 3 // 4)
    starts = sorted({*range(0, max(side - size, 0) + 1, stride), side - size})
    window = np.hanning(size + 2)[1:-1].astype(np.float32)
    corners = [(y, x) for y in starts for x in starts]
    total = weight = None
    for first in range(0, len(corners), batch):
        part = corners[first : first + batch]
        images = torch.from_numpy(np.stack([image[y : y + size, x : x + size] for y, x in part]))
        wider = torch.stack([context(y, x, size) for y, x in part]) if context else None
        logits = predict(images, mpp, wider).clamp(-LOGIT_LIMIT, LOGIT_LIMIT)
        if total is None:
            total = torch.zeros((logits.shape[1], side, side), device=logits.device)
            weight = torch.zeros((side, side), device=logits.device)
            blend = torch.from_numpy(np.outer(window, window)).to(logits.device) + 1e-4
        for (y, x), item in zip(part, logits, strict=True):
            total[:, y : y + size, x : x + size] += item * blend
            weight[y : y + size, x : x + size] += blend
    return total / weight


@dataclass(frozen=True, slots=True, eq=False)
class Evidence:
    """What was seen on one canvas at every zoom, and what is there.

    Kept small, because a test needs a hundred of them: logits in one byte each and no
    finer than their view, and the truth as bits.
    """

    logits: tuple[torch.Tensor, ...]
    present: torch.Tensor
    unknown: torch.Tensor
    patientId: str

    def answers(self, rows: Sequence[int], device: str, channel: int | None = None) -> list[torch.Tensor]:
        """Return the logits of some zooms at the scoring resolution."""
        chosen = slice(None) if channel is None else slice(channel, channel + 1)
        result = []
        for row in rows:
            part = unpackLogits(self.logits[row][chosen].to(device))
            if part.shape[-1] != self.present.shape[-1]:
                part = functional.interpolate(
                    part[None], size=self.present.shape, mode="bilinear", align_corners=False
                )[0]
            result.append(part)
        return result

    def truth(self, device: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Return boolean ``(14, S, S)`` maps of what is present and what is known."""
        bits = (1 << torch.arange(TARGET_COUNT, device=device, dtype=torch.int32)).view(-1, 1, 1)
        present = (self.present.to(device).int() & 0xFFFF & bits) != 0
        return present, (self.unknown.to(device).int() & 0xFFFF & bits) == 0


@torch.no_grad()
def canvasEvidence(
    predict: Predictor, canvas: WideCanvas, zooms: Sequence[float], tile: int, batch: int, device: str
) -> Evidence:
    """View one canvas at every zoom, each view knowing what the next wider one said."""
    answers: list[torch.Tensor] = []
    wider: tuple[torch.Tensor, float] | None = None
    for zoom in reversed(zooms):
        side = int(round(CANVAS_PX * CANVAS_MPP / zoom))
        view = canvas.image
        if side != CANVAS_PX:
            view = cv2.resize(view, (side, side), interpolation=cv2.INTER_AREA)
        context = None
        if wider is not None:
            said, step = wider

            def context(y: int, x: int, size: int, said=said, step=step, zoom=zoom) -> torch.Tensor:
                scale = zoom / step
                return contextFor(said, y * scale, x * scale, size * scale, size)

        if zoom in canvas.around:
            # The canvas goes into the middle of the real view and only it is scored.
            whole = canvas.around[zoom].copy()
            edge = (whole.shape[0] - side) // 2
            middle = slice(edge, edge + side)
            whole[middle, middle] = view
            logits = tiledLogits(predict, whole, zoom, tile, batch)[:, middle, middle]
        else:
            logits = tiledLogits(predict, view, zoom, tile, batch, context)
        wider = coarsen(logits, zoom)
        if side > _SCORE_PX:
            logits = functional.avg_pool2d(logits[None], side // _SCORE_PX)[0]
        answers.insert(0, packLogits(logits).cpu())
    packed = torch.from_numpy(canvas.targets.astype(np.int32)).to(device)
    factor = CANVAS_PX // _SCORE_PX
    maps = [torch.zeros((_SCORE_PX, _SCORE_PX), dtype=torch.int32, device=device) for _ in range(2)]
    for layer in range(2):
        for channel in range(TARGET_COUNT):
            share = functional.avg_pool2d(((packed[..., layer] & bit(channel)) != 0).float()[None, None], factor)
            maps[layer] |= (share[0, 0] >= 0.5).int() * bit(channel)
    return Evidence(tuple(answers), *(item.to(torch.int16).cpu() for item in maps), canvas.patientId)


def fitFusion(evidence: Sequence[Evidence], zooms: Sequence[float], rows: Sequence[int]) -> Fusion:
    """Learn the weights for one combination of zooms.

    Args:
        evidence: What was seen on each canvas.
        zooms: The zooms to combine.
        rows: Their positions in the logits.
    """
    allowed = np.array([[not hiddenBits(z) & bit(c) for c in range(TARGET_COUNT)] for z in zooms])
    weights = np.zeros((len(zooms), TARGET_COUNT))
    bias = np.full(TARGET_COUNT, -LOGIT_LIMIT)
    generator = torch.Generator().manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for channel in range(TARGET_COUNT):
        if not allowed[:, channel].any():
            continue
        x, y, w = _samples(evidence, channel, rows, generator, device)
        if y.numel() == 0 or not y.any():
            # Never seen: average the zooms and leave the decision to the network.
            weights[:, channel] = allowed[:, channel] / allowed[:, channel].sum()
            bias[channel] = 0.0
            continue
        mask = torch.from_numpy(allowed[:, channel]).float()
        raw = torch.zeros(len(zooms), requires_grad=True)
        offset = torch.zeros(1, requires_grad=True)
        optimizer = torch.optim.LBFGS([raw, offset], max_iter=100, line_search_fn="strong_wolfe")

        def closure(x=x, y=y, w=w, mask=mask, raw=raw, offset=offset, optimizer=optimizer):
            optimizer.zero_grad()
            effective = functional.softplus(raw) * mask
            loss = functional.binary_cross_entropy_with_logits(x @ effective + offset, y, weight=w)
            loss = loss + 1e-4 * (effective**2).sum()
            loss.backward()
            return loss

        optimizer.step(closure)
        weights[:, channel] = (functional.softplus(raw) * mask).detach().numpy()
        bias[channel] = float(offset)
    draft = Fusion(tuple(zooms), weights, bias, np.full(TARGET_COUNT, 0.5))
    counts = scoreFusion(draft, evidence, rows, [""] * TARGET_COUNT).total()
    return dataclasses.replace(draft, thresholds=bestThresholds(counts))


def _samples(
    evidence: Sequence[Evidence], channel: int, rows: Sequence[int], generator: torch.Generator, device: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Draw pixels of one class, weighted back to their true frequency."""
    xs, ys, ws = [], [], []
    for item in evidence:
        present, known = (part[channel] for part in item.truth(device))
        answers = None
        for value in (True, False):
            where = torch.nonzero((known & (present == value)).ravel())[:, 0].cpu()
            if where.numel() == 0:
                continue
            if answers is None:
                answers = torch.stack([part[0].ravel() for part in item.answers(rows, device, channel)]).cpu()
            pick = where[torch.randint(where.numel(), (min(_SAMPLES, where.numel()),), generator=generator)]
            xs.append(answers[:, pick].T)
            ys.append(torch.full((pick.numel(),), float(value)))
            ws.append(torch.full((pick.numel(),), where.numel() / pick.numel()))
    if not xs:
        return torch.zeros(0, len(rows)), torch.zeros(0), torch.zeros(0)
    w = torch.cat(ws)
    return torch.cat(xs), torch.cat(ys), w / w.mean()


@torch.no_grad()
def scoreFusion(
    fusion: Fusion, evidence: Sequence[Evidence], rows: Sequence[int], names: Sequence[str]
) -> HistogramAccumulator:
    """Return the histograms of the combined answers."""
    accumulator = HistogramAccumulator(names)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for item in evidence:
        present, known = item.truth(device)
        accumulator.update(
            fusion.combine(item.answers(rows, device))[None], present[None], known[None], [item.patientId]
        )
    return accumulator


def crossValidate(
    evidence: Sequence[Evidence], zooms: Sequence[float], rows: Sequence[int], names: Sequence[str]
) -> tuple[HistogramAccumulator, np.ndarray]:
    """Score every patient with weights and thresholds learned from the others.

    Returns:
        Pooled histograms, and the mean of the two halves' thresholds.
    """
    patients = sorted({item.patientId for item in evidence})
    halves = (set(patients[::2]), set(patients[1::2]))
    result = HistogramAccumulator(names)
    thresholds = []
    for held in halves:
        fusion = fitFusion([item for item in evidence if item.patientId not in held], zooms, rows)
        thresholds.append(fusion.thresholds)
        result.counts.update(
            scoreFusion(fusion, [item for item in evidence if item.patientId in held], rows, names).counts
        )
    return result, np.mean(thresholds, axis=0)


__all__ = [
    "Evidence", "Fusion", "WideCanvas", "WideCanvases", "canvasEvidence", "crossValidate", "fitFusion", "packLogits",
    "scoreFusion", "tiledLogits", "unpackLogits", "zoomKey",
]
