"""Scoring a trained model on real tissue.

Two references exist and they are not equal:

* human annotations (``expert`` or ``reviewed``), the only basis for an accuracy
  claim -- none have been collected yet;
* the inherited 120 graded tiles, read by automated graders. They detect gross
  failure and nothing finer: visual review found solid tissue graded as 22% ice and
  shredded tissue graded as none.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from frozenqc.artifactseg.benchmark import BenchmarkSet
from frozenqc.artifactseg.constants import CLASS_BACKGROUND, CLASS_TISSUE, TEST_SET_PROVENANCES
from frozenqc.artifactseg.models import AnnotationRegion
from frozenqc.artifactseg.raster import rasteriseRegions
from frozenqc.multilabel.infer import SlideMaps
from frozenqc.multilabel.losses import unpack
from frozenqc.multilabel.metrics import HistogramAccumulator
from frozenqc.multilabel.targets import ALL_BITS, VOID_BIT
from frozenqc.multilabel.taxonomy import BASELINE_OFFSET, CHANNEL_NAMES, VOID_CHANNEL, bit

ARTIFACT_BITS = (1 << VOID_CHANNEL) - 1
PRESENCE = 0.05
DAMAGE = 0.10


def rasteriseMultiLabel(
    regions: Iterable[AnnotationRegion], origin: tuple[int, int], size: tuple[int, int], scale: float
) -> np.ndarray:
    """Turn drawn regions into packed ``(H, W, 2)`` targets.

    A region drawn as an artifact says that class is present and nothing about the
    others, which stay unknown there unless they were drawn too. A region drawn as
    intact tissue or glass says every artifact is absent. Anything not drawn is
    unknown. Overlapping regions keep all their classes.
    """
    width, height = size
    present = np.zeros((height, width), dtype=np.uint16)
    unknown = np.full((height, width), ALL_BITS, dtype=np.uint16)
    regions = tuple(regions)
    for index in sorted({region.classIndex for region in regions}):
        same = tuple(region for region in regions if region.classIndex == index)
        mask = rasteriseRegions(same, origin, size, scale) == index
        if index in (CLASS_BACKGROUND, CLASS_TISSUE):
            unknown[mask] = VOID_BIT
        else:
            own = np.uint16(bit(index - BASELINE_OFFSET))
            present[mask] |= own
    unknown &= ~present
    return np.stack([present, unknown], axis=-1)


def humanOnly(regions: Iterable[AnnotationRegion]) -> tuple[AnnotationRegion, ...]:
    """Keep only regions a person drew or confirmed."""
    return tuple(region for region in regions if region.provenance in TEST_SET_PROVENANCES)


def scoreSlide(
    accumulator: HistogramAccumulator, maps: SlideMaps, regions: tuple[AnnotationRegion, ...], patient: str
) -> None:
    """Add one finished slide, compared with the regions people drew on it.

    What is scored is the delivered probability map, with every zoom combined.
    """
    if maps.probabilities is None:
        raise ValueError("Scoring needs probability maps.")
    scale = maps.grid.scale
    # Drawn regions are few and far apart, so each connected block is scored alone.
    for left, top, right, bottom in _blocks(regions):
        x0, y0 = max(0, int(left / scale)), max(0, int(top / scale))
        x1 = min(maps.grid.width, int(np.ceil(right / scale)) + 1)
        y1 = min(maps.grid.height, int(np.ceil(bottom / scale)) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        origin = (int(round(x0 * scale)), int(round(y0 * scale)))
        targets = rasteriseMultiLabel(regions, origin, (x1 - x0, y1 - y0), scale)
        present, known = unpack(torch.from_numpy(targets.astype(np.int32))[None])
        known = known & torch.from_numpy(maps.examined[y0:y1, x0:x1])[None, None]
        values = torch.from_numpy(maps.probabilities[:, y0:y1, x0:x1].astype(np.float32) / 255.0)
        accumulator.update(values[None], present, known, [patient])


def _blocks(regions: Iterable[AnnotationRegion]) -> list[tuple[int, int, int, int]]:
    """Merge the boxes of touching regions, so that no pixel is scored twice."""
    boxes = [tuple(int(edge) for edge in region.bounds) for region in regions]
    merged = True
    while merged:
        merged = False
        for a in range(len(boxes)):
            for b in range(a + 1, len(boxes)):
                p, q = boxes[a], boxes[b]
                if p[0] <= q[2] and q[0] <= p[2] and p[1] <= q[3] and q[1] <= p[3]:
                    joined = (min(p[0], q[0]), min(p[1], q[1]), max(p[2], q[2]), max(p[3], q[3]))
                    boxes = [box for k, box in enumerate(boxes) if k not in (a, b)] + [joined]
                    merged = True
                    break
            if merged:
                break
    return boxes


@dataclass(frozen=True, slots=True)
class Agreement:
    """Agreement with the graded tiles, over one group of patients."""

    tiles: int
    patients: int
    damageRecall: float
    damagePrecision: float
    damageSpecificity: float
    iceRecall: float
    icePrecision: float
    iceSpecificity: float
    iceExtentError: float
    iceExtentBias: float


def benchmarkExtents(
    benchmark: BenchmarkSet, segment: Callable[[np.ndarray], np.ndarray]
) -> dict[str, dict[str, float]]:
    """Return per-tile class extents from a function giving packed masks.

    ``damaged`` is the union of the classes, so overlapping artifacts are not
    counted twice.
    """
    extents: dict[str, dict[str, float]] = {}
    for tile, path in zip(benchmark.tiles, benchmark.tilePaths, strict=True):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(path)
        bits = segment(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        row = {
            name: float(((bits & bit(channel)) != 0).mean())
            for channel, name in enumerate(CHANNEL_NAMES)
        }
        row["damaged"] = float(((bits & ARTIFACT_BITS) != 0).mean())
        extents[tile.tileId] = row
    return extents


def agreement(
    benchmark: BenchmarkSet, extents: dict[str, dict[str, float]], patients: frozenset[str] | None = None
) -> Agreement:
    """Compare extents with the grading, optionally for some patients only."""
    tiles = [t for t in benchmark.tiles if patients is None or t.patientId in patients]
    judgedIce = np.array([t.extentOf("iceCrystal") for t in tiles])
    judgedDamage = np.array([t.damagedFraction for t in tiles])
    ice = np.array([extents[t.tileId].get("iceCrystal", 0.0) for t in tiles])
    damage = np.array([extents[t.tileId]["damaged"] for t in tiles])

    def rates(truth: np.ndarray, found: np.ndarray) -> tuple[float, float, float]:
        both = float((truth & found).sum())
        return (
            both / truth.sum() if truth.any() else float("nan"),
            both / found.sum() if found.any() else float("nan"),
            float((~truth & ~found).sum()) / (~truth).sum() if (~truth).any() else float("nan"),
        )

    return Agreement(
        len(tiles),
        len({t.patientId for t in tiles}),
        *rates(judgedDamage > DAMAGE, damage > DAMAGE),
        *rates(judgedIce > PRESENCE, ice > PRESENCE),
        float(np.abs(ice - judgedIce).mean()),
        float((ice - judgedIce).mean()),
    )


__all__ = [
    "Agreement", "agreement", "benchmarkExtents", "humanOnly", "rasteriseMultiLabel", "scoreSlide",
]
