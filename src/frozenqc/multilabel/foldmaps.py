"""Finding real folds by measurement, as training labels.

Purpose:
    Networks trained on drawn folds missed real ones. A fold is stacked tissue, so on
    a whole section it shows as a long, narrow strip about twice as dense as the
    tissue on both sides. That can be measured from a low-resolution overview.

    Only clear cases are called folds. Other dark areas -- compact, ragged or
    ink-coloured -- are marked as doubtful and are taught as neither. Vessels full of
    blood are dark as well, but much redder than the tissue around them: they are no fold.

    It is a rule. It finds straight, isolated folds and says nothing about the rest,
    so it supplies examples to learn from and never a reference to test against.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import cv2
import numpy as np

from frozenqc.artifact.reader import readSlideAtMpp
from frozenqc.multilabel.voids import opticalDensity
from frozenqc.preprocessing.marker import detectMarker
from frozenqc.utils.hashing import hashMapping
from frozenqc.wsi.interfaces import SlideHandle

FOLD, DOUBTFUL = 1, 2
MAP_MPP = 8.0


@dataclass(frozen=True, slots=True)
class FoldParameters:
    """What counts as a fold on an overview.

    Attributes:
        ratio: Density of the strip relative to the tissue around it.
        surroundMicrons: Size of the neighbourhood it is compared with.
        smoothMicrons: Smoothing that evens out single cells.
        minLengthMicrons: Shortest strip.
        maxWidthMicrons: Widest strip.
        minAspect: Smallest length for one unit of width.
        minFill: Share of its own length and width a strip has to fill; ragged
            shapes fall below it.
        minFlank: Share of its surroundings that has to be tissue. The rim of a
            section is often dark without being folded.
        minSaturation: Least colour. Coverslip edges and dirt are grey.
        bloodTint: Blood absorbs hardly any red light. Below this ratio of red to green
            absorption a dark area may be blood,
        bloodContrast: and it is taken for blood if the ratio is also below this share of
            that of the tissue around it. A fold is that same tissue twice.
    """

    ratio: float = 1.6
    surroundMicrons: float = 900.0
    smoothMicrons: float = 16.0
    minLengthMicrons: float = 600.0
    maxWidthMicrons: float = 450.0
    minAspect: float = 5.0
    minFill: float = 0.65
    minFlank: float = 0.8
    minSaturation: float = 0.18
    bloodTint: float = 0.35
    bloodContrast: float = 0.66


def measureFolds(overview: np.ndarray, mpp: float, parameters: FoldParameters) -> np.ndarray:
    """Return a map of one overview: 0 nothing, 1 fold, 2 doubtful.

    Args:
        overview: The section at about 8 um per pixel, RGB.
        mpp: Its microns per pixel.
        parameters: The definition.
    """
    density = opticalDensity(overview)
    tissue = density > 0.12
    ink = detectMarker(overview, 0.30, 0.20, 0.90)
    usable = (tissue & ~ink).astype(np.float32)
    smooth = cv2.GaussianBlur(density, (0, 0), max(0.6, parameters.smoothMicrons / mpp / 2))
    side = int(round(parameters.surroundMicrons / mpp)) | 1
    # Mean of the tissue around, computed twice so the strip itself counts little.
    capped = density
    for _ in range(2):
        total = cv2.boxFilter(capped * usable, -1, (side, side), normalize=False)
        count = cv2.boxFilter(usable, -1, (side, side), normalize=False)
        usual = total / np.maximum(count, 1.0)
        capped = np.minimum(density, usual * 1.2)
    enough = count > 0.15 * side**2
    dark = ((smooth > parameters.ratio * usual) & enough & tissue).astype(np.uint8)
    # Strips broken by single light cells are joined, and hairlines dropped.
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    saturation = cv2.cvtColor(overview, cv2.COLOR_RGB2HSV)[..., 1] / 255.0
    section = cv2.morphologyEx(tissue.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0
    # Absorption of red and of green light, in the tissue that is neither dark nor inked.
    absorbed = -np.log10(np.clip(overview[..., :2], 1, 245).astype(np.float32) / 245.0)
    plain = tissue & ~ink & (dark == 0)
    result = np.zeros(density.shape, dtype=np.uint8)
    near = cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    count_, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    minimum = parameters.minLengthMicrons / mpp
    for index in range(1, count_):
        x, y, w, h, area = stats[index]
        if area < 6:
            continue
        window = (slice(y, y + h), slice(x, x + w))
        part = labels[window] == index
        if _isBlood(labels, index, stats[index], absorbed, plain, mpp, parameters):
            continue
        verdict = DOUBTFUL
        if (
            max(w, h) * 1.42 >= minimum
            and not near[window][part].any()
            and float(saturation[window][part].mean()) >= parameters.minSaturation
            and _isStrip(part, mpp, parameters)
            and _flank(labels, index, stats[index], section, mpp) >= parameters.minFlank
        ):
            verdict = FOLD
        result[window][part] = verdict
    return result


def foldMapKey(parameters: FoldParameters) -> str:
    """Return a digest of everything that decides a fold map."""
    return hashMapping({**dataclasses.asdict(parameters), "mpp": MAP_MPP, "rule": 3})[:12]


def measureSlideFolds(handle: SlideHandle, nativeMpp: float, parameters: FoldParameters) -> np.ndarray:
    """Return the fold map of a whole slide at :data:`MAP_MPP`."""
    overview, _ = readSlideAtMpp(handle, MAP_MPP, 2)
    width, height = handle.metadata.levelDimensions[0]
    # The pyramid's own rounding is undone, so that a map pixel is exactly 8 um.
    size = tuple(max(1, int(round(edge * nativeMpp / MAP_MPP))) for edge in (width, height))
    if overview.shape[1::-1] != size:
        overview = cv2.resize(overview, size, interpolation=cv2.INTER_LINEAR)
    return measureFolds(overview, MAP_MPP, parameters)


def _surroundings(
    labels: np.ndarray, index: int, box: np.ndarray, reach: int
) -> tuple[tuple[slice, slice], np.ndarray, np.ndarray]:
    """Return a window around a dark area, the area in it, and the ring just outside."""
    x, y, w, h = box[:4]
    window = (
        slice(max(0, y - reach), y + h + reach),
        slice(max(0, x - reach), x + w + reach),
    )
    part = (labels[window] == index).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
    return window, part > 0, (cv2.dilate(part, kernel) > 0) & (part == 0)


def _flank(labels: np.ndarray, index: int, box: np.ndarray, section: np.ndarray, mpp: float) -> float:
    """Return how much of the area just outside a strip is tissue."""
    window, _, ring = _surroundings(labels, index, box, int(round(80.0 / mpp)))
    return float(section[window][ring].mean()) if ring.any() else 0.0


def _isBlood(
    labels: np.ndarray, index: int, box: np.ndarray, absorbed: np.ndarray, plain: np.ndarray, mpp: float,
    parameters: FoldParameters,
) -> bool:
    """Return whether a dark area is much redder than the tissue around it."""
    x, y, w, h = box[:4]
    red, green = absorbed[y : y + h, x : x + w][labels[y : y + h, x : x + w] == index].mean(axis=0)
    tint = red / max(green, 1e-6)
    if tint >= parameters.bloodTint:
        return False
    window, _, ring = _surroundings(labels, index, box, int(round(200.0 / mpp)))
    around = ring & plain[window]
    if not around.any():
        return False
    red, green = absorbed[window][around].mean(axis=0)
    return bool(tint < parameters.bloodContrast * red / max(green, 1e-6))


def _isStrip(part: np.ndarray, mpp: float, parameters: FoldParameters) -> bool:
    """Return whether a dark area is long, narrow and even in width."""
    area = float(part.sum())
    padded = np.pad(part.astype(np.uint8), 1)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 3)
    width = 2.0 * float(np.percentile(distance[padded > 0], 90))
    points = np.argwhere(part).astype(np.float32)
    points -= points.mean(axis=0)
    _, _, axes = np.linalg.svd(points[:: max(1, len(points) // 2000)], full_matrices=False)
    along = points @ axes[0]
    length = float(np.ptp(along))
    return (
        length * mpp >= parameters.minLengthMicrons
        and width * mpp <= parameters.maxWidthMicrons
        and length >= parameters.minAspect * width
        and area >= parameters.minFill * length * width
    )
