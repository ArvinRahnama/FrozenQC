"""Rules detecting the frozen-section artifacts no published model can name.

Purpose:
    Segment the two classes no published QC model has: ice crystal artifact and
    tears. GrandQC covers the rest, but it was trained on FFPE and has no
    concept of either, so against a frozen section it maps that damage onto
    whichever of its classes looks nearest. There is no annotated
    frozen-section QC dataset to fine-tune on either, so these classes are
    decided from the image directly, by measurement rather than by a fit.

    Both defects are gaps in the section, and they differ in how the gap is
    distributed rather than in kind. Freezing leaves vacuoles scattered
    throughout the tissue, giving a moth-eaten texture whose local tissue
    density is intermediate everywhere. A tear leaves one coherent void. So the
    discriminating measurement is local tissue density inside the section
    footprint, and a void only counts as a tear when it is a large connected
    region rather than dense speckle.

    Enclosed-hole detection was tried first and rejected: on a heavily
    vacuolated section the holes percolate to the section edge, so flood fill
    reaches most of them and they are never counted. Measured on
    TCGA-28-5218-01A-01-BS1, which is visibly moth-eaten throughout, the
    enclosed-hole rule found 12% ice while the density rule finds 58% -- the
    latter matching what the slide actually looks like.

    These are thresholded measurements, not ground truth, and they are honest
    about it: every threshold lives in configuration rather than in this file,
    so a verdict can be re-run, swept and audited against the slides it was
    drawn from.

Responsibilities:
    Pure image analysis producing a class map. No slide access, no model, no
    caching.

Dependencies:
    NumPy, OpenCV, and the artifact/preprocessing layers.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from frozenqc.artifact.constants import (
    CLASS_BACKGROUND,
    CLASS_ICE_CRYSTAL,
    CLASS_PEN,
    CLASS_TEAR,
    CLASS_TISSUE,
)
from frozenqc.preprocessing.marker import detectMarker

_EIGHT_BIT_MAX = 255


@dataclass(frozen=True, slots=True)
class FrozenRuleParameters:
    """Thresholds governing the detection of frozen-section damage.

    Attributes:
        densityWindow: Side length, in detector pixels, of the window local
            tissue density is measured over. At the detectors' 1.5 um/px a
            window of 15 spans 22.5 um, a few cell diameters -- wide enough to
            average over single vacuoles, narrow enough not to blur a tear into
            its surroundings.
        solidDensity: Local density at or above which tissue is intact.
        voidDensity: Local density below which the window is a void rather than
            merely vacuolated.
        sectionClosing: Kernel side used to close the tissue mask into the
            section footprint. Must exceed the largest vacuole so the interior
            fills, while staying below the gap between separate fragments.
        minSectionFraction: Connected components smaller than this fraction of
            the image are not sections and are dropped.
        tearMinArea: Void components at or above this many pixels are tears.
            Below it, a void is severe freezing damage, not a tear.
        markerSaturation: Saturation floor for ink, as in tissue detection.
        markerBlackValue: Value ceiling for an opaque dark flood.
        glassValue: Value ceiling above which a pixel is bare glass.
    """

    densityWindow: int
    solidDensity: float
    voidDensity: float
    sectionClosing: int
    minSectionFraction: float
    tearMinArea: int
    markerSaturation: float
    markerBlackValue: float
    glassValue: float


def labelFrozenArtifacts(rgbImage: np.ndarray, parameters: FrozenRuleParameters) -> np.ndarray:
    """Return a class map covering tissue, ink and frozen-section damage.

    The map carries only the classes these rules can judge: background, tissue,
    pen, iceCrystal and tear. Folds, bubbles and focus are GrandQC's classes and
    are never guessed at here; those pixels stay tissue or background.

    Args:
        rgbImage: An ``(H, W, 3)`` ``uint8`` RGB image of a whole slide.
        parameters: The detection thresholds.

    Returns:
        An ``(H, W)`` ``uint8`` class map.
    """
    marker = detectMarker(
        rgbImage,
        parameters.markerSaturation,
        parameters.markerBlackValue,
        parameters.glassValue,
    )
    tissue = _tissueMask(rgbImage, marker)
    section = _sectionFootprint(tissue, parameters)
    density = cv2.boxFilter(
        tissue.astype(np.float32),
        -1,
        (parameters.densityWindow, parameters.densityWindow),
        normalize=True,
    )
    labels = np.full(tissue.shape, CLASS_BACKGROUND, dtype=np.uint8)
    labels[section & (density >= parameters.solidDensity)] = CLASS_TISSUE
    labels[section & (density < parameters.solidDensity)] = CLASS_ICE_CRYSTAL
    void = section & (density < parameters.voidDensity)
    labels[_largeComponents(void, parameters.tearMinArea)] = CLASS_TEAR
    labels[marker] = CLASS_PEN
    return labels


def _tissueMask(rgbImage: np.ndarray, marker: np.ndarray) -> np.ndarray:
    """Threshold optical density with ink held out, as tissue detection does."""
    grey = cv2.medianBlur(cv2.cvtColor(rgbImage, cv2.COLOR_RGB2GRAY), 5)
    density = (_EIGHT_BIT_MAX - grey).astype(np.uint8)
    values = density[~marker]
    if values.size == 0:
        return np.zeros(density.shape, dtype=bool)
    threshold, _ = cv2.threshold(
        values.reshape(-1, 1), 0, _EIGHT_BIT_MAX, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return (density > threshold) & ~marker


def _sectionFootprint(tissue: np.ndarray, parameters: FrozenRuleParameters) -> np.ndarray:
    """Return the outline of the section, vacuoles filled in.

    Closing bridges the vacuoles so the moth-eaten interior counts as part of
    the section; without it the damage would read as background and never be
    labelled at all.
    """
    side = max(1, parameters.sectionClosing)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))
    closed = cv2.morphologyEx(tissue.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    return _largeComponents(closed > 0, int(parameters.minSectionFraction * tissue.size))


def _largeComponents(mask: np.ndarray, minArea: int) -> np.ndarray:
    """Return only the connected components of ``mask`` of at least ``minArea``."""
    if not mask.any():
        return mask
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    keep = np.zeros(count, dtype=bool)
    areas = stats[:, cv2.CC_STAT_AREA]
    keep[1:] = areas[1:] >= max(1, minArea)
    return keep[labels]
