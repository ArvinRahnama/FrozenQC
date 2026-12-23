"""Measuring ice-crystal damage as discrete voids rather than as low density.

Purpose:
    A growing ice crystal pushes tissue aside and leaves a clear space with a sharp
    rim. Pale, hypocellular or oedematous tissue is also "low density", but it has
    no such spaces. The density rule inherited from the prior work cannot tell the
    two apart, and a network trained on its labels learned to flag both.

    This module therefore measures the voids themselves: near-glass pixels, wide
    enough to hold a crystal, no wider than one, and separated from the tissue
    around them by a clear step in optical density. The *field* a reader would
    outline is where such voids are locally frequent.

    It is still a rule. It proposes training labels and serves as a baseline; it is
    not evidence of what a pathologist would mark.

Responsibilities:
    Image measurement only. No model, no slide access.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from frozenqc.multilabel.morphology import closeDisc, openDisc

_BACKGROUND_INTENSITY = 255.0
# Optical density above which a pixel is stained tissue; the value the prior
# project's tissue mask uses, kept so both rules start from the same mask.
_TISSUE_OD = 0.15


@dataclass(frozen=True, slots=True)
class VoidParameters:
    """What counts as an ice-crystal void.

    Attributes:
        clearOd: Optical density below which a pixel is clear.
        minMicrons: Narrowest width of a void. Thinner clear gaps are ordinary
            intercellular space.
        maxMicrons: Largest equivalent diameter. Wider spaces are tears, lumens
            or glass.
        rimContrast: Smallest step in mean optical density between a void and the
            ring of tissue around it.
        windowMicrons: Window the local void frequency is measured over.
        fieldDensity: Share of that window voids must fill to call it a field.
        footprintMicrons: Closing radius that turns the tissue mask into the
            section footprint.
    """

    clearOd: float = 0.10
    minMicrons: float = 5.0
    maxMicrons: float = 70.0
    rimContrast: float = 0.10
    windowMicrons: float = 60.0
    fieldDensity: float = 0.10
    footprintMicrons: float = 30.0


@dataclass(frozen=True, slots=True, eq=False)
class VoidMasks:
    """Result of one measurement; every mask is boolean and image-shaped.

    Attributes:
        voids: Individual crystal spaces.
        field: The affected territory.
        gaps: Clear areas too wide to be a crystal: tears, lumens or bare glass.
        footprint: The section, closed across its own gaps.
    """

    voids: np.ndarray
    field: np.ndarray
    gaps: np.ndarray
    footprint: np.ndarray


def opticalDensity(rgb: np.ndarray) -> np.ndarray:
    """Return the grey-level optical density of an RGB tile."""
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return -np.log((grey + 1.0) / _BACKGROUND_INTENSITY)


def _side(microns: float, mpp: float) -> int:
    """Return a physical diameter as an odd number of pixels."""
    return int(max(3, round(microns / mpp))) | 1


def _disc(microns: float, mpp: float) -> np.ndarray:
    """Return an elliptical kernel of a physical diameter."""
    side = _side(microns, mpp)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))


def measureVoids(
    rgb: np.ndarray,
    mpp: float,
    parameters: VoidParameters,
    exclude: np.ndarray | None = None,
) -> VoidMasks:
    """Measure ice-crystal voids and the field they form.

    Args:
        rgb: An ``(H, W, 3)`` ``uint8`` tile.
        mpp: Microns per pixel.
        parameters: The void definition.
        exclude: Optional mask of pixels, such as ink, that are neither tissue
            nor void.

    Returns:
        The voids, the field and the section footprint.
    """
    density = opticalDensity(rgb)
    tissue = density > _TISSUE_OD
    if exclude is not None:
        tissue &= ~exclude
    footprint = closeDisc(tissue, _side(parameters.footprintMicrons, mpp))
    clear = density < parameters.clearOd
    if exclude is not None:
        clear &= ~exclude
    # Opening by a disc keeps exactly the clear regions a crystal of that width
    # fits into, and drops the thin lace of normal intercellular space.
    wide = openDisc(clear, _side(parameters.minMicrons, mpp)).astype(np.uint8)
    voids, gaps = _selectComponents(wide, density, mpp, parameters)
    window = int(max(3, round(parameters.windowMicrons / mpp))) | 1
    # Normalised by the footprint, so damage at a section edge is not diluted by
    # the glass beside it.
    section = footprint | voids
    filled = cv2.boxFilter(voids.astype(np.float32), -1, (window, window), normalize=True)
    present = cv2.boxFilter(section.astype(np.float32), -1, (window, window), normalize=True)
    field = section & (filled >= parameters.fieldDensity * np.maximum(present, 1e-3)) & (filled > 0)
    return VoidMasks(voids=voids, field=field, gaps=gaps, footprint=section)


def _selectComponents(
    wide: np.ndarray, density: np.ndarray, mpp: float, parameters: VoidParameters
) -> tuple[np.ndarray, np.ndarray]:
    """Split clear components into crystal-sized, sharply rimmed voids and wide gaps."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(wide, connectivity=4)
    if count <= 1:
        empty = np.zeros(wide.shape, dtype=bool)
        return empty, empty.copy()
    # The rim is assigned to its component by dilating the label image, so one
    # pass over the tile replaces a crop per component.
    grown = cv2.dilate(labels.astype(np.float32), _disc(4.0, mpp)).astype(np.int32)
    rim = (grown > 0) & (labels == 0)
    area = stats[:, cv2.CC_STAT_AREA].astype(np.float64)
    inside = np.bincount(labels.ravel(), weights=density.ravel(), minlength=count)
    inside /= np.maximum(area, 1.0)
    rimLabels = grown[rim]
    rimArea = np.bincount(rimLabels, minlength=count)
    rimMean = np.bincount(rimLabels, weights=density[rim], minlength=count) / np.maximum(rimArea, 1)
    large = area > np.pi * (parameters.maxMicrons / mpp / 2.0) ** 2
    large[0] = False
    keep = ~large & (rimArea > 0) & (rimMean - inside >= parameters.rimContrast)
    keep[0] = False
    return keep[labels], large[labels]
