"""Finding real coloured ink by measurement, as training labels.

Purpose:
    Networks trained on drawn ink called real green and blue ink a fold: both are dark
    bands along a section. Nothing stained with haematoxylin and eosin is vividly green
    or blue, so this ink can be told by its colour alone.

    Only clear cases are called ink. Black ink could as well be debris, and the edge of
    a band fades out, so both are marked as doubtful and are taught as neither.

    Like the rule for folds it supplies examples to learn from. A model has to agree with
    it on patients nobody trained on, but that says nothing about ink of other colours.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import cv2
import numpy as np

from frozenqc.artifact.reader import readSlideAtMpp
from frozenqc.preprocessing.marker import detectMarker
from frozenqc.utils.hashing import hashMapping
from frozenqc.wsi.interfaces import SlideHandle

INK, DOUBTFUL = 1, 2
MAP_MPP = 8.0


@dataclass(frozen=True, slots=True)
class InkParameters:
    """What counts as coloured ink on an overview.

    Attributes:
        hueStart: First hue in degrees that no stain has.
        hueEnd: Last one. Haematoxylin begins at about 250.
        saturation: Least colour.
        glassValue: Brightest value; above it is glass with a tinge.
        minWidthMicrons: Narrowest patch. Single nuclei can look blue.
        edgeMicrons: Width of the doubtful rim around ink.
    """

    hueStart: float = 90.0
    hueEnd: float = 236.0
    saturation: float = 0.35
    glassValue: float = 0.92
    minWidthMicrons: float = 40.0
    edgeMicrons: float = 32.0


def measureInk(image: np.ndarray, mpp: float, parameters: InkParameters | None = None) -> np.ndarray:
    """Return a map of one picture: 0 nothing, 1 coloured ink, 2 doubtful.

    The colour is judged at 8 um per pixel whatever the zoom, so that a view and the
    whole slide are judged alike.
    """
    parameters = parameters or InkParameters()
    height, width = image.shape[:2]
    ratio = mpp / MAP_MPP
    small = image
    if ratio < 0.99:
        size = (max(1, round(width * ratio)), max(1, round(height * ratio)))
        small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        mpp = MAP_MPP
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    hue = hsv[..., 0].astype(np.float32) * 2.0
    coloured = (hue >= parameters.hueStart) & (hue < parameters.hueEnd)
    coloured &= (hsv[..., 1] > 255 * parameters.saturation) & (hsv[..., 2] < 255 * parameters.glassValue)
    core = int(max(2, round(parameters.minWidthMicrons / mpp)))
    kernel = np.ones((core, core), np.uint8)
    sure = cv2.morphologyEx(coloured.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    possible = cv2.morphologyEx(detectMarker(small, 0.25, 0.20, 0.95).astype(np.uint8), cv2.MORPH_OPEN, kernel)
    reach = 2 * int(max(1, round(parameters.edgeMicrons / mpp))) + 1
    near = cv2.dilate(sure | possible, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach)))
    result = np.where(sure > 0, INK, np.where(near > 0, DOUBTFUL, 0)).astype(np.uint8)
    if result.shape != (height, width):
        result = cv2.resize(result, (width, height), interpolation=cv2.INTER_NEAREST)
    return result


def inkMapKey(parameters: InkParameters) -> str:
    """Return a digest of everything that decides an ink map."""
    return hashMapping({**dataclasses.asdict(parameters), "mpp": MAP_MPP, "rule": 1})[:12]


def measureSlideInk(handle: SlideHandle, nativeMpp: float, parameters: InkParameters) -> np.ndarray:
    """Return the ink map of a whole slide at :data:`MAP_MPP`."""
    overview, _ = readSlideAtMpp(handle, MAP_MPP, 2)
    width, height = handle.metadata.levelDimensions[0]
    # The pyramid's own rounding is undone, so that a map pixel is exactly 8 um.
    size = tuple(max(1, int(round(edge * nativeMpp / MAP_MPP))) for edge in (width, height))
    if overview.shape[1::-1] != size:
        overview = cv2.resize(overview, size, interpolation=cv2.INTER_LINEAR)
    return measureInk(overview, MAP_MPP, parameters)
