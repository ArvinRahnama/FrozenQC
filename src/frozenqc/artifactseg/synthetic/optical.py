"""Synthetic generators for defects in the light path rather than the tissue.

Purpose:
    Draw out-of-focus regions and air bubbles / slide edges. Neither is a
    property of the section: the tissue is intact and correctly stained, and the
    image is wrong anyway.

    **Defocus is a disc, not a Gaussian.** An out-of-focus point spreads into the
    lens's circle of confusion, which has a hard rim and a flat interior. Blurring
    with a Gaussian instead produces a soft falloff that no optical system makes,
    and the difference is exactly the high-frequency content a focus-sensitive
    model keys on -- which is why substituting one for the other quietly changes
    what the class means. The blur here is a normalised disc, and its radius
    varies smoothly across the field, because a section goes out of focus by
    being tilted or unevenly mounted rather than by being uniformly wrong.

    **A bubble is refraction, not stain.** Its rim is dark because light is bent
    away from the objective at the air-mountant boundary, so the rim absorbs
    neutrally -- it darkens without taking a stain colour. Adding it as
    haematoxylin, which is the obvious shortcut, produces a blue ring that looks
    like nothing on a real slide. The interior is brighter than the surrounding
    mountant and slightly defocused, because the air gap shifts the focal plane.

Responsibilities:
    Image maths for two generators. No selection policy and no I/O.

Dependencies:
    NumPy, OpenCV, and the artifactseg layer.
"""

from __future__ import annotations

import cv2
import numpy as np

from frozenqc.artifactseg.constants import CLASS_BUBBLE_EDGE, CLASS_OUT_OF_FOCUS
from frozenqc.artifactseg.synthetic.base import (
    coherentNoise,
    compositeDensity,
    feather,
    irregularBlob,
)

# Circle-of-confusion radii, in microns. 1 um is barely perceptible at 0.5 um/px
# and is the point at which a human would start to call a field soft; beyond
# about 12 um the field carries no recoverable structure at all.
_DEFOCUS_MIN_MICRONS = 2.2
_DEFOCUS_MAX_MICRONS = 12.0

# Blur radius, in microns, above which a pixel counts as out of focus for
# labelling. Below this the field is soft rather than out of focus, and calling
# it an artifact would condemn a large share of every frozen section.
_DEFOCUS_LABEL_THRESHOLD_MICRONS = 1.2

# Number of discrete blur levels interpolated between. Three is enough for a
# visually continuous gradient and costs three filter passes instead of one per
# distinct radius.
_BLUR_LEVELS = 3


def _discKernel(radius: float) -> np.ndarray:
    """Return a normalised disc convolution kernel of the given pixel radius."""
    size = int(max(3, round(radius) * 2 + 1))
    centre = size // 2
    ys, xs = np.mgrid[:size, :size]
    disc = ((xs - centre) ** 2 + (ys - centre) ** 2) <= radius**2
    kernel = disc.astype(np.float32)
    total = float(kernel.sum())
    return kernel / total if total > 0 else np.ones((1, 1), dtype=np.float32)


class OutOfFocusGenerator:
    """Draws a smoothly varying out-of-focus region."""

    def __init__(self, mpp: float) -> None:
        """Initialise the generator.

        Args:
            mpp: Microns per pixel of the tiles it will be given.
        """
        self._mpp = max(1e-3, mpp)

    @property
    def name(self) -> str:
        """Return the canonical generator name."""
        return "outOfFocus.discBlurField"

    @property
    def classIndex(self) -> int:
        """Return the class this generator produces."""
        return CLASS_OUT_OF_FOCUS

    def draw(
        self, image: np.ndarray, tissue: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Composite an out-of-focus region into ``image``."""
        height, width = image.shape[:2]
        peakMicrons = float(rng.uniform(_DEFOCUS_MIN_MICRONS, _DEFOCUS_MAX_MICRONS))
        peakRadius = max(1.0, peakMicrons / self._mpp)

        # The defocus field: a smooth ramp plus a smooth blob, so a tile can be
        # wrong across a gradient (a tilted section) or in a patch (a lifted
        # corner) rather than always the same way.
        gridX, gridY = np.meshgrid(
            np.linspace(0.0, 1.0, width, dtype=np.float32),
            np.linspace(0.0, 1.0, height, dtype=np.float32),
        )
        rampAngle = float(rng.uniform(0.0, 2.0 * np.pi))
        ramp = gridX * np.cos(rampAngle) + gridY * np.sin(rampAngle)
        ramp = (ramp - ramp.min()) / max(float(ramp.max() - ramp.min()), 1e-6)
        blob = coherentNoise((height, width), scale=max(height, width) / 1.8, rng=rng)
        mix = float(rng.uniform(0.0, 1.0))
        field = np.clip(mix * ramp + (1.0 - mix) * blob, 0.0, 1.0)
        field = field ** float(rng.uniform(0.7, 2.5))

        # Blend between a small stack of disc blurs rather than filtering per
        # pixel radius, which would be hundreds of convolutions per tile.
        levels = [image.astype(np.float32)]
        radii = [0.0]
        for index in range(1, _BLUR_LEVELS + 1):
            radius = peakRadius * index / _BLUR_LEVELS
            radii.append(radius)
            levels.append(cv2.filter2D(image.astype(np.float32), -1, _discKernel(radius)))
        position = field * _BLUR_LEVELS
        lower = np.clip(np.floor(position).astype(np.int32), 0, _BLUR_LEVELS - 1)
        weight = (position - lower).astype(np.float32)[..., None]
        stack = np.stack(levels, axis=0)
        rows, cols = np.meshgrid(
            np.arange(height), np.arange(width), indexing="ij"
        )
        blended = (
            stack[lower, rows, cols] * (1.0 - weight) + stack[lower + 1, rows, cols] * weight
        )
        result = np.clip(blended, 0.0, 255.0).astype(np.uint8)

        appliedMicrons = field * peakMicrons
        affected = (appliedMicrons >= _DEFOCUS_LABEL_THRESHOLD_MICRONS) & tissue
        parameters = {
            "peakRadiusMicrons": peakMicrons,
            "rampMix": mix,
            "affectedFraction": float(affected.mean()),
        }
        return result, affected, parameters


class BubbleEdgeGenerator:
    """Draws an air bubble under the coverslip, or a coverslip edge."""

    def __init__(self, mpp: float) -> None:
        """Initialise the generator.

        Args:
            mpp: Microns per pixel of the tiles it will be given.
        """
        self._mpp = max(1e-3, mpp)

    @property
    def name(self) -> str:
        """Return the canonical generator name."""
        return "bubbleEdge.refractiveRim"

    @property
    def classIndex(self) -> int:
        """Return the class this generator produces."""
        return CLASS_BUBBLE_EDGE

    def draw(
        self, image: np.ndarray, tissue: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Composite a bubble or a coverslip edge into ``image``."""
        height, width = image.shape[:2]
        isEdge = bool(rng.random() < 0.35)
        if isEdge:
            interior, rim = self._edgeMasks((height, width), rng)
        else:
            interior, rim = self._bubbleMasks((height, width), rng)
        if not interior.any() and not rim.any():
            return image, np.zeros((height, width), dtype=bool), {}

        result = image.astype(np.float32)
        # Interior: brighter, because the air gap scatters less than mountant,
        # and softly defocused because the focal plane has shifted.
        lift = float(rng.uniform(8.0, 40.0))
        interiorAlpha = feather(interior, 3.0)
        result = result + (lift * interiorAlpha)[..., None]
        blurred = cv2.GaussianBlur(result, (0, 0), max(0.8, 2.0 / self._mpp))
        result = result * (1.0 - interiorAlpha[..., None]) + blurred * interiorAlpha[..., None]

        # Rim: neutral absorption, not stain. A bubble rim is dark because light
        # is refracted out of the objective, so it darkens all three channels
        # equally and takes no colour.
        rimDensity = float(rng.uniform(0.4, 1.4))
        neutral = np.full((height, width, 3), rimDensity, dtype=np.float32)
        result = compositeDensity(
            np.clip(result, 0.0, 255.0).astype(np.uint8), neutral, feather(rim, 2.0)
        )

        affected = interior | rim
        parameters = {
            "shape": 1.0 if isEdge else 0.0,
            "rimDensity": rimDensity,
            "interiorLift": lift,
            "affectedFraction": float(affected.mean()),
        }
        return result, affected, parameters

    @staticmethod
    def _bubbleMasks(
        shape: tuple[int, int], rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the interior and rim masks of a rounded bubble."""
        height, width = shape
        radius = float(rng.uniform(0.15, 0.9)) * float(min(height, width))
        centre = (
            int(rng.uniform(0.05, 0.95) * width),
            int(rng.uniform(0.05, 0.95) * height),
        )
        blob = irregularBlob(
            shape, centre, radius, rng, roughness=0.12, vertices=40
        )
        thickness = int(max(1, round(radius * float(rng.uniform(0.02, 0.07)))))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thickness * 2 + 1,) * 2)
        outer = cv2.dilate(blob.astype(np.uint8), kernel).astype(bool)
        inner = cv2.erode(blob.astype(np.uint8), kernel).astype(bool)
        return inner, outer & ~inner

    @staticmethod
    def _edgeMasks(
        shape: tuple[int, int], rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the interior and rim masks of a straight coverslip edge."""
        height, width = shape
        angle = float(rng.uniform(0.0, np.pi))
        offset = float(rng.uniform(-0.4, 0.4)) * float(max(height, width))
        gridX, gridY = np.meshgrid(
            np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
        )
        signed = (
            (gridX - width / 2.0) * np.cos(angle)
            + (gridY - height / 2.0) * np.sin(angle)
            - offset
        )
        thickness = float(rng.uniform(2.0, 14.0))
        return signed > thickness, np.abs(signed) <= thickness
