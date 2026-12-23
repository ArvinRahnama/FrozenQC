"""Synthetic generators for defects the microtome and handling cause.

Purpose:
    Draw folds, compression and chatter -- the three artifacts produced by the
    section being cut and handled rather than by the tissue being frozen.

    **Folds are modelled as folds, not as dark bands.** When a section folds over
    itself the light passes through two thicknesses of tissue, so the correct
    image is the sum of two optical densities, and the second one is a *mirror of
    the tissue next to the crease* -- not a darkening of what was already there.
    That distinction is the whole realism of the class. A darkened band has the
    same texture as its surroundings and a model learns "fold = darker"; a real
    fold shows structure that does not continue from either side, which is what a
    pathologist actually recognises. Reflecting the neighbouring tissue across the
    crease and adding its density reproduces that for free, including the way the
    two textures interfere.

    **Chatter is a thickness modulation, not a brightness one.** The knife
    judders, so the section is alternately thick and thin in bands perpendicular
    to the cutting direction. Thickness scales optical density multiplicatively,
    which keeps stain hue and deepens it, and it comes with a small lateral
    displacement as the block rebounds. Both are modelled; the displacement is
    what stops the result looking like a printed stripe pattern.

Responsibilities:
    Image maths for three generators. No selection policy and no I/O.

Dependencies:
    NumPy, OpenCV, and the artifactseg layer.
"""

from __future__ import annotations

import cv2
import numpy as np

from frozenqc.artifactseg.constants import CLASS_CHATTER, CLASS_COMPRESSION, CLASS_FOLD
from frozenqc.artifactseg.synthetic.base import (
    coherentNoise,
    compositeDensity,
    displace,
    feather,
    fromOpticalDensity,
    stainDensity,
    toOpticalDensity,
)

# Fold widths seen on frozen sections, in microns. A fold narrower than about
# 30 um is a crease rather than a fold and reads as a knife mark instead.
_FOLD_MIN_MICRONS = 30.0
_FOLD_MAX_MICRONS = 900.0

# Extra density right at the crease, where the tissue is not merely doubled but
# crushed into the turn.
_CREASE_HAEMATOXYLIN = 0.5
_CREASE_EOSIN = 0.35

# Chatter band periods, in microns. Below 15 um the banding is finer than the
# structures it modulates and is invisible; above 250 um it reads as uneven
# staining rather than as chatter.
_CHATTER_MIN_PERIOD_MICRONS = 15.0
_CHATTER_MAX_PERIOD_MICRONS = 250.0


class FoldGenerator:
    """Draws a tissue fold by reflecting and stacking the tissue at a crease."""

    def __init__(self, mpp: float) -> None:
        """Initialise the generator.

        Args:
            mpp: Microns per pixel of the tiles it will be given.
        """
        self._mpp = max(1e-3, mpp)

    @property
    def name(self) -> str:
        """Return the canonical generator name."""
        return "fold.mirroredStack"

    @property
    def classIndex(self) -> int:
        """Return the class this generator produces."""
        return CLASS_FOLD

    def draw(
        self, image: np.ndarray, tissue: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Composite one fold into ``image``."""
        height, width = image.shape[:2]
        widthMicrons = float(
            np.exp(rng.uniform(np.log(_FOLD_MIN_MICRONS), np.log(_FOLD_MAX_MICRONS)))
        )
        # Capped against the tile, not only in microns. A 900 um fold is real, but
        # at 0.5 um/px it is 1800 px wide and swallows a 512 px tile whole -- the
        # result is a uniformly doubled tile with no visible crease, which is
        # indistinguishable from over-staining and teaches the model the wrong
        # cue. A fold wider than the tile has to be seen at a coarser ladder
        # level, where it fits.
        bandHalf = min(
            max(1.5, widthMicrons / self._mpp / 2.0), float(min(height, width)) * 0.45
        )
        angle = float(rng.uniform(0.0, np.pi))
        normal = np.asarray([np.cos(angle), np.sin(angle)], dtype=np.float32)
        offset = float(rng.uniform(-0.45, 0.45)) * float(max(height, width))

        gridX, gridY = np.meshgrid(
            np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
        )
        centred = np.stack(
            [gridX - width / 2.0, gridY - height / 2.0], axis=-1
        ).astype(np.float32)
        # A gentle bend along the crease, because a fold in a floated section is
        # never dead straight.
        along = centred[..., 0] * -normal[1] + centred[..., 1] * normal[0]
        bend = float(rng.uniform(-1.0, 1.0)) * (along**2) / float(max(height, width)) * 0.4
        signed = centred[..., 0] * normal[0] + centred[..., 1] * normal[1] - offset - bend

        band = np.abs(signed) <= bandHalf
        if not (band & tissue).any():
            return image, np.zeros((height, width), dtype=bool), {}

        # The folded-over material: the tissue reflected across the crease.
        reflectX = -2.0 * signed * normal[0]
        reflectY = -2.0 * signed * normal[1]
        mirrored = displace(image, reflectX.astype(np.float32), reflectY.astype(np.float32))

        density = toOpticalDensity(image)
        mirroredDensity = toOpticalDensity(mirrored)
        # Coverage falls off towards the band edge: the fold thins where it lies
        # back down, so the doubling is not uniform across the band.
        profile = np.clip(1.0 - (np.abs(signed) / max(bandHalf, 1e-3)) ** 2, 0.0, 1.0)
        alpha = feather(band, min(6.0, bandHalf * 0.25)) * profile
        alpha = (alpha * tissue).astype(np.float32)
        stacked = density + mirroredDensity * alpha[..., None]

        # The crease itself is crushed rather than merely doubled.
        creaseHalf = max(1.0, bandHalf * 0.12)
        crease = np.abs(signed) <= creaseHalf
        creaseAlpha = feather(crease & tissue, min(3.0, creaseHalf)) * float(
            rng.uniform(0.5, 1.0)
        )
        stacked = stacked + stainDensity(_CREASE_HAEMATOXYLIN, _CREASE_EOSIN) * creaseAlpha[
            ..., None
        ]

        result = fromOpticalDensity(stacked)
        parameters = {
            "widthMicrons": widthMicrons,
            "angleRadians": angle,
            "bandFraction": float((band & tissue).mean()),
        }
        return result, band & tissue, parameters


class CompressionGenerator:
    """Draws compression distortion -- tissue squashed along the cutting axis."""

    def __init__(self, mpp: float) -> None:
        """Initialise the generator.

        Args:
            mpp: Microns per pixel of the tiles it will be given.
        """
        self._mpp = max(1e-3, mpp)

    @property
    def name(self) -> str:
        """Return the canonical generator name."""
        return "compression.axialSquash"

    @property
    def classIndex(self) -> int:
        """Return the class this generator produces."""
        return CLASS_COMPRESSION

    def draw(
        self, image: np.ndarray, tissue: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Composite compression distortion into ``image``."""
        height, width = image.shape[:2]
        angle = float(rng.uniform(0.0, np.pi))
        strength = float(rng.uniform(0.25, 0.8))
        scaleMicrons = float(rng.uniform(150.0, 900.0))
        scalePixels = max(8.0, scaleMicrons / self._mpp)

        gridX, gridY = np.meshgrid(
            np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
        )
        axis = (gridX - width / 2.0) * np.cos(angle) + (gridY - height / 2.0) * np.sin(angle)
        # A smooth, spatially varying squash along one axis, strongest in a band
        # rather than uniform -- the block does not compress evenly.
        envelope = coherentNoise((height, width), scale=scalePixels * 2.0, rng=rng)
        # The displacement is capped in absolute pixels. Scaled purely off the
        # spatial period it reached 600 px on a 512 px tile, which smears the
        # tissue into streaks -- a corruption, not a compression. Real compression
        # displaces tissue by a fraction of a structure, so a few tens of microns
        # is the whole plausible range.
        maxDisplacement = min(scalePixels * 0.25, 60.0 / self._mpp)
        amount = (
            strength
            * envelope
            * maxDisplacement
            * np.sin(axis / scalePixels * np.pi)
        )
        flowX = (amount * np.cos(angle)).astype(np.float32)
        flowY = (amount * np.sin(angle)).astype(np.float32)
        warped = displace(image, flowX, flowY)

        # Compressed tissue is denser per unit area, so where the field converges
        # the optical density rises. Divergence of the flow gives that directly.
        divergence = cv2.Sobel(flowX, cv2.CV_32F, 1, 0, ksize=3) + cv2.Sobel(
            flowY, cv2.CV_32F, 0, 1, ksize=3
        )
        densityGain = np.clip(-divergence * 0.5, 0.0, 0.8)
        result = compositeDensity(
            warped,
            np.broadcast_to(stainDensity(0.25, 0.2), (height, width, 3)).copy(),
            (densityGain * tissue).astype(np.float32),
        )

        # Labelled by a physical displacement, not a fraction of whatever the
        # instance happened to draw. A relative threshold made the label depend on
        # the generator's own strength -- a gentle instance displaced tissue by
        # 15 px and labelled none of it, because 15 px was below its own 15%.
        # Three microns is about half a nucleus: below that the distortion is not
        # something a reader could point at.
        minDisplacement = max(1.0, 3.0 / self._mpp)
        affected = (np.abs(amount) > minDisplacement) & tissue
        parameters = {
            "angleRadians": angle,
            "strength": strength,
            "scaleMicrons": scaleMicrons,
        }
        return result, affected, parameters


class ChatterGenerator:
    """Draws chatter -- periodic thickness banding from a juddering knife."""

    def __init__(self, mpp: float) -> None:
        """Initialise the generator.

        Args:
            mpp: Microns per pixel of the tiles it will be given.
        """
        self._mpp = max(1e-3, mpp)

    @property
    def name(self) -> str:
        """Return the canonical generator name."""
        return "chatter.thicknessBands"

    @property
    def classIndex(self) -> int:
        """Return the class this generator produces."""
        return CLASS_CHATTER

    def draw(
        self, image: np.ndarray, tissue: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Composite chatter banding into ``image``."""
        height, width = image.shape[:2]
        periodMicrons = float(
            np.exp(
                rng.uniform(
                    np.log(_CHATTER_MIN_PERIOD_MICRONS), np.log(_CHATTER_MAX_PERIOD_MICRONS)
                )
            )
        )
        period = max(2.0, periodMicrons / self._mpp)
        angle = float(rng.uniform(0.0, np.pi))
        depth = float(rng.uniform(0.25, 0.85))

        gridX, gridY = np.meshgrid(
            np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
        )
        axis = gridX * np.cos(angle) + gridY * np.sin(angle)
        # Real chatter is not a pure tone: the judder wanders in period and
        # amplitude, so the phase is perturbed by coherent noise before the wave
        # is taken. Without this the bands are a printed grating.
        jitter = coherentNoise((height, width), scale=period * 6.0, rng=rng) - 0.5
        phase = axis / period * 2.0 * np.pi + jitter * 4.0
        wave = np.sin(phase).astype(np.float32)

        # Thickness scales optical density multiplicatively.
        density = toOpticalDensity(image)
        thickness = (1.0 + depth * wave)[..., None]
        modulated = density * np.where(tissue[..., None], thickness, 1.0)

        # The block rebounds as it judders, so bands are also displaced slightly
        # along the cutting direction.
        shift = (depth * period * 0.12 * wave).astype(np.float32)
        result = displace(
            fromOpticalDensity(modulated),
            (shift * np.cos(angle)).astype(np.float32),
            (shift * np.sin(angle)).astype(np.float32),
        )

        parameters = {
            "periodMicrons": periodMicrons,
            "angleRadians": angle,
            "depth": depth,
        }
        return result, tissue.copy(), parameters
