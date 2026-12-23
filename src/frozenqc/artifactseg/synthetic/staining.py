"""Synthetic generators for pigments, contaminants and staining failures.

Purpose:
    Draw marking dye, dark spots, foreign objects, pooled blood and staining
    defects.

    **Marking dye is placed where marking dye goes.** The surveyed cohort shows
    it rimming the tissue block and soaking inward from the cut margin -- because
    that is what it is for, a surgeon inking a resection margin so the
    orientation survives sectioning. So the concentration here is a function of
    distance from the tissue boundary, not a blob dropped at random. Placing it
    randomly is the difference between a class the model can localise by context
    and one it can only find by colour, and colour alone is exactly what makes a
    dye detector fail on the next cohort that uses a different dye.

    The palette matters for the same reason. Measured over 815 slides, this
    cohort's dye is overwhelmingly teal-green with a red-magenta minority, and
    the two are almost disjoint by tissue source site -- 48% of TCGA-02 slides
    carry teal, 30% of TCGA-12 carry red. A generator trained only on this
    cohort's two colours would teach the model that dye *is* teal or red, and
    that is a site detector wearing a dye detector's name. The palette therefore
    spans the dyes in ordinary surgical use, most of which this cohort never
    shows, so colour cannot carry the class on its own.

    **Blood is eosinophilic and granular.** Pooled red cells are not a red wash:
    they are densely packed discs, so the texture is granular at cell scale and
    the colour is eosin-dominant with almost no haematoxylin. Both are modelled;
    the granularity is what separates it from a stain flood.

Responsibilities:
    Image maths for five generators. No selection policy and no I/O.

Dependencies:
    NumPy, OpenCV, and the artifactseg layer.
"""

from __future__ import annotations

import cv2
import numpy as np

from frozenqc.artifactseg.constants import (
    CLASS_BLOOD_POOLING,
    CLASS_DARK_SPOT,
    CLASS_FOREIGN_OBJECT,
    CLASS_MARKING_DYE,
    CLASS_STAIN_DEFECT,
)
from frozenqc.artifactseg.synthetic.base import (
    coherentNoise,
    compositeDensity,
    feather,
    fromOpticalDensity,
    fromStainConcentrations,
    irregularBlob,
    stainConcentrations,
    stainDensity,
    toOpticalDensity,
    wanderingPath,
)

# Surgical margin dyes in ordinary use, as RGB at full concentration. The first
# two are the ones this cohort actually shows; the rest are deliberately included
# so the model cannot reduce the class to "is it teal".
_DYE_PALETTE: tuple[tuple[int, int, int], ...] = (
    (0, 128, 128),  # teal -- dominant in this cohort
    (150, 20, 60),  # red-magenta -- the cohort's minority dye
    (20, 40, 160),  # blue
    (25, 90, 40),  # green
    (20, 20, 20),  # black
    (200, 150, 20),  # yellow
    (210, 90, 20),  # orange
)

# How far dye soaks in from the cut margin, in microns.
_DYE_PENETRATION_MIN_MICRONS = 40.0
_DYE_PENETRATION_MAX_MICRONS = 900.0

# Red-cell diameter, in microns, setting the granularity of pooled blood.
_ERYTHROCYTE_MICRONS = 7.5


def _dyeDensity(rgb: tuple[int, int, int]) -> np.ndarray:
    """Return the unit-normalised optical-density vector of a dye.

    Normalised to a maximum component of one, so a concentration means the same
    depth of colour whichever dye it is applied to. Without this the palette is
    not comparable: black ink has an optical density of about 2.5 per unit where
    teal has 0.7, so the same concentration renders teal as a tint and black as
    an opaque flood, and the generator's concentration parameter stops meaning
    anything. Hue is preserved because only the vector's length changes.
    """
    values = np.asarray(rgb, dtype=np.float32)
    density = -np.log(np.clip(values, 1.0, 255.0) / 255.0)
    peak = float(density.max())
    return density / peak if peak > 1e-6 else density


class MarkingDyeGenerator:
    """Draws specimen marking dye soaking in from a cut margin."""

    def __init__(self, mpp: float) -> None:
        """Initialise the generator.

        Args:
            mpp: Microns per pixel of the tiles it will be given.
        """
        self._mpp = max(1e-3, mpp)

    @property
    def name(self) -> str:
        """Return the canonical generator name."""
        return "markingDye.marginDiffusion"

    @property
    def classIndex(self) -> int:
        """Return the class this generator produces."""
        return CLASS_MARKING_DYE

    def draw(
        self, image: np.ndarray, tissue: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Composite marking dye into ``image``."""
        height, width = image.shape[:2]
        if not tissue.any():
            return image, np.zeros((height, width), dtype=bool), {}
        choice = int(rng.integers(0, len(_DYE_PALETTE)))
        density = _dyeDensity(_DYE_PALETTE[choice])
        penetrationMicrons = float(
            np.exp(
                rng.uniform(
                    np.log(_DYE_PENETRATION_MIN_MICRONS),
                    np.log(_DYE_PENETRATION_MAX_MICRONS),
                )
            )
        )
        penetration = max(1.0, penetrationMicrons / self._mpp)

        # Distance inward from the tissue margin. Where a tile is entirely
        # tissue there is no margin in view, so the dye arrives as a smear
        # instead -- which does happen, and keeps the class from being defined
        # solely by the presence of an edge.
        distance = cv2.distanceTransform(tissue.astype(np.uint8), cv2.DIST_L2, 3)
        hasMargin = bool((distance > 0).any() and distance.max() < min(height, width) * 0.8)
        if hasMargin:
            profile = np.exp(-distance / penetration).astype(np.float32)
        else:
            # A smear, not a wash. Thresholded at 0.45 the noise covered most
            # of the tile and every no-margin instance became a full-tile flood,
            # which on an opaque dye renders the tissue invisible -- a slide that
            # would have been rejected before scanning, so not a useful example.
            profile = coherentNoise(
                (height, width), scale=max(height, width) / 3.0, rng=rng
            )
            cutoff = float(np.quantile(profile, float(rng.uniform(0.55, 0.9))))
            profile = np.clip((profile - cutoff) / max(1.0 - cutoff, 1e-3), 0.0, 1.0)

        # Dye does not soak evenly; it follows the tissue's own porosity.
        mottle = coherentNoise((height, width), scale=penetration * 0.6, rng=rng)
        # Concentration, in units of the normalised dye density. Capped at 1.4,
        # which is a deep but still translucent ink; uncapped it reached 1.6 on a
        # black dye and rendered the whole tile opaque, which is a slide that
        # would have been rejected before it was ever scanned.
        strength = float(rng.uniform(0.25, 1.1))
        alpha = np.clip(profile * (0.45 + 0.9 * mottle) * strength, 0.0, 1.4)
        alpha = (alpha * tissue).astype(np.float32)

        added = np.broadcast_to(density, (height, width, 3)) * alpha[..., None]
        result = fromOpticalDensity(toOpticalDensity(image) + added)

        # Labelled where the dye is actually visible, not everywhere it is
        # non-zero: an exponential tail never reaches zero, and labelling its
        # invisible part would train the model to hallucinate dye in clean
        # tissue.
        affected = (alpha >= 0.12) & tissue
        parameters = {
            "dyeIndex": float(choice),
            "penetrationMicrons": penetrationMicrons,
            "strength": strength,
            "fromMargin": 1.0 if hasMargin else 0.0,
        }
        return result, affected, parameters


class DarkSpotGenerator:
    """Draws dense stain precipitate -- small, very dark, irregular deposits."""

    def __init__(self, mpp: float) -> None:
        """Initialise the generator.

        Args:
            mpp: Microns per pixel of the tiles it will be given.
        """
        self._mpp = max(1e-3, mpp)

    @property
    def name(self) -> str:
        """Return the canonical generator name."""
        return "darkSpot.precipitate"

    @property
    def classIndex(self) -> int:
        """Return the class this generator produces."""
        return CLASS_DARK_SPOT

    def draw(
        self, image: np.ndarray, tissue: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Composite stain precipitate into ``image``."""
        height, width = image.shape[:2]
        count = int(rng.integers(1, 40))
        diameterMicrons = float(np.exp(rng.uniform(np.log(4.0), np.log(120.0))))
        radius = max(1.0, diameterMicrons / self._mpp / 2.0)
        spots = np.zeros((height, width), dtype=bool)
        for _ in range(count):
            centre = (int(rng.integers(0, width)), int(rng.integers(0, height)))
            spots |= irregularBlob(
                (height, width),
                centre,
                float(radius * rng.uniform(0.4, 1.8)),
                rng,
                roughness=0.6,
                vertices=int(rng.integers(8, 16)),
            )
        if not spots.any():
            return image, np.zeros((height, width), dtype=bool), {}
        # Precipitate is haematoxylin that fell out of solution: strongly blue-
        # black, and dense enough to be nearly opaque at its centre.
        amount = float(rng.uniform(1.2, 3.0))
        added = np.broadcast_to(
            stainDensity(amount, amount * 0.25), (height, width, 3)
        ).copy()
        result = compositeDensity(image, added, feather(spots, max(0.7, radius * 0.2)))
        parameters = {
            "count": float(count),
            "diameterMicrons": diameterMicrons,
            "density": amount,
        }
        return result, spots, parameters


class ForeignObjectGenerator:
    """Draws hairs, fibres and dust sitting above the section."""

    def __init__(self, mpp: float) -> None:
        """Initialise the generator.

        Args:
            mpp: Microns per pixel of the tiles it will be given.
        """
        self._mpp = max(1e-3, mpp)

    @property
    def name(self) -> str:
        """Return the canonical generator name."""
        return "foreignObject.fibreAndDust"

    @property
    def classIndex(self) -> int:
        """Return the class this generator produces."""
        return CLASS_FOREIGN_OBJECT

    def draw(
        self, image: np.ndarray, tissue: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Composite a foreign object into ``image``."""
        height, width = image.shape[:2]
        isFibre = bool(rng.random() < 0.6)
        mask = np.zeros((height, width), dtype=np.uint8)
        if isFibre:
            thicknessMicrons = float(rng.uniform(4.0, 45.0))
            thickness = int(max(1, round(thicknessMicrons / self._mpp)))
            path = wanderingPath((height, width), rng, steps=int(rng.integers(10, 30)),
                                 curvature=0.22)
            cv2.polylines(mask, [path], False, 1, thickness)
        else:
            thicknessMicrons = float(rng.uniform(6.0, 60.0))
            count = int(rng.integers(2, 25))
            for _ in range(count):
                centre = (int(rng.integers(0, width)), int(rng.integers(0, height)))
                mask |= irregularBlob(
                    (height, width),
                    centre,
                    max(1.0, thicknessMicrons / self._mpp / 2.0 * float(rng.uniform(0.4, 1.6))),
                    rng,
                    roughness=0.7,
                    vertices=10,
                ).astype(np.uint8)
        objects = mask.astype(bool)
        if not objects.any():
            return image, np.zeros((height, width), dtype=bool), {}

        # A contaminant sits above the section, so it is out of the focal plane
        # and its own edges are soft even where it is opaque. Modelled by
        # blurring its alpha rather than the image, which keeps the tissue behind
        # it sharp -- the giveaway that it is not part of the section.
        blurRadius = float(rng.uniform(1.0, 3.5)) / self._mpp
        alpha = feather(objects, max(0.8, blurRadius)) * float(rng.uniform(0.55, 1.0))
        # Contaminants absorb neutrally: a hair is dark, not blue.
        amount = float(rng.uniform(0.8, 2.6))
        neutral = np.full((height, width, 3), amount, dtype=np.float32)
        result = compositeDensity(image, neutral, alpha)
        parameters = {
            "isFibre": 1.0 if isFibre else 0.0,
            "thicknessMicrons": thicknessMicrons,
            "opacity": amount,
        }
        return result, objects, parameters


class BloodPoolingGenerator:
    """Draws pooled erythrocytes -- dense, granular, strongly eosinophilic."""

    def __init__(self, mpp: float) -> None:
        """Initialise the generator.

        Args:
            mpp: Microns per pixel of the tiles it will be given.
        """
        self._mpp = max(1e-3, mpp)

    @property
    def name(self) -> str:
        """Return the canonical generator name."""
        return "bloodPooling.erythrocyteMass"

    @property
    def classIndex(self) -> int:
        """Return the class this generator produces."""
        return CLASS_BLOOD_POOLING

    def draw(
        self, image: np.ndarray, tissue: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Composite a pool of blood into ``image``."""
        height, width = image.shape[:2]
        radius = float(rng.uniform(0.1, 0.7)) * float(min(height, width))
        centre = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        # Constrained to the section: pooled red cells are section content, not a
        # contaminant sitting above it, so a pool extending onto bare glass would
        # be a statement about tissue where there is none.
        pool = (
            irregularBlob((height, width), centre, radius, rng, roughness=0.45, vertices=20)
            & tissue
        )
        if not pool.any():
            return image, np.zeros((height, width), dtype=bool), {}
        # Granularity at red-cell scale. Without it the pool is a flat red wash,
        # which is what a stain flood looks like, not what blood looks like.
        cellScale = max(1.5, _ERYTHROCYTE_MICRONS / self._mpp)
        granularity = coherentNoise((height, width), scale=cellScale, rng=rng, octaves=2)
        amount = float(rng.uniform(0.7, 1.9))
        eosin = amount * (0.55 + 0.9 * granularity)
        added = stainDensity(np.zeros_like(eosin) + amount * 0.08, eosin)
        # Capped: a pool of radius 350 gave a 21-pixel blur, which is a 65x65
        # kernel over the whole tile and the single most expensive line in
        # this generator, for a transition no wider than a few cells.
        result = compositeDensity(
            image, added, feather(pool, min(6.0, max(1.0, radius * 0.06)))
        )
        parameters = {
            "radiusPixels": radius,
            "eosinDensity": amount,
        }
        return result, pool, parameters


class StainDefectGenerator:
    """Draws regional under- or over-staining, or a single-stain failure."""

    def __init__(self, mpp: float) -> None:
        """Initialise the generator.

        Args:
            mpp: Microns per pixel of the tiles it will be given.
        """
        self._mpp = max(1e-3, mpp)

    @property
    def name(self) -> str:
        """Return the canonical generator name."""
        return "stainDefect.regionalImbalance"

    @property
    def classIndex(self) -> int:
        """Return the class this generator produces."""
        return CLASS_STAIN_DEFECT

    def draw(
        self, image: np.ndarray, tissue: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Composite a staining defect into ``image``."""
        height, width = image.shape[:2]
        region = coherentNoise((height, width), scale=max(height, width) / 1.6, rng=rng)
        extent = float(rng.uniform(0.25, 1.0))
        threshold = float(np.quantile(region, 1.0 - extent))
        affected = (region >= threshold) & tissue
        if not affected.any():
            return image, np.zeros((height, width), dtype=bool), {}

        # Scale the two stains independently. Equal scaling is over- or
        # under-staining; unequal scaling is the far commoner failure where one
        # bath is exhausted, and it shifts hue as well as depth.
        haematoxylinGain = float(rng.uniform(0.25, 2.1))
        eosinGain = float(rng.uniform(0.25, 2.1))
        alpha = feather(affected, max(3.0, min(height, width) * 0.02))

        density = toOpticalDensity(image)
        # Project the tile's density onto the two stain vectors, rescale each,
        # and rebuild -- so the change is a change in stain concentration rather
        # than an arbitrary colour shift.
        scaled = stainConcentrations(density) * np.asarray(
            [haematoxylinGain, eosinGain], dtype=np.float32
        )
        rebuilt = fromStainConcentrations(scaled)
        blended = density * (1.0 - alpha[..., None]) + rebuilt * alpha[..., None]
        result = fromOpticalDensity(blended)
        parameters = {
            "haematoxylinGain": haematoxylinGain,
            "eosinGain": eosinGain,
            "extent": extent,
        }
        return result, affected, parameters
