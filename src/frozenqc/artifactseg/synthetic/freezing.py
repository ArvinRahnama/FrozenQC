"""Synthetic generators for the defects freezing itself causes.

Purpose:
    Draw ice-crystal vacuolation, tears and fragmentation into clean tissue.
    These are the three classes no published FFPE quality-control model has a
    word for, and the reason this module exists.

    **What the label covers, and why it is not always what was drawn.** Two of
    these classes are *fields* rather than objects. Freezing does not produce one
    hole a pathologist would outline; it produces a moth-eaten territory, and
    asked to mark it a human draws the territory. So the mask returned for ice
    crystal and for fragmentation is the morphological closing of the individual
    vacuoles or breaks -- the affected field -- not the holes themselves. The
    holes are still in the image and the model still learns their texture; what
    it is asked to output is the answer a human would give.

    Getting this wrong in either direction is costly. Label only the holes and a
    heavily damaged tile reports 30% coverage where a reader would say 100%, so
    no threshold behaves as a reader expects. Label the field for a *tear* and
    the model loses the ability to say where the tissue actually stopped. Tears
    are objects and are labelled as drawn.

    **Ice-crystal morphology.** Snap-frozen brain leaves rounded-to-angular clear
    spaces roughly 8-60 um across, densely clustered, with the displaced tissue
    compressed into the walls between them, so the walls are *denser* than the
    surrounding parenchyma rather than the same. Directional freezing elongates
    and aligns them. All four properties are modelled: size, packing, wall
    condensation, and a shared anisotropy axis per instance. The one that matters
    most for realism is the wall condensation -- without it the result reads as
    holes punched in tissue rather than as tissue pushed aside.

Responsibilities:
    Image maths for three generators. No selection policy, no I/O and no
    knowledge of tiles beyond the array handed in.

Dependencies:
    NumPy, OpenCV, and the artifactseg layer.
"""

from __future__ import annotations

import cv2
import numpy as np

from frozenqc.artifactseg.constants import (
    CLASS_FRAGMENTATION,
    CLASS_ICE_CRYSTAL,
    CLASS_TEAR,
)
from frozenqc.artifactseg.synthetic.base import (
    coherentNoise,
    compositeColour,
    compositeDensity,
    estimateGlassColour,
    feather,
    irregularBlob,
    stainDensity,
    wanderingPath,
)

# Vacuole diameters observed in snap-frozen central-nervous-system tissue, in
# microns. The lower bound is roughly a cell diameter -- below it a clear space
# is a normal perivascular or perineuronal space, not freezing damage, and a
# generator that drew them would teach the model to condemn normal histology.
#
# The upper bound was 60 um and is now 34. Drawn at 60 the vacuoles read as fat
# cells or empty lakes rather than freezing damage, which was visible immediately
# on the first real tile they were composited into. Sizes are drawn
# log-uniformly rather than uniformly for the same reason: real fields are
# dominated by small crystals with a few large ones, and a uniform draw inverts
# that, spending half its samples above 20 um.
_VACUOLE_MIN_MICRONS = 6.0
_VACUOLE_MAX_MICRONS = 34.0

# Window, in microns, that local vacuole density is measured over to decide the
# affected field. About two of the larger crystals wide -- broad enough to bridge
# the tissue walls between neighbouring vacuoles, narrow enough not to swallow
# clean tissue beyond the damage.
_FIELD_WINDOW_MICRONS = 45.0

# Fraction of the affected field the vacuoles themselves occupy. Below the floor
# the field is not convincingly damaged; above the ceiling the section would have
# no tissue left to be damaged.
_PACKING_MIN = 0.08
_PACKING_MAX = 0.55

# Side of the coarse grid the fragmentation Voronoi is computed on, as a
# divisor of the tile's shorter side. Coarse enough to be cheap, fine enough
# that the edge positions survive the dilation that follows.
_FRAGMENT_COARSE_DIVISOR = 4

# Extra haematoxylin and eosin optical density in the walls between vacuoles,
# where the displaced tissue is compressed.
_WALL_HAEMATOXYLIN = 0.38
_WALL_EOSIN = 0.28


class IceCrystalGenerator:
    """Draws a field of ice-crystal vacuolation into clean tissue."""

    def __init__(self, mpp: float) -> None:
        """Initialise the generator.

        Args:
            mpp: Microns per pixel of the tiles it will be given. Vacuole sizes
                are specified physically, so the same generator produces the same
                damage at any ladder resolution.
        """
        self._mpp = max(1e-3, mpp)

    @property
    def name(self) -> str:
        """Return the canonical generator name."""
        return "iceCrystal.vacuoleField"

    @property
    def classIndex(self) -> int:
        """Return the class this generator produces."""
        return CLASS_ICE_CRYSTAL

    def draw(
        self, image: np.ndarray, tissue: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Composite one vacuolated field into ``image``."""
        height, width = image.shape[:2]
        diameterMicrons = float(
            np.exp(
                rng.uniform(np.log(_VACUOLE_MIN_MICRONS), np.log(_VACUOLE_MAX_MICRONS))
            )
        )
        diameter = diameterMicrons / self._mpp
        radius = max(1.5, diameter / 2.0)
        packing = float(rng.uniform(_PACKING_MIN, _PACKING_MAX))
        elongation = float(rng.uniform(1.0, 2.4))
        axis = float(rng.uniform(0.0, np.pi))
        field = self._fieldMask(image.shape[:2], tissue, rng)
        if not field.any():
            return image, np.zeros((height, width), dtype=bool), {}

        vacuoles = self._vacuoles(
            (height, width), field, radius, packing, elongation, axis, rng
        )
        if not vacuoles.any():
            return image, np.zeros((height, width), dtype=bool), {}

        # Walls first: the tissue between the vacuoles is compressed, so it gains
        # density. Doing this before the holes are cut keeps the wall gradient
        # continuous into the hole edge, which is what a real crystal margin
        # looks like.
        wallWidth = int(max(1, round(radius * 0.35)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (wallWidth * 2 + 1,) * 2)
        walls = (
            cv2.dilate(vacuoles.astype(np.uint8), kernel).astype(bool) & ~vacuoles & field
        )
        wallAlpha = feather(walls, radius * 0.3) * float(rng.uniform(0.6, 1.0))
        result = compositeDensity(
            image,
            np.broadcast_to(
                stainDensity(_WALL_HAEMATOXYLIN, _WALL_EOSIN), (height, width, 3)
            ).copy(),
            wallAlpha,
        )

        # Then the holes, filled with this tile's own glass rather than white.
        glass = estimateGlassColour(image, tissue)
        holeAlpha = feather(vacuoles, max(0.6, radius * 0.12))
        # A vacuole is not perfectly empty -- a thin film of tissue often remains
        # in the light path, so the fill stops a little short of bare glass.
        clearance = float(rng.uniform(0.82, 0.99))
        result = compositeColour(result, glass, holeAlpha * clearance)

        parameters = {
            "vacuoleDiameterMicrons": diameterMicrons,
            "packing": packing,
            "elongation": elongation,
            "axisRadians": axis,
            "clearance": clearance,
            "fieldFraction": float(field.mean()),
        }
        damaged = self._densityField(vacuoles, packing, self._mpp) & tissue
        return result, damaged, parameters

    @staticmethod
    def _fieldMask(
        shape: tuple[int, int], tissue: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Return where on the tile the damage occurs.

        Freezing damage is regional, not uniform: it is worst where the block was
        coldest, so it arrives as a soft territory with a wandering border rather
        than as an even wash over the tile. A smooth noise field thresholded at a
        random level gives exactly that, and sometimes gives the whole tile --
        which is also correct, and is what most of this cohort looks like.
        """
        height, width = shape
        extent = float(rng.uniform(0.3, 1.0))
        if extent > 0.92:
            return tissue.copy()
        noise = coherentNoise((height, width), scale=max(height, width) / 2.5, rng=rng)
        threshold = float(np.quantile(noise, 1.0 - extent))
        return (noise >= threshold) & tissue

    @staticmethod
    def _vacuoles(
        shape: tuple[int, int],
        field: np.ndarray,
        radius: float,
        packing: float,
        elongation: float,
        axis: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Return the union of individual vacuoles inside the field."""
        height, width = shape
        fieldArea = float(field.sum())
        perVacuole = np.pi * radius * radius * elongation
        count = int(np.clip(fieldArea * packing / max(perVacuole, 1.0), 1, 4000))
        ys, xs = np.nonzero(field)
        if xs.size == 0:
            return np.zeros(shape, dtype=bool)
        picks = rng.integers(0, xs.size, size=count)
        vacuoles = np.zeros(shape, dtype=bool)
        for pick in picks:
            centre = (int(xs[pick]), int(ys[pick]))
            # Individual crystals vary widely inside one field; a single radius
            # would produce a texture no section has.
            thisRadius = float(radius * rng.uniform(0.45, 1.7))
            # Few vertices and high roughness on purpose. An ice crystal leaves an
            # angular, faceted space, not a round one; drawn smooth at 24 vertices
            # the result reads as adipose tissue, which is a class the model must
            # never confuse this with.
            vacuoles |= irregularBlob(
                shape,
                centre,
                thisRadius,
                rng,
                roughness=float(rng.uniform(0.45, 0.8)),
                elongation=elongation,
                angle=axis + float(rng.normal(0.0, 0.25)),
                vertices=int(rng.integers(9, 15)),
            )
        return vacuoles & field

    @staticmethod
    def _densityField(vacuoles: np.ndarray, packing: float, mpp: float) -> np.ndarray:
        """Return the affected field a human would outline around the vacuoles.

        Measured as *local vacuole density* over a fixed physical window rather
        than as a morphological closing. Closing was tried first and is wrong in
        both directions: sized off the vacuole radius it swallows clean tissue
        when the crystals are large, and fails to join them when they are small
        and sparse, so the same visual severity produced wildly different labels.

        Density is also the definition the project's existing frozen-section rule
        already uses, which matters more than the aesthetics: a synthetic label
        and a rule-seeded human annotation of the same field now mean the same
        thing, so the two supervision sources can sit in one training set without
        contradicting each other.

        The threshold scales with the packing that was drawn, floored so that a
        very sparse field still registers. A window is "damaged" once about a
        third of the local vacuole density is present -- below that the holes are
        isolated enough to be normal spaces rather than a moth-eaten territory.
        """
        window = int(max(3, round(_FIELD_WINDOW_MICRONS / mpp)) | 1)
        density = cv2.boxFilter(
            vacuoles.astype(np.float32), -1, (window, window), normalize=True
        )
        threshold = max(0.03, packing * 0.35)
        return density >= threshold


class TearGenerator:
    """Draws a tear -- one coherent void where the section broke."""

    def __init__(self, mpp: float) -> None:
        """Initialise the generator.

        Args:
            mpp: Microns per pixel of the tiles it will be given.
        """
        self._mpp = max(1e-3, mpp)

    @property
    def name(self) -> str:
        """Return the canonical generator name."""
        return "tear.wanderingVoid"

    @property
    def classIndex(self) -> int:
        """Return the class this generator produces."""
        return CLASS_TEAR

    def draw(
        self, image: np.ndarray, tissue: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Composite one tear into ``image``."""
        height, width = image.shape[:2]
        widthMicrons = float(rng.uniform(25.0, 260.0))
        halfWidth = max(1.0, widthMicrons / self._mpp / 2.0)
        path = wanderingPath((height, width), rng, steps=int(rng.integers(8, 26)))
        # A tear is not a constant-width slot: it gapes where the tissue pulled
        # furthest apart and closes to nothing where it runs out. Drawing it as a
        # sequence of circles of varying radius gives that taper for free.
        #
        # The taper does not start at zero. The path enters at a tile edge, and a
        # tear that crossed into this tile from the next one is already open when
        # it arrives; tapering both ends made every tear a lens floating inside
        # the tile, which is a shape tears do not have.
        void = np.zeros((height, width), dtype=np.uint8)
        taper = np.sin(np.linspace(0.42 * np.pi, np.pi, len(path))) ** float(
            rng.uniform(0.4, 1.2)
        )
        jitter = coherentNoise((1, len(path)), scale=4.0, rng=rng)[0]
        for index, point in enumerate(path):
            thisRadius = halfWidth * taper[index] * (0.55 + 0.9 * float(jitter[index]))
            if thisRadius < 0.5:
                continue
            cv2.circle(void, (int(point[0]), int(point[1])), int(round(thisRadius)), 1, -1)
        voidMask = void.astype(bool) & tissue
        if not voidMask.any():
            return image, np.zeros((height, width), dtype=bool), {}

        # Tissue retracts from a tear, so its lips are slightly condensed.
        lipWidth = int(max(1, round(halfWidth * 0.25)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (lipWidth * 2 + 1,) * 2)
        lips = cv2.dilate(voidMask.astype(np.uint8), kernel).astype(bool) & ~voidMask
        result = compositeDensity(
            image,
            np.broadcast_to(stainDensity(0.2, 0.15), (height, width, 3)).copy(),
            feather(lips, max(1.0, halfWidth * 0.2)) * 0.8,
        )
        # The feather is capped in absolute pixels, not scaled with the tear's
        # width. Scaled, a wide tear got an 18-pixel transition and read as a soft
        # wash rather than a break; a real tear has a definite edge however wide
        # it gapes, because the tissue either is or is not there.
        glass = estimateGlassColour(image, tissue)
        result = compositeColour(
            result, glass, feather(voidMask, min(4.0, max(0.6, halfWidth * 0.15))) * 0.97
        )
        parameters = {
            "widthMicrons": widthMicrons,
            "lengthPoints": float(len(path)),
            "areaFraction": float(voidMask.mean()),
        }
        return result, voidMask, parameters


class FragmentationGenerator:
    """Draws a field where the section has broken into separated pieces."""

    def __init__(self, mpp: float) -> None:
        """Initialise the generator.

        Args:
            mpp: Microns per pixel of the tiles it will be given.
        """
        self._mpp = max(1e-3, mpp)

    @property
    def name(self) -> str:
        """Return the canonical generator name."""
        return "fragmentation.voronoiBreaks"

    @property
    def classIndex(self) -> int:
        """Return the class this generator produces."""
        return CLASS_FRAGMENTATION

    def draw(
        self, image: np.ndarray, tissue: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Composite a fragmented field into ``image``."""
        height, width = image.shape[:2]
        fragmentMicrons = float(rng.uniform(120.0, 700.0))
        cellSize = max(6.0, fragmentMicrons / self._mpp)
        gapMicrons = float(rng.uniform(8.0, 60.0))
        gapPixels = max(1.0, gapMicrons / self._mpp)

        # Fragment boundaries as exact Voronoi edges between scattered seeds: two
        # neighbouring pixels assigned to different seeds are on a boundary. An
        # earlier attempt thresholded the Laplacian of the distance transform,
        # which produced a soft wash over the whole tile rather than distinct
        # breaks -- the ridge of a distance transform is thin and its Laplacian
        # is dominated by the cones on either side.
        #
        # Real breaks part along tissue planes rather than along straight
        # bisectors, so the edges are perturbed by coherent noise before they are
        # opened, and only the portions where the noise is high actually break --
        # a fragmented section still holds together in places.
        seedCount = int(np.clip((height * width) / (cellSize**2), 2, 400))
        # The Voronoi partition is computed on a coarse grid and its edges scaled
        # up. Labelling every pixel with its nearest seed at full resolution cost
        # 676 ms a tile -- by far the most expensive generator in the set, and for
        # nothing: the edges are dilated to a gap width immediately afterwards,
        # so sub-coarse-pixel precision in the boundary is discarded anyway.
        coarse = max(64, int(min(height, width) // _FRAGMENT_COARSE_DIVISOR))
        scaleY, scaleX = coarse / height, coarse / width
        seeds = np.full((coarse, coarse), 255, dtype=np.uint8)
        xs = np.clip((rng.integers(0, width, seedCount) * scaleX).astype(int), 0, coarse - 1)
        ys = np.clip((rng.integers(0, height, seedCount) * scaleY).astype(int), 0, coarse - 1)
        seeds[ys, xs] = 0
        _, labels = cv2.distanceTransformWithLabels(
            seeds, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
        )
        coarseEdges = np.zeros((coarse, coarse), dtype=bool)
        coarseEdges[:, :-1] |= labels[:, :-1] != labels[:, 1:]
        coarseEdges[:-1, :] |= labels[:-1, :] != labels[1:, :]
        edges = (
            cv2.resize(
                coarseEdges.astype(np.uint8),
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        )
        noise = coherentNoise((height, width), scale=cellSize / 1.5, rng=rng)
        breaks = edges & (noise > float(rng.uniform(0.35, 0.6)))
        thickness = int(max(1, round(gapPixels / 2.0)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thickness * 2 + 1,) * 2)
        breaks = cv2.dilate(breaks.astype(np.uint8), kernel).astype(bool) & tissue
        if not breaks.any():
            return image, np.zeros((height, width), dtype=bool), {}

        glass = estimateGlassColour(image, tissue)
        result = compositeColour(image, glass, feather(breaks, gapPixels * 0.3) * 0.95)

        # The closing kernel is capped against the tile. Sized purely off the
        # fragment scale it reached 840 pixels on a 512-pixel tile, which is both
        # meaningless -- a structuring element larger than the image closes
        # everything -- and astonishingly slow: a 295-pixel ellipse alone costs
        # two seconds, which made this the most expensive generator in the set by
        # a factor of twenty. The Voronoi it was blamed on costs 12 ms.
        side = int(min(max(3, round(cellSize * 0.6)), min(height, width) // 6) | 1)
        closeKernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))
        fieldMask = (
            cv2.morphologyEx(breaks.astype(np.uint8), cv2.MORPH_CLOSE, closeKernel).astype(bool)
            & tissue
        )
        parameters = {
            "fragmentMicrons": fragmentMicrons,
            "gapMicrons": gapMicrons,
            "breakFraction": float(breaks.mean()),
        }
        return result, fieldMask, parameters
