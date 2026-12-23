"""Training tiles whose labels keep overlapping artifacts apart.

Purpose:
    The inherited compositor draws several artifacts into one tile and then gives
    every pixel to whichever class ranks highest, so a fold through ice-damaged
    tissue is taught as "fold, not ice". Here each class keeps its own mask.

    Labels are three-valued per class: present, absent, or unknown. Unknown is
    used where the evidence cannot settle it:

    * under an opaque artifact, for everything belonging to the tissue beneath;
    * for ice-crystal damage, where the density rule and the void rule disagree --
      no expert has drawn that boundary, so it is not taught as either answer;
    * for tears and fragmentation, in wide gaps the source tile already had.

    Both masks are packed into ``uint16`` bit fields: seven times smaller than
    fourteen byte masks on the way from a loader process to the GPU.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from frozenqc.artifactseg.augment import TileAugmenter
from frozenqc.artifactseg.cleanpool import CleanTileScreen, measureVacuolation
from frozenqc.artifactseg.synthetic.base import SyntheticArtifact, tissueMaskOf
from frozenqc.artifactseg.synthetic.compositor import ArtifactCompositor, CompositionPolicy
from frozenqc.artifactseg.synthetic.freezing import IceCrystalGenerator
from frozenqc.multilabel.taxonomy import (
    CHANNEL_NAMES,
    CLASSES,
    ICE_CHANNEL,
    TARGET_COUNT,
    VOID_CHANNEL,
    bit,
    bitsOf,
)
from frozenqc.multilabel.voids import VoidParameters, measureVoids

ALL_BITS = (1 << TARGET_COUNT) - 1
VOID_BIT = bit(VOID_CHANNEL)
ICE_BIT = bit(ICE_CHANNEL)
# Everything that is a statement about the tissue, and so unreadable under an
# opaque deposit and meaningless where the tissue is gone.
SECTION_BITS = sum(bit(item.id) for item in CLASSES if item.layer == "section") | VOID_BIT
GAP_BITS = bitsOf("tear", "fragmentation") | ICE_BIT | VOID_BIT
_HIDING = frozenset(item.name for item in CLASSES if item.hides)
# These move pixels, so the tissue is measured after them, not before.
_DEFORMING = frozenset({"compression", "chatter", "fold"})


class TracedIceCrystalGenerator(IceCrystalGenerator):
    """The inherited ice generator, also reporting the individual voids it drew."""

    def __init__(self, mpp: float) -> None:
        super().__init__(mpp)
        self.lastVoids: np.ndarray | None = None

    def _vacuoles(self, *args, **kwargs) -> np.ndarray:  # type: ignore[override]
        """Draw the voids and keep them."""
        self.lastVoids = IceCrystalGenerator._vacuoles(*args, **kwargs)
        return self.lastVoids


@dataclass(frozen=True, slots=True, eq=False)
class MultiLabelTile:
    """An image with one packed mask of what is present and one of what is unknown.

    Attributes:
        image: ``(H, W, 3)`` ``uint8`` RGB.
        targets: ``(H, W, 2)`` ``uint16``; channel 0 present, channel 1 unknown.
        drawn: Names of the artifacts drawn, in order.
    """

    image: np.ndarray
    targets: np.ndarray
    drawn: tuple[str, ...]


class MultiLabelCompositor(ArtifactCompositor):
    """Draws artifacts into a tile and keeps one mask per class."""

    def __init__(
        self,
        generators: dict[str, SyntheticArtifact],
        policy: CompositionPolicy,
        mpp: float,
        screen: CleanTileScreen,
        voids: VoidParameters,
    ) -> None:
        """Initialise the compositor.

        Args:
            generators: Generators by class name, for tiles at ``mpp``.
            policy: How many artifacts to draw and how often each class.
            mpp: Microns per pixel of the tiles.
            screen: Thresholds of the density rule.
            voids: Thresholds of the void rule.
        """
        super().__init__({**generators, "iceCrystal": TracedIceCrystalGenerator(mpp)}, policy)
        self._mpp = mpp
        self._screen = screen
        self._voids = voids

    def composeTile(self, image: np.ndarray, rng: np.random.Generator) -> MultiLabelTile:
        """Return one labelled tile built from a real one.

        Args:
            image: A real tile. It may carry ice damage of its own, which is
                measured and labelled.
            rng: Seeded generator; the same seed rebuilds the same tile.
        """
        chosen = self._choose(rng)
        first = [name for name in chosen if name in _DEFORMING]
        rest = [name for name in chosen if name not in _DEFORMING]
        result = image
        tissue = tissueMaskOf(image)
        moved: list[tuple[str, np.ndarray]] = []
        for name in first:
            result, mask = self._draw(name, result, tissue, rng)
            moved.append((name, mask))
        if moved:
            tissue = tissueMaskOf(result)
        present, unknown = self._measure(result, tissue)
        for name, mask in moved:
            self._mark(name, mask, present, unknown)
        for name in rest:
            result, mask = self._draw(name, result, tissue, rng)
            self._mark(name, mask, present, unknown)
        present &= ~unknown
        targets = np.stack([present, unknown], axis=-1)
        return MultiLabelTile(np.ascontiguousarray(result), targets, tuple(first + rest))

    def _draw(
        self, name: str, image: np.ndarray, tissue: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run one generator on its own child seed."""
        child = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
        drawn, mask, _ = self._generators[name].draw(image, tissue, child)
        return drawn, mask

    def _measure(self, image: np.ndarray, tissue: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Label the damage the source tile already had."""
        density = measureVacuolation(tissue, self._mpp, self._screen)
        measured = measureVoids(image, self._mpp, self._voids)
        present = np.zeros(tissue.shape, dtype=np.uint16)
        unknown = np.zeros(tissue.shape, dtype=np.uint16)
        agreed = density.damaged & measured.field
        disputed = (density.damaged | density.uncertain | measured.field) & ~agreed
        present[agreed] |= ICE_BIT
        unknown[disputed] |= ICE_BIT
        present[measured.voids] |= VOID_BIT
        unknown[measured.gaps] |= GAP_BITS
        return present, unknown

    def _mark(
        self, name: str, mask: np.ndarray, present: np.ndarray, unknown: np.ndarray
    ) -> None:
        """Record one drawn artifact and what it does to the labels beneath it."""
        if not mask.any():
            return
        own = bit(CHANNEL_NAMES.index(name))
        if name in _HIDING:
            unknown[mask] |= SECTION_BITS
        elif name == "tear":
            present[mask] &= ~np.uint16(SECTION_BITS)
            unknown[mask] &= ~np.uint16(SECTION_BITS)
        elif name == "fold":
            # The upper layer hides damage in the lower one.
            unknown[mask] |= (present[mask] & ICE_BIT) | VOID_BIT
        elif name == "outOfFocus":
            unknown[mask] |= VOID_BIT
        elif name == "iceCrystal":
            voids = self._generators[name].lastVoids  # type: ignore[attr-defined]
            unknown[mask] &= ~np.uint16(ICE_BIT)
            if voids is not None:
                present[voids] |= VOID_BIT
                unknown[voids] &= ~np.uint16(VOID_BIT)
        present[mask] |= own
        unknown[mask] &= ~np.uint16(own)


class MultiLabelAugmenter(TileAugmenter):
    """The inherited augmentation, applied to packed masks."""

    def _affine(
        self, image: np.ndarray, labels: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Rotate and scale; pixels from outside the tile become unknown."""
        policy = self._policy
        height, width = image.shape[:2]
        angle = float(rng.uniform(-policy.rotationDegrees, policy.rotationDegrees))
        scale = 1.0 + float(rng.uniform(-policy.scaleJitter, policy.scaleJitter))
        matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, scale)
        warped = cv2.warpAffine(
            image, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
        targets = cv2.warpAffine(
            labels,
            matrix,
            (width, height),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, ALL_BITS),
        )
        return warped, targets
