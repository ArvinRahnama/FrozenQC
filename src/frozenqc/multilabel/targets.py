"""Training views whose labels keep overlapping artifacts apart, at any zoom.

Purpose:
    The inherited compositor draws several artifacts into one tile and gives every
    pixel to whichever class ranks highest, so a fold through ice-damaged tissue is
    taught as "fold, not ice". Here each class keeps its own mask.

    Labels are three-valued per class: present, absent, or unknown. Unknown is used
    where the evidence cannot settle it:

    * for every class that cannot be recognised at the zoom of the view;
    * under an opaque artifact, for everything belonging to the tissue beneath;
    * for ice, where the density rule and the void rule disagree -- no expert has
      drawn that boundary, so it is not taught as either answer;
    * where a drawn artifact changed nothing that can be seen;
    * where the source tissue may itself hold an artifact nobody has labelled: gaps
      that could be tears, dark strips that could be folds, ink. A wide view nearly
      always contains some, and calling them absent would teach that real folds
      are normal.

    Both masks are packed into ``uint16`` bit fields: seven times smaller than
    fourteen byte masks on the way from a loader process to the GPU.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from frozenqc.artifactseg.cleanpool import CleanTileScreen
from frozenqc.artifactseg.synthetic import buildGenerators
from frozenqc.artifactseg.synthetic.base import tissueMaskOf
from frozenqc.artifactseg.synthetic.compositor import _APPLICATION_STAGES, CompositionPolicy
from frozenqc.multilabel.doubt import UNMEASURED_BITS
from frozenqc.multilabel.drawn import (
    OverlapFoldGenerator,
    SqueezeGenerator,
    TracedIceCrystalGenerator,
    VisibleStainDefectGenerator,
)
from frozenqc.multilabel.icemaps import AGREED, DISPUTED
from frozenqc.multilabel.inkmaps import INK, measureInk
from frozenqc.multilabel.morphology import closeDisc, openDisc
from frozenqc.multilabel.taxonomy import (
    CHANNEL_NAMES,
    CLASSES,
    ICE_CHANNEL,
    TARGET_COUNT,
    VOID_CHANNEL,
    VOID_ZOOM,
    bit,
    bitsOf,
    hiddenBits,
)
from frozenqc.multilabel.voids import VoidParameters, measureVoids, opticalDensity
from frozenqc.preprocessing.marker import detectMarker

ALL_BITS = (1 << TARGET_COUNT) - 1
VOID_BIT = bit(VOID_CHANNEL)
ICE_BIT = bit(ICE_CHANNEL)
FOLD_BIT = bitsOf("fold")
DYE_BIT = bitsOf("markingDye")
# Everything that is a statement about the tissue, and so unreadable under an
# opaque deposit and meaningless where the tissue is gone.
SECTION_BITS = sum(bit(item.id) for item in CLASSES if item.layer == "section") | VOID_BIT
GAP_BITS = bitsOf("tear", "fragmentation")
# What an unlabelled dark patch in the source tissue could be.
DARK_BITS = bitsOf("fold", "darkSpot", "foreignObject", "bloodPooling", "stainDefect", "markingDye")
INK_BITS = bitsOf("markingDye", "darkSpot", "foreignObject") | SECTION_BITS
_HIDING = frozenset(item.name for item in CLASSES if item.hides)
# These move pixels, so the tissue is measured after them, not before.
_DEFORMING = frozenset({"compression", "chatter"})

# Doubled tissue is about twice as dense as the section around it.
_DARK_RATIO = 1.8
_DARK_SMOOTHING_MICRONS = 12.0
# Clear gaps inside a section up to this wide are damage; wider ones are glass.
_GAP_MICRONS = 200.0
_GAP_OD = 0.06
_INK_MICRONS = 16.0
# A drawn artifact counts as visible where it changed the picture by this many grey
# levels on average over a small neighbourhood.
_VISIBLE_CHANGE = 3.0
_VISIBLE_MICRONS = 25.0
# Dye and stain shifts cover most of whatever they are drawn on. In a wide view that
# hides everything else, so there they are drawn less often, and folds more.
_WIDE_MICRONS = 700.0
_WIDE_WEIGHTS = {"markingDye": 0.4, "stainDefect": 0.5, "fold": 1.5}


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


class MultiLabelCompositor:
    """Draws artifacts into a view and keeps one mask per class."""

    def __init__(
        self, policy: CompositionPolicy, screen: CleanTileScreen, voids: VoidParameters
    ) -> None:
        """Initialise the compositor.

        Args:
            policy: How many artifacts to draw and how often each class.
            screen: Thresholds of the density rule.
            voids: Thresholds of the void rule.
        """
        self._policy = policy
        self._screen = screen
        self._voids = voids

    def compose(
        self,
        image: np.ndarray,
        mpp: float,
        rng: np.random.Generator,
        ice: np.ndarray | None = None,
        folds: np.ndarray | None = None,
        forEveryZoom: bool = False,
        doubt: np.ndarray | None = None,
        require: tuple[str, ...] | None = None,
        untouched: bool = False,
    ) -> MultiLabelTile:
        """Return one labelled view built from a real one.

        Args:
            image: A real view. It may carry damage of its own, which is measured
                and labelled, or marked unknown.
            mpp: Its microns per pixel.
            rng: Seeded generator; the same seed rebuilds the same view.
            ice: Ice labels measured at fine resolution, for views too wide to
                measure them in. Without them ice is unknown there.
            folds: How strongly each pixel is covered by a fold measured on the slide,
                from 0 to 1. The edge of a strip, in between, is left unknown.
            forEveryZoom: Label every class, also those this zoom does not show, because
                the picture will be viewed at other zooms too.
            doubt: Packed claims of an earlier model about the untouched slide. They make
                a class unknown and never present.
            require: Draw exactly these artifacts instead of a random choice.
            untouched: Draw nothing, and claim nothing about classes that no measurement
                covers. For slides known to be damaged in ways nobody has labelled.
        """
        hidden = 0 if forEveryZoom else hiddenBits(mpp)
        generators = {
            **buildGenerators(mpp),
            "iceCrystal": TracedIceCrystalGenerator(mpp),
            "fold": OverlapFoldGenerator(mpp),
            "compression": SqueezeGenerator(mpp),
            "stainDefect": VisibleStainDefectGenerator(mpp),
        }
        if untouched:
            chosen = ()
        elif require is not None:
            chosen = tuple(name for stage in _APPLICATION_STAGES for name in stage if name in require)
        else:
            chosen = self._choose(rng, hidden, image.shape[0] * mpp)
        first = [name for name in chosen if name in _DEFORMING]
        rest = [name for name in chosen if name not in _DEFORMING]
        result = image
        tissue = tissueMaskOf(image)
        moved: list[tuple[str, np.ndarray]] = []
        faint = np.zeros(tissue.shape, dtype=np.uint16)
        for name in first:
            before = result
            result, mask = self._draw(generators[name], before, tissue, rng)
            faint |= self._faint(name, before, result, mask, mpp)
            moved.append((name, mask))
        if moved:
            tissue = tissueMaskOf(result)
        present, unknown = self._measure(result, tissue, mpp, ice, folds)
        if doubt is not None:
            unknown |= doubt & np.uint16(UNMEASURED_BITS)
        if untouched:
            unknown |= np.uint16(UNMEASURED_BITS)
        # Last, because coloured ink is certain where an earlier model's opinion is not.
        self._markInk(measureInk(result, mpp) == INK, present, unknown)
        for name, mask in moved:
            self._mark(name, mask, present, unknown)
        for name in rest:
            before = result
            result, mask = self._draw(generators[name], before, tissue, rng)
            faint |= self._faint(name, before, result, mask, mpp)
            voids = generators[name].lastVoids if name == "iceCrystal" else None
            self._mark(name, mask, present, unknown, voids)
        unknown |= faint | np.uint16(hidden)
        present &= ~unknown
        targets = np.stack([present, unknown], axis=-1)
        return MultiLabelTile(np.ascontiguousarray(result), targets, tuple(first + rest))

    def _choose(self, rng: np.random.Generator, hidden: int, fieldMicrons: float) -> tuple[str, ...]:
        """Pick the artifacts to draw, in the order light would meet them."""
        policy = self._policy
        if rng.random() < policy.cleanFraction:
            return ()
        names = [name for name in policy.selectable() if not hidden & bit(CHANNEL_NAMES.index(name))]
        wide = fieldMicrons > _WIDE_MICRONS
        weights = np.array(
            [policy.weights[name] * (_WIDE_WEIGHTS.get(name, 1.0) if wide else 1.0) for name in names]
        )
        # A view four times as wide has room for more than a close one.
        most = policy.maxArtifacts + (1 if wide else 0) + (1 if fieldMicrons > 1500 else 0)
        count = min(int(rng.integers(max(1, policy.minArtifacts), most + 1)), len(names))
        picked = {
            names[i] for i in rng.choice(len(names), count, replace=False, p=weights / weights.sum())
        }
        return tuple(name for stage in _APPLICATION_STAGES for name in stage if name in picked)

    @staticmethod
    def _draw(
        generator, image: np.ndarray, tissue: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run one generator on its own child seed."""
        child = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
        drawn, mask, _ = generator.draw(image, tissue, child)
        return drawn, mask

    @staticmethod
    def _faint(name: str, before: np.ndarray, after: np.ndarray, mask: np.ndarray, mpp: float) -> np.ndarray:
        """Return the class, as a bit, where it was drawn but cannot be seen."""
        result = np.zeros(mask.shape, dtype=np.uint16)
        if mask.any():
            change = cv2.absdiff(before, after).astype(np.float32).mean(axis=2)
            side = int(max(9, round(_VISIBLE_MICRONS / mpp))) | 1
            local = cv2.blur(change, (side, side))
            result[mask & (local < _VISIBLE_CHANGE)] = bit(CHANNEL_NAMES.index(name))
        return result

    def _measure(
        self,
        image: np.ndarray,
        tissue: np.ndarray,
        mpp: float,
        ice: np.ndarray | None,
        folds: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Label the damage the source tissue already had, or mark it unknown."""
        present = np.zeros(tissue.shape, dtype=np.uint16)
        unknown = np.zeros(tissue.shape, dtype=np.uint16)
        if mpp <= VOID_ZOOM[1] * 1.3:
            damaged, uncertain = sparseTissue(tissue, mpp, self._screen)
            measured = measureVoids(image, mpp, self._voids)
            agreed = damaged & measured.field
            disputed = (damaged | uncertain | measured.field) & ~agreed
            present[measured.voids] |= VOID_BIT
            unknown[measured.gaps] |= GAP_BITS | ICE_BIT | VOID_BIT
            present[agreed] |= ICE_BIT
            unknown[disputed] |= ICE_BIT
        elif ice is not None:
            present[ice == AGREED] |= ICE_BIT
            unknown[ice == DISPUTED] |= ICE_BIT
        else:
            unknown |= ICE_BIT
        unknown |= suspectBits(image, tissue, mpp)
        if folds is not None:
            unknown[folds > 0.1] |= FOLD_BIT
            sure = folds > 0.6
            present[sure] |= FOLD_BIT
            unknown[sure] &= ~np.uint16(FOLD_BIT)
        return present, unknown

    @staticmethod
    def _markInk(ink: np.ndarray, present: np.ndarray, unknown: np.ndarray) -> None:
        """Label real coloured ink. What it covers is unknown, but it is no fold itself."""
        if not ink.any():
            return
        unknown[ink] |= SECTION_BITS
        present[ink] = (present[ink] & ~np.uint16(FOLD_BIT)) | DYE_BIT
        unknown[ink] &= ~np.uint16(DYE_BIT | FOLD_BIT)

    @staticmethod
    def _mark(
        name: str,
        mask: np.ndarray,
        present: np.ndarray,
        unknown: np.ndarray,
        voids: np.ndarray | None = None,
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
            unknown[mask] &= ~np.uint16(ICE_BIT)
            if voids is not None:
                present[voids] |= VOID_BIT
                unknown[voids] &= ~np.uint16(VOID_BIT)
        present[mask] |= own
        unknown[mask] &= ~np.uint16(own)


def sparseTissue(
    tissue: np.ndarray, mpp: float, screen: CleanTileScreen
) -> tuple[np.ndarray, np.ndarray]:
    """Return where the density rule calls tissue damaged, and where it cannot say.

    The rule is ``measureVacuolation`` of the baseline, computed with faster shape
    operations. A test holds the two together.
    """
    footprint = closeDisc(tissue, int(max(3, round(30.0 / mpp))) | 1)
    window = int(max(3, round(22.5 / mpp))) | 1
    density = cv2.boxFilter(tissue.astype(np.float32), -1, (window, window), normalize=True)
    damaged = footprint & (density < screen.solidDensity)
    if screen.vacuoleOpeningMicrons > 0.0:
        damaged = openDisc(damaged, int(max(3, round(screen.vacuoleOpeningMicrons / mpp))) | 1)
    return damaged, footprint & ~damaged & (density < screen.uncertainDensity)


def suspectBits(image: np.ndarray, tissue: np.ndarray, mpp: float) -> np.ndarray:
    """Return, per pixel, the classes the untouched source tissue might already show.

    Judged against the view itself: much darker than its own tissue, clear inside
    its own section, or coloured like ink.
    """
    result = np.zeros(tissue.shape, dtype=np.uint16)
    density = opticalDensity(image)
    smooth = cv2.GaussianBlur(density, (0, 0), max(0.6, _DARK_SMOOTHING_MICRONS / mpp))
    inTissue = smooth[tissue]
    if inTissue.size > 100:
        usual = float(np.median(inTissue))
        result[smooth > max(_DARK_RATIO * usual, 0.35)] |= DARK_BITS
    ink = detectMarker(image, 0.30, 0.20, 0.90)
    # A dark nucleus is as black as ink. Ink is wider than one.
    core = int(max(2, round(_INK_MICRONS / mpp)))
    ink = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((core, core), np.uint8)) > 0
    if ink.any():
        reach = int(max(3, round(20.0 / mpp))) | 1
        near = cv2.dilate(ink.astype(np.uint8), np.ones((reach, reach), np.uint8)) > 0
        result[near] |= np.uint16(INK_BITS)
    if mpp > VOID_ZOOM[1] * 1.3:
        section = closeDisc(tissue, int(max(3, round(_GAP_MICRONS / mpp))) | 1)
        clear = cv2.GaussianBlur(density, (0, 0), max(0.6, 6.0 / mpp)) < _GAP_OD
        result[section & clear] |= GAP_BITS
    return result
