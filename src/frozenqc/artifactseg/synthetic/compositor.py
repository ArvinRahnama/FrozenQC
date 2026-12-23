"""Assembling synthetic artifacts into labelled training tiles.

Purpose:
    Turn a clean tissue tile into a labelled example by compositing artifacts
    into it, and record exactly what was done so the tile can be rebuilt.

    **Order of application is physics, not preference.** Light passes through the
    section, then through whatever sits on top of it, then through the optics. So
    the section's own defects go first, pigments next, contaminants above the
    section after that, and defocus last -- defocus blurs everything beneath it,
    including a hair, which is what a real out-of-focus field with a hair in it
    looks like. Applying blur before the hair would leave a sharp hair on a soft
    background, which is the one arrangement the microscope cannot produce.

    **Where two artifacts land on one pixel, the label is resolved by
    :data:`LABEL_PRIORITY`, not by drawing order.** Otherwise the same two
    artifacts would produce different labels depending on a shuffle.

    **The honest limitation, stated here because this is where it enters.** Every
    pixel not covered by an injected artifact, and not otherwise accounted for,
    is labelled ``tissue``. That is a claim about the source tile, and it is only
    as good as the mining that selected it. A real fold the miner missed becomes
    a ``tissue`` label sitting on a fold, and the model is actively taught that
    folds are normal. This is the dominant noise term in synthetic training and
    no amount of generator realism removes it.

    **For one class that claim was not merely noisy, it was systematically
    false, and it is now repaired.** Measured over the 13,432 tiles the miner
    actually produced, a mean 9.9% of every canvas was real ice-crystal
    vacuolation -- and all of it was labelled ``tissue`` here while the synthetic
    generator's vacuolation, drawn into the same tile, was labelled
    ``iceCrystal``. Nothing separated the two but the generator's rendering
    signature, so that is what the model learned; measured against blind
    judgement it detected ice crystal on none of 120 tiles. :meth:`compose`
    therefore takes the canvas's own measured vacuolation and seeds the label map
    with it, and takes the band where the measurement is equivocal and seeds
    ``IGNORE_INDEX``. Both are still overwritable by any artifact composited on
    top, because a fold over damaged tissue is a fold.

Responsibilities:
    Selection, ordering, compositing and recipe recording. No image maths of its
    own and no I/O.

Dependencies:
    NumPy, and the artifactseg layer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from frozenqc.artifactseg.constants import (
    CLASS_BACKGROUND,
    CLASS_ICE_CRYSTAL,
    CLASS_NAMES,
    CLASS_TISSUE,
    IGNORE_INDEX,
    LABEL_PRIORITY,
)
from frozenqc.artifactseg.models import SyntheticRecipe
from frozenqc.artifactseg.synthetic.base import SyntheticArtifact, tissueMaskOf

# Rank of each class in the priority order, for O(1) comparison during
# compositing. Lower rank wins.
_PRIORITY_RANK: dict[int, int] = {
    classIndex: rank for rank, classIndex in enumerate(LABEL_PRIORITY)
}

# The order artifacts are physically applied in, by class index. Not the same as
# the label priority: this is about what the light passes through, that is about
# what the reader loses.
_APPLICATION_STAGES: tuple[tuple[str, ...], ...] = (
    # 1. The section deforms while it is cut and handled.
    ("compression", "chatter", "fold"),
    # 2. The tissue itself is damaged or missing.
    ("iceCrystal", "tear", "fragmentation"),
    # 3. What the tissue is coloured with.
    ("bloodPooling", "markingDye", "stainDefect"),
    # 4. What settles on top of the section.
    ("darkSpot", "foreignObject", "bubbleEdge"),
    # 5. The optics, last, because they blur everything above.
    ("outOfFocus",),
)


@dataclass(frozen=True, slots=True)
class CompositionPolicy:
    """How many artifacts to draw, and how often each class is chosen.

    Attributes:
        weights: Relative selection weight per class name. A class at zero is
            never drawn. Weights are relative, not probabilities, so a class can
            be emphasised without renormalising the rest by hand.
        minArtifacts: Fewest artifacts to composite into one tile. Zero lets a
            tile come through clean, which the training set needs: without clean
            examples the model learns that every tile contains something.
        maxArtifacts: Most artifacts to composite into one tile.
        cleanFraction: Share of tiles left entirely clean regardless of the
            counts above.
    """

    weights: dict[str, float]
    minArtifacts: int = 1
    maxArtifacts: int = 3
    cleanFraction: float = 0.25

    def selectable(self) -> tuple[str, ...]:
        """Return the class names with a positive weight, in vocabulary order."""
        return tuple(
            name for name in CLASS_NAMES if float(self.weights.get(name, 0.0)) > 0.0
        )


@dataclass(frozen=True, slots=True, eq=False)
class CompositionResult:
    """One composited tile and everything needed to explain it.

    Attributes:
        image: The composited ``(H, W, 3)`` ``uint8`` RGB tile.
        labels: The ``(H, W)`` ``uint8`` class map.
        recipes: What was drawn, in application order.
    """

    image: np.ndarray
    labels: np.ndarray
    recipes: tuple[SyntheticRecipe, ...]


class ArtifactCompositor:
    """Composites a selection of artifacts into a clean tile."""

    def __init__(
        self, generators: dict[str, SyntheticArtifact], policy: CompositionPolicy
    ) -> None:
        """Initialise the compositor.

        Args:
            generators: Generators keyed by class name.
            policy: How many artifacts to draw and how often each class is used.
        """
        self._generators = generators
        self._policy = policy

    def compose(
        self,
        image: np.ndarray,
        rng: np.random.Generator,
        tissue: np.ndarray | None = None,
        vacuolated: np.ndarray | None = None,
        equivocal: np.ndarray | None = None,
    ) -> CompositionResult:
        """Composite artifacts into one clean tile.

        Args:
            image: An ``(H, W, 3)`` ``uint8`` RGB tile believed to be clean
                *except* for the freezing damage described by ``vacuolated``.
            rng: Seeded generator. Every draw comes from here, so the same seed
                and the same source tile rebuild the same example exactly.
            tissue: Optional tissue mask; derived from the tile when omitted.
            vacuolated: Optional mask of the canvas's own measured ice-crystal
                damage, labelled as such instead of as ``tissue``. Omitting it
                restores the behaviour that produced a detector scoring zero on
                this class, so it is omitted only by callers with no measurement
                to offer.
            equivocal: Optional mask of pixels the measurement cannot decide.
                Labelled ``IGNORE_INDEX``: the boundary between normal frozen
                intercellular space and freezing damage is a clinical judgement,
                and asserting either answer there would be inventing one.

        Returns:
            The composited tile, its label map and its recipes.
        """
        height, width = image.shape[:2]
        tissueMask = tissueMaskOf(image) if tissue is None else tissue
        labels = np.where(tissueMask, CLASS_TISSUE, CLASS_BACKGROUND).astype(np.uint8)
        ranks = np.where(
            tissueMask, _PRIORITY_RANK[CLASS_TISSUE], _PRIORITY_RANK[CLASS_BACKGROUND]
        ).astype(np.int16)

        # Seeded before any generator runs, and at each class's own priority, so
        # a generator drawing over damaged tissue still wins: ink on top of an
        # ice-crystal field is ink.
        #
        # Both masks are applied whole rather than intersected with the tissue
        # mask, and the clear spaces inside a vacuolated field are therefore
        # labelled ``iceCrystal`` rather than ``background``. That is the same
        # choice :mod:`frozenqc.artifactseg.synthetic.freezing` makes for the
        # vacuoles it draws -- the label is the affected field, because that is
        # what a reader asked to mark freezing damage outlines -- and the two
        # have to agree or the model is again being taught to tell real damage
        # from drawn damage. The masks arrive already limited to the section
        # footprint, so this cannot spill onto glass beyond the section.
        #
        # The equivocal band does not take a rank. It must stay overwritable by
        # anything at all: ignore is a weaker claim than ``tissue``, not a
        # stronger one.
        if vacuolated is not None:
            labels[vacuolated] = CLASS_ICE_CRYSTAL
            ranks[vacuolated] = _PRIORITY_RANK[CLASS_ICE_CRYSTAL]
        if equivocal is not None:
            unknown = equivocal if vacuolated is None else (equivocal & ~vacuolated)
            labels[unknown] = IGNORE_INDEX

        chosen = self._choose(rng)
        if not chosen:
            return CompositionResult(image.copy(), labels, ())

        result = image
        recipes: list[SyntheticRecipe] = []
        for className in chosen:
            generator = self._generators.get(className)
            if generator is None:
                continue
            # Each generator gets its own child seed, drawn from the parent, so a
            # single generator's parameters can be changed without shifting every
            # later draw in the tile -- otherwise every recipe in the dataset
            # becomes invalid the moment one generator is touched.
            seed = int(rng.integers(0, 2**31 - 1))
            child = np.random.default_rng(seed)
            drawn, mask, parameters = generator.draw(result, tissueMask, child)
            if not mask.any():
                continue
            result = drawn
            classIndex = generator.classIndex
            rank = _PRIORITY_RANK[classIndex]
            wins = mask & (ranks > rank)
            labels[wins] = classIndex
            ranks[wins] = rank
            recipes.append(
                SyntheticRecipe(
                    classIndex=classIndex,
                    generator=generator.name,
                    seed=seed,
                    parameters={key: float(value) for key, value in parameters.items()},
                    areaFraction=float(mask.mean()),
                )
            )
        return CompositionResult(result, labels, tuple(recipes))

    def _choose(self, rng: np.random.Generator) -> tuple[str, ...]:
        """Return the class names to draw, in physical application order."""
        if float(rng.random()) < self._policy.cleanFraction:
            return ()
        selectable = self._policy.selectable()
        if not selectable:
            return ()
        count = int(
            rng.integers(
                max(0, self._policy.minArtifacts), max(1, self._policy.maxArtifacts) + 1
            )
        )
        if count <= 0:
            return ()
        weights = np.asarray(
            [float(self._policy.weights.get(name, 0.0)) for name in selectable],
            dtype=np.float64,
        )
        weights = weights / weights.sum()
        count = min(count, len(selectable))
        picked = rng.choice(len(selectable), size=count, replace=False, p=weights)
        names = {selectable[int(index)] for index in picked}
        return tuple(
            name for stage in _APPLICATION_STAGES for name in stage if name in names
        )
