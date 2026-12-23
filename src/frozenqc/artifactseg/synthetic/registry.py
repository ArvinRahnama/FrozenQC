"""Generator registration for the synthetic artifact engine.

Purpose:
    Be the one place a generator is registered, so adding an artifact class means
    writing a generator and adding one line here rather than editing the dataset
    builder, the compositor and the configuration schema.

    Also the one place the *default* class weights live. They are not uniform,
    and the reason is measured rather than assumed: this cohort's own artifact
    survey found freezing damage on 93% of slides and dark spots on nine, so a
    uniform draw would spend as much of the training set on the rarest class as
    on the defining one. The weights below are a compromise -- rare classes are
    over-represented relative to their true prevalence so they are learnable at
    all, but not so far that the model expects them.

Responsibilities:
    Construction and default weights. No image maths, no selection at draw time.

Dependencies:
    The artifactseg layer.
"""

from __future__ import annotations

from frozenqc.artifactseg.constants import CLASS_NAMES
from frozenqc.artifactseg.synthetic.base import SyntheticArtifact
from frozenqc.artifactseg.synthetic.freezing import (
    FragmentationGenerator,
    IceCrystalGenerator,
    TearGenerator,
)
from frozenqc.artifactseg.synthetic.mechanical import (
    ChatterGenerator,
    CompressionGenerator,
    FoldGenerator,
)
from frozenqc.artifactseg.synthetic.optical import BubbleEdgeGenerator, OutOfFocusGenerator
from frozenqc.artifactseg.synthetic.staining import (
    BloodPoolingGenerator,
    DarkSpotGenerator,
    ForeignObjectGenerator,
    MarkingDyeGenerator,
    StainDefectGenerator,
)

# Every generator class, keyed by the class name it produces. The two classes
# that are not defects -- background and tissue -- have no generator and never
# appear here.
_GENERATOR_TYPES = {
    "fold": FoldGenerator,
    "darkSpot": DarkSpotGenerator,
    "foreignObject": ForeignObjectGenerator,
    "bubbleEdge": BubbleEdgeGenerator,
    "outOfFocus": OutOfFocusGenerator,
    "iceCrystal": IceCrystalGenerator,
    "tear": TearGenerator,
    "markingDye": MarkingDyeGenerator,
    "fragmentation": FragmentationGenerator,
    "chatter": ChatterGenerator,
    "compression": CompressionGenerator,
    "bloodPooling": BloodPoolingGenerator,
    "stainDefect": StainDefectGenerator,
}

# Default relative selection weights.
#
# Freezing damage leads because it is what this cohort is made of and what the
# module exists to detect. Tears, folds and dye follow: all three are common here
# and all three are what a reader would actually act on. The optical and
# mechanical subtleties trail, not because they matter less but because they are
# harder to simulate convincingly, and over-representing a weak simulation
# teaches the weakness. Chatter and compression are the two weakest simulations
# in the set and are weighted accordingly; if the pilot shows the model learns
# them from synthetic data alone, that is a result worth reporting rather than
# something to assume.
DEFAULT_CLASS_WEIGHTS: dict[str, float] = {
    "iceCrystal": 3.0,
    "tear": 2.0,
    "fold": 2.0,
    "markingDye": 1.8,
    "outOfFocus": 1.5,
    "fragmentation": 1.2,
    "bloodPooling": 1.0,
    "darkSpot": 1.0,
    "foreignObject": 1.0,
    "bubbleEdge": 1.0,
    "stainDefect": 0.8,
    "compression": 0.6,
    "chatter": 0.6,
}


def availableGenerators() -> tuple[str, ...]:
    """Return the class names a generator exists for, in vocabulary order."""
    return tuple(name for name in CLASS_NAMES if name in _GENERATOR_TYPES)


def buildGenerators(
    mpp: float, classes: tuple[str, ...] | None = None
) -> dict[str, SyntheticArtifact]:
    """Construct the generators for a given working resolution.

    Args:
        mpp: Microns per pixel the tiles will be at. Every generator specifies
            its geometry physically, so the same call at a different resolution
            produces the same damage at the right scale.
        classes: Optional subset of class names to build. ``None`` builds all.

    Returns:
        Generators keyed by class name.

    Raises:
        KeyError: If a requested class has no generator. Raised rather than
            skipped, because silently omitting a class would produce a training
            set that is missing one and a report that claims it is present.
    """
    wanted = availableGenerators() if classes is None else classes
    unknown = set(wanted) - set(_GENERATOR_TYPES)
    if unknown:
        raise KeyError(
            f"No synthetic generator for {', '.join(sorted(unknown))}. "
            f"Available: {', '.join(availableGenerators())}."
        )
    return {name: _GENERATOR_TYPES[name](mpp) for name in wanted}
