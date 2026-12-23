"""Class vocabulary and fixed identifiers for the frozen-section artifact model.

Purpose:
    Define the vocabulary this project's own artifact segmentation model answers
    in, and the provenance vocabulary that keeps its supervision honest.

    The class list is a strict superset of GrandQC's. That is deliberate and it
    is not deference: GrandQC's six artifact classes are the ones every published
    QC model agrees on, so a model that omitted them would be uncomparable, and a
    model that renamed them would be uncomparable for no reason. What is added is
    what a *frozen* section suffers and an FFPE model has no word for -- ice
    crystal vacuolation, tears, marking dye, fragmentation, chatter, compression,
    pooled blood and stain failure.

    Two departures from GrandQC's list are corrections rather than additions.
    Its ``dark spot and foreign object`` merges two things that fail differently
    -- a dense stain blob is not a hair -- so they are separate here. And its
    ``pen marker`` describes ink drawn on the glass, whereas this cohort's
    dominant colour defect is dye applied to the specimen itself, which rims the
    tissue rather than crossing it. That is ``markingDye``, measured on 155 of
    815 slides at over 1% of tissue area.

    Nothing here is trained from GrandQC. The vocabulary overlaps so the two can
    be compared; the weights, the supervision and the resolution do not.

    Index 0 is background so an all-zero map means "nothing seen", matching
    :mod:`frozenqc.artifact.constants`. ``IGNORE_INDEX`` is 255 rather than a class,
    because sparse annotation must be able to say "nobody looked here" and have
    the loss skip those pixels -- reading them as background is the commonest way
    a sparse-annotation project quietly trains itself to predict nothing.

Dependencies:
    Standard library only.
"""

from __future__ import annotations

from typing import Final

# --- Cache and output locations -------------------------------------------------

# Root sub-directory for everything this module owns, kept apart from the
# ``artifact`` stage so the two never collide in a cache listing.
ARTIFACTSEG_DIRNAME: Final[str] = "artifactseg"

# Sub-directories beneath it.
ANNOTATION_DIRNAME: Final[str] = "annotations"
TILE_DIRNAME: Final[str] = "tiles"
PREDICTION_DIRNAME: Final[str] = "predictions"
CLEAN_POOL_DIRNAME: Final[str] = "clean"

# --- Class vocabulary -----------------------------------------------------------

CLASS_BACKGROUND: Final[int] = 0
CLASS_TISSUE: Final[int] = 1
CLASS_FOLD: Final[int] = 2
CLASS_DARK_SPOT: Final[int] = 3
CLASS_FOREIGN_OBJECT: Final[int] = 4
CLASS_BUBBLE_EDGE: Final[int] = 5
CLASS_OUT_OF_FOCUS: Final[int] = 6
CLASS_ICE_CRYSTAL: Final[int] = 7
CLASS_TEAR: Final[int] = 8
CLASS_MARKING_DYE: Final[int] = 9
CLASS_FRAGMENTATION: Final[int] = 10
CLASS_CHATTER: Final[int] = 11
CLASS_COMPRESSION: Final[int] = 12
CLASS_BLOOD_POOLING: Final[int] = 13
CLASS_STAIN_DEFECT: Final[int] = 14

CLASS_NAMES: Final[tuple[str, ...]] = (
    "background",
    "tissue",
    "fold",
    "darkSpot",
    "foreignObject",
    "bubbleEdge",
    "outOfFocus",
    "iceCrystal",
    "tear",
    "markingDye",
    "fragmentation",
    "chatter",
    "compression",
    "bloodPooling",
    "stainDefect",
)

CLASS_COUNT: Final[int] = len(CLASS_NAMES)

# Pixels no annotator or generator has made a statement about. Excluded from the
# loss and from every metric. 255 rather than a class index so it can never be
# confused with one, and so ``uint8`` masks carry it without widening.
IGNORE_INDEX: Final[int] = 255

# Human-readable labels for reports, overlays and the annotation tool. Kept
# beside the vocabulary rather than in the presentation layer so one class cannot
# be renamed in a figure and not in a CSV.
CLASS_LABELS: Final[dict[str, str]] = {
    "background": "Background (glass)",
    "tissue": "Intact tissue",
    "fold": "Tissue fold or overlap",
    "darkSpot": "Dark spot / stain blob",
    "foreignObject": "Foreign object / debris",
    "bubbleEdge": "Air bubble or slide edge",
    "outOfFocus": "Out of focus",
    "iceCrystal": "Ice-crystal / freezing vacuolation",
    "tear": "Tear / tissue loss",
    "markingDye": "Specimen marking dye or ink",
    "fragmentation": "Tissue fragmentation",
    "chatter": "Chatter / knife marks",
    "compression": "Compression distortion",
    "bloodPooling": "Pooled blood / haemorrhage",
    "stainDefect": "Staining defect",
}

# Overlay colours, RGB. Chosen so that no two classes a reader must separate at a
# glance are adjacent in hue, and so the frozen-section additions read warm while
# the GrandQC-parity classes read cool -- the overlay itself then says which half
# of the vocabulary fired.
CLASS_COLOURS: Final[dict[str, tuple[int, int, int]]] = {
    "background": (245, 245, 245),
    "tissue": (60, 130, 110),
    "fold": (40, 90, 180),
    "darkSpot": (70, 70, 90),
    "foreignObject": (120, 90, 170),
    "bubbleEdge": (60, 170, 200),
    "outOfFocus": (150, 165, 175),
    "iceCrystal": (230, 120, 40),
    "tear": (200, 40, 60),
    "markingDye": (0, 150, 145),
    "fragmentation": (235, 175, 60),
    "chatter": (175, 95, 30),
    "compression": (140, 120, 80),
    "bloodPooling": (150, 25, 35),
    "stainDefect": (190, 110, 150),
}

# The classes that describe damage. Background and tissue do not: a region is
# damaged by what is wrong with it, and separately by having too little intact
# tissue left.
ARTIFACT_CLASSES: Final[tuple[int, ...]] = tuple(
    index for index in range(CLASS_COUNT) if index not in (CLASS_BACKGROUND, CLASS_TISSUE)
)

# The five classes GrandQC also has, under this project's names. A head-to-head
# comparison is only meaningful over these; the rest it cannot represent at all,
# which is a different statement from scoring zero on them.
GRANDQC_COMPARABLE_CLASSES: Final[tuple[int, ...]] = (
    CLASS_FOLD,
    CLASS_DARK_SPOT,
    CLASS_BUBBLE_EDGE,
    CLASS_OUT_OF_FOCUS,
    CLASS_MARKING_DYE,
)

# Classes with no counterpart in any published FFPE QC model. Reporting these
# beside a GrandQC number without this list would be a rhetorical trick.
FROZEN_SPECIFIC_CLASSES: Final[tuple[int, ...]] = (
    CLASS_ICE_CRYSTAL,
    CLASS_TEAR,
    CLASS_FRAGMENTATION,
    CLASS_CHATTER,
    CLASS_COMPRESSION,
)

# Which class wins where two artifacts overlap on one pixel.
#
# The segmentation is single-label -- a pixel gets one answer -- so an overlap
# has to be resolved, and resolving it by drawing order would make the label a
# function of the generator's shuffle. Ordered by how completely the defect
# destroys the information under it: an occluding pigment leaves nothing to
# read, missing tissue leaves nothing to read either but is at least visibly
# absent, and a distortion still leaves recoverable morphology. Earlier in this
# tuple wins.
#
# The same order governs a human annotation that overlaps another: the region
# drawn is kept whole, and the pixel is resolved here rather than by whichever
# polygon was drawn second.
LABEL_PRIORITY: Final[tuple[int, ...]] = (
    CLASS_MARKING_DYE,
    CLASS_DARK_SPOT,
    CLASS_FOREIGN_OBJECT,
    CLASS_BUBBLE_EDGE,
    CLASS_TEAR,
    CLASS_FRAGMENTATION,
    CLASS_FOLD,
    CLASS_BLOOD_POOLING,
    CLASS_ICE_CRYSTAL,
    CLASS_OUT_OF_FOCUS,
    CLASS_COMPRESSION,
    CLASS_CHATTER,
    CLASS_STAIN_DEFECT,
    CLASS_TISSUE,
    CLASS_BACKGROUND,
)

# Classes annotated as a *territory* rather than as an object. A reader asked to
# mark freezing damage outlines the moth-eaten field, not each vacuole; asked to
# mark a tear they trace the tear. Generators must produce whichever of the two
# the class is, or synthetic and human labels for the same slide will disagree
# by construction. Documented here because it is a property of the class, not of
# any one generator or annotator.
FIELD_CLASSES: Final[tuple[int, ...]] = (
    CLASS_ICE_CRYSTAL,
    CLASS_FRAGMENTATION,
    CLASS_CHATTER,
    CLASS_COMPRESSION,
    CLASS_OUT_OF_FOCUS,
    CLASS_STAIN_DEFECT,
)


# Classes that sit ABOVE the section rather than being a property of it. A hair
# crosses from tissue onto bare glass, a bubble spans both, and stain precipitate
# lands wherever it falls -- so these are the only classes whose extent may leave
# the tissue mask. Everything else is a statement about the section itself and
# cannot exist off it.
ABOVE_SECTION_CLASSES: Final[tuple[int, ...]] = (
    CLASS_DARK_SPOT,
    CLASS_FOREIGN_OBJECT,
    CLASS_BUBBLE_EDGE,
)


# --- Label provenance -----------------------------------------------------------

# Where a label came from. Carried per annotation region and per training tile,
# never inferred and never defaulted, because the entire scientific standing of a
# number depends on which of these produced the pixels behind it.
#
# Ordered strongest to weakest. A tile carries exactly one; where sources overlap
# on the same pixels the stronger wins and the weaker is discarded rather than
# blended, so no pixel is ever half-expert.
PROVENANCE_EXPERT: Final[str] = "expert"
PROVENANCE_REVIEWED: Final[str] = "reviewed"
PROVENANCE_ASSISTED: Final[str] = "assisted"
PROVENANCE_SYNTHETIC: Final[str] = "synthetic"
PROVENANCE_RULE: Final[str] = "rule"
PROVENANCE_MODEL: Final[str] = "model"

PROVENANCE_ORDER: Final[tuple[str, ...]] = (
    PROVENANCE_EXPERT,
    PROVENANCE_REVIEWED,
    PROVENANCE_ASSISTED,
    PROVENANCE_SYNTHETIC,
    PROVENANCE_RULE,
    PROVENANCE_MODEL,
)

PROVENANCE_DESCRIPTIONS: Final[dict[str, str]] = {
    PROVENANCE_EXPERT: (
        "Drawn or confirmed by a qualified pathologist. The only source that may "
        "be called ground truth without qualification."
    ),
    PROVENANCE_REVIEWED: (
        "Drawn or corrected by a human who is not a pathologist. Sound for the "
        "physical artifact classes, which are technical rather than diagnostic "
        "judgements; must be named as such in any report."
    ),
    PROVENANCE_ASSISTED: (
        "Proposed automatically and confirmed by an automated reading, not a "
        "person. Never ground truth. Usable for training and for hard-negative "
        "mining; never for a test set."
    ),
    PROVENANCE_SYNTHETIC: (
        "An artifact composited into clean tissue by this project. The mask is "
        "exact by construction -- the pixels are known because they were drawn -- "
        "but the artifact is simulated, so a model measured only here has been "
        "measured on simulations."
    ),
    PROVENANCE_RULE: (
        "The output of a deterministic image rule. A thresholded measurement, not "
        "an observation. Usable as a weak prior and as an annotation seed."
    ),
    PROVENANCE_MODEL: (
        "Another model's prediction. Pseudo-labels. Never a target for training "
        "this model and never a reference for evaluating it."
    ),
}

# Provenances that may supply a test-set pixel. Anything outside this set makes
# the evaluation a measure of agreement with its own teacher.
TEST_SET_PROVENANCES: Final[tuple[str, ...]] = (PROVENANCE_EXPERT, PROVENANCE_REVIEWED)

# --- Detector identity ----------------------------------------------------------

# Name this model answers to in ``artifact.method``, so it can be selected in
# place of the published reference without any other stage changing.
METHOD_FROZEN_SEG: Final[str] = "frozenseg"

# --- Multi-scale ladder ---------------------------------------------------------

# The resolutions the pipeline works at, coarse to fine, in microns per pixel.
#
# These are not round magnification numbers, they are chosen against the cohort's
# real pyramid. Level 1 is a factor of four on 1090 of 1097 slides and there is
# no intermediate level, so 2.0 um/px is an exact native read for the 86% of
# slides scanned at 20x and costs 10 s against 27 s for anything finer, which all
# forces a level-0 decode. Screening the whole slide at 2.0 and spending level-0
# reads only where the screen fires is where this model's speed comes from.
SCREEN_MPP: Final[float] = 2.0
CANDIDATE_MPP: Final[float] = 1.0
FINE_MPP: Final[float] = 0.5

LADDER_MPP: Final[tuple[float, float, float]] = (SCREEN_MPP, CANDIDATE_MPP, FINE_MPP)

LEVEL_SCREEN: Final[str] = "screen"
LEVEL_CANDIDATE: Final[str] = "candidate"
LEVEL_FINE: Final[str] = "fine"

LADDER_NAMES: Final[tuple[str, str, str]] = (LEVEL_SCREEN, LEVEL_CANDIDATE, LEVEL_FINE)


def classIndex(name: str) -> int:
    """Return the index of a class by name.

    Args:
        name: A member of :data:`CLASS_NAMES`.

    Returns:
        The class index.

    Raises:
        KeyError: If the name is not in the vocabulary. Raised rather than
            returning a default, because a typo that silently resolved to
            background would relabel an artifact as clean glass.
    """
    try:
        return CLASS_NAMES.index(name)
    except ValueError as error:
        raise KeyError(
            f"Unknown artifact class {name!r}; the vocabulary is {', '.join(CLASS_NAMES)}."
        ) from error


def strongestProvenance(provenances: tuple[str, ...]) -> str:
    """Return the strongest provenance in a set, by :data:`PROVENANCE_ORDER`.

    Args:
        provenances: The provenances contributing to one tile or region.

    Returns:
        The strongest present.

    Raises:
        ValueError: If ``provenances`` is empty or names an unknown provenance.
            A tile with no provenance is a bug, not a default.
    """
    if not provenances:
        raise ValueError("A labelled tile must carry at least one provenance.")
    unknown = set(provenances) - set(PROVENANCE_ORDER)
    if unknown:
        raise ValueError(
            f"Unknown label provenance(s): {', '.join(sorted(unknown))}. "
            f"Known: {', '.join(PROVENANCE_ORDER)}."
        )
    return min(provenances, key=PROVENANCE_ORDER.index)
