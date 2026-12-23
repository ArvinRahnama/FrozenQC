"""Constants for the artifact-rejection layer.

Purpose:
    Hold the class vocabulary every artifact detector reports against, plus the
    fixed identifiers of the stage. Tunable thresholds live in ``config.yaml``
    under ``artifact``; only intrinsic, non-tunable identifiers live here.

    The vocabulary is this project's, not any one model's. GrandQC supplies six
    of the classes and has no notion of the last two, which are the defects a
    frozen section actually suffers from: ice-crystal vacuolation from the
    freezing itself, and tears where the section broke on the microtome. A
    backend that cannot see a class reports zero for it rather than omitting it,
    so the cached arrays stay one shape for every method.

Dependencies:
    Standard library only.
"""

from __future__ import annotations

from typing import Final

# Sub-directory of the cache holding per-slide artifact scores, isolated per
# detection method so different detectors never collide.
ARTIFACT_DIRNAME: Final[str] = "artifact"

# Sub-directory of the cache holding downloaded/converted detector weights.
QC_MODEL_DIRNAME: Final[str] = "qc_models"

# Class indices. Index 0 is background so an all-zero row means "nothing seen".
CLASS_BACKGROUND: Final[int] = 0
CLASS_TISSUE: Final[int] = 1
CLASS_FOLD: Final[int] = 2
CLASS_DARK_SPOT: Final[int] = 3
CLASS_PEN: Final[int] = 4
CLASS_BUBBLE_EDGE: Final[int] = 5
CLASS_OUT_OF_FOCUS: Final[int] = 6
CLASS_ICE_CRYSTAL: Final[int] = 7
CLASS_TEAR: Final[int] = 8

CLASS_NAMES: Final[tuple[str, ...]] = (
    "background",
    "tissue",
    "fold",
    "darkSpot",
    "pen",
    "bubbleEdge",
    "outOfFocus",
    "iceCrystal",
    "tear",
)

CLASS_COUNT: Final[int] = len(CLASS_NAMES)

# The classes that disqualify a patch. Background and tissue do not: a patch is
# rejected for what is wrong with it, and separately for having too little clean
# tissue left (artifact.minTissueFraction).
ARTIFACT_CLASSES: Final[tuple[int, ...]] = (
    CLASS_FOLD,
    CLASS_DARK_SPOT,
    CLASS_PEN,
    CLASS_BUBBLE_EDGE,
    CLASS_OUT_OF_FOCUS,
    CLASS_ICE_CRYSTAL,
    CLASS_TEAR,
)

# Reason recorded when a patch is rejected for insufficient clean tissue rather
# than for one specific artifact exceeding its threshold.
REASON_INSUFFICIENT_TISSUE: Final[str] = "insufficientTissue"
REASON_KEPT: Final[str] = "kept"

# Supported detection methods (selected via ``artifact.method``). Neither is
# trained by this project: ``grandqc`` runs a published checkpoint as published,
# ``frozen`` is a deterministic rule.
METHOD_GRANDQC: Final[str] = "grandqc"
METHOD_FROZEN: Final[str] = "frozen"

# This project's own trained frozen-section segmentation model. Unlike the two
# above it IS fitted here, so it does not answer on a cold checkout: it needs a
# checkpoint from ``frozenqc artifactseg train``, and says so rather than falling
# back to something else.
METHOD_FROZEN_SEG: Final[str] = "frozenseg"

# GrandQC for its own findings and the frozen-section model for ice crystal
# only, merged into one tissue-gated map (frozenqc.artifactunified). Serves a slide
# from a finished `frozenqc artifact unified` run when there is one. Never produces
# `tear`: no source is validated for it. `outOfFocus` is switched off in the
# shipped source mapping (configs/artifact_source_mapping.yaml).
METHOD_UNIFIED: Final[str] = "unified"

# Ordered with the default first, so a menu offering the choice opens on it.
SUPPORTED_METHODS: Final[tuple[str, ...]] = (
    METHOD_GRANDQC,
    METHOD_FROZEN,
    METHOD_FROZEN_SEG,
    METHOD_UNIFIED,
)

# GrandQC is the default: it is the validated reference, it covers six of the
# seven artifact classes, and it needs nothing from the user but the download.
DEFAULT_METHOD: Final[str] = METHOD_GRANDQC

# Where the rejection thresholds are applied (selected via ``artifact.rejectAt``).
# Rejecting during preprocessing means damaged tiles are never embedded; deferring
# to bag construction means one embedding pass serves any number of thresholds.
REJECT_AT_PREPROCESS: Final[str] = "preprocess"
REJECT_AT_BAG: Final[str] = "bag"

SUPPORTED_REJECT_AT: Final[tuple[str, ...]] = (REJECT_AT_PREPROCESS, REJECT_AT_BAG)

# GrandQC emits eight channels; these are its class ids in its own vocabulary,
# mapped onto ours. Its channel 0 is unused and its 7 is background.
GRANDQC_CHANNELS: Final[int] = 8
GRANDQC_TO_PROJECT: Final[tuple[int, ...]] = (
    CLASS_BACKGROUND,  # 0 unused
    CLASS_TISSUE,  # 1 tissue
    CLASS_FOLD,  # 2 tissue folds
    CLASS_DARK_SPOT,  # 3 dark spots & foreign objects
    CLASS_PEN,  # 4 pen markings
    CLASS_BUBBLE_EDGE,  # 5 air bubbles & slide edges
    CLASS_OUT_OF_FOCUS,  # 6 out-of-focus
    CLASS_BACKGROUND,  # 7 background
)
