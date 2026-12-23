"""This project's own frozen-section artifact segmentation model.

Purpose:
    Detect, classify and localise the defects a frozen section suffers, at
    pixel level, over a whole slide, in a 15-label vocabulary that is a strict
    superset of the published quality-control classes.

    Nothing here is initialised from, distilled from, or evaluated against
    another quality-control model. The vocabulary deliberately overlaps GrandQC's
    so the two can be compared; the weights, the supervision and the working
    resolution do not.

    A finished model is exported to a portable bundle under
    ``cache/foundation_models/frozenseg/``, beside the foundation models and
    loadable the same way -- by name, offline, carrying its own geometry, metrics
    and label provenance (:mod:`frozenqc.artifactseg.export`).

    Supervision comes from two sources, never silently mixed. Synthetic artifacts
    composited into clean tissue from this cohort's own slides give exact masks
    by construction and are the training backbone. Human-drawn or human-reviewed
    regions carry an explicit provenance and are the only source a test set may
    use. Every tile records which it came from.

Dependencies:
    NumPy, OpenCV, torch and segmentation-models-pytorch (the last two lazily),
    and the config/core/preprocessing/training/utils/wsi layers.
"""

from frozenqc.artifactseg.constants import (
    ARTIFACT_CLASSES,
    CLASS_COUNT,
    CLASS_NAMES,
    FROZEN_SPECIFIC_CLASSES,
    GRANDQC_COMPARABLE_CLASSES,
    IGNORE_INDEX,
    METHOD_FROZEN_SEG,
    PROVENANCE_ORDER,
)
from frozenqc.artifactseg.export import (
    ModelBundle,
    bundlePath,
    listBundles,
    loadExportedModel,
    readBundle,
)
from frozenqc.artifactseg.models import (
    AnnotationRegion,
    ArtifactRegionRecord,
    ClassBurden,
    ClassMetrics,
    SegmentationReport,
    SlideAnnotations,
    SlideArtifactStatistics,
    SlidePrediction,
    TileSample,
)

__all__ = [
    "ARTIFACT_CLASSES",
    "CLASS_COUNT",
    "CLASS_NAMES",
    "FROZEN_SPECIFIC_CLASSES",
    "GRANDQC_COMPARABLE_CLASSES",
    "IGNORE_INDEX",
    "METHOD_FROZEN_SEG",
    "PROVENANCE_ORDER",
    "AnnotationRegion",
    "ArtifactRegionRecord",
    "ClassBurden",
    "ClassMetrics",
    "ModelBundle",
    "SegmentationReport",
    "SlideAnnotations",
    "SlideArtifactStatistics",
    "SlidePrediction",
    "TileSample",
    "bundlePath",
    "listBundles",
    "loadExportedModel",
    "readBundle",
]
