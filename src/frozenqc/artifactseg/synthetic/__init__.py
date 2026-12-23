"""Synthetic artifact generation for the frozen-section artifact model.

Purpose:
    Produce labelled training data by compositing physically-modelled artifacts
    into clean tissue taken from this project's own frozen slides. The masks are
    exact by construction -- the pixels are known because they were drawn -- so
    this is ground truth for the images it produces, and is recorded under the
    ``synthetic`` provenance to keep it distinct from an observation of a real
    artifact.

Dependencies:
    NumPy, OpenCV, and the artifactseg layer.
"""

from frozenqc.artifactseg.synthetic.base import SyntheticArtifact
from frozenqc.artifactseg.synthetic.compositor import (
    ArtifactCompositor,
    CompositionPolicy,
    CompositionResult,
)
from frozenqc.artifactseg.synthetic.registry import (
    DEFAULT_CLASS_WEIGHTS,
    availableGenerators,
    buildGenerators,
)

__all__ = [
    "DEFAULT_CLASS_WEIGHTS",
    "ArtifactCompositor",
    "CompositionPolicy",
    "CompositionResult",
    "SyntheticArtifact",
    "availableGenerators",
    "buildGenerators",
]
