"""The pipeline face of the frozen-section artifact model.

Purpose:
    Present this model through the existing
    :class:`frozenqc.artifact.interfaces.ArtifactDetector` protocol, so it can be
    selected in place of the published reference with no change to preprocessing,
    screening, caching, thresholding or the console.

    Two things have to be reconciled, and both are losses that are stated rather
    than hidden.

    **The vocabulary shrinks.** The pipeline speaks nine classes; this model
    speaks fifteen. Eight map exactly and one merges (foreign objects join dark
    spots, as they are merged in the published vocabulary). The remaining four --
    chatter, compression, pooled blood and staining defects -- have no counterpart
    at all, and are reported as ``tissue`` because the receiving vocabulary has no
    word for them. That means **a pipeline using the nine-class vocabulary cannot
    reject a tile for those four**, however confidently this model saw them. The
    mapping is logged once at construction so the loss is on the record, and the
    standalone :mod:`frozenqc.artifactseg.inference` path keeps all fifteen.

    **The ladder does not apply.** The protocol hands the detector one image,
    already read at ``inputMpp``, so there is no opportunity to screen cheaply and
    refine selectively -- the caller has already paid for the read. The adapter
    therefore runs single-scale at ``candidateMpp``. That is still finer than the
    1.5 um/px the published reference works at, and it costs the same, because
    every resolution below 2.0 um/px forces the same level-0 decode. The ladder's
    saving is available only through ``predictSlide``, which owns its own reads.

Responsibilities:
    Protocol conformance, vocabulary mapping and checkpoint loading. No
    segmentation maths of its own.

Dependencies:
    torch (imported lazily), NumPy, and the artifact/artifactseg layers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import numpy as np

from frozenqc.artifact import constants as pipeline
from frozenqc.artifactseg.constants import (
    CLASS_BLOOD_POOLING,
    CLASS_CHATTER,
    CLASS_COMPRESSION,
    CLASS_COUNT,
    CLASS_NAMES,
    CLASS_STAIN_DEFECT,
    METHOD_FROZEN_SEG,
)
from frozenqc.artifactseg.inference import InferenceSettings, SlideArtifactSegmenter
from frozenqc.core.exceptions import ArtifactError
from frozenqc.utils.logging import getLogger

_logger = getLogger(__name__)

# This model's fifteen labels onto the pipeline's nine, by index.
#
# The four that resolve to `tissue` do so because the receiving vocabulary has no
# class for them, NOT because they are harmless. Fragmentation resolves to `tear`
# because both are the section coming apart and `tear` is the nearest true
# statement available; marking dye resolves to `pen` because both are applied
# pigment, though one is on the specimen and the other on the glass.
_TO_PIPELINE: Final[tuple[int, ...]] = (
    pipeline.CLASS_BACKGROUND,  # background
    pipeline.CLASS_TISSUE,  # tissue
    pipeline.CLASS_FOLD,  # fold
    pipeline.CLASS_DARK_SPOT,  # darkSpot
    pipeline.CLASS_DARK_SPOT,  # foreignObject -> merged, as in the published set
    pipeline.CLASS_BUBBLE_EDGE,  # bubbleEdge
    pipeline.CLASS_OUT_OF_FOCUS,  # outOfFocus
    pipeline.CLASS_ICE_CRYSTAL,  # iceCrystal
    pipeline.CLASS_TEAR,  # tear
    pipeline.CLASS_PEN,  # markingDye -> pen
    pipeline.CLASS_TEAR,  # fragmentation -> tear
    pipeline.CLASS_TISSUE,  # chatter        -- no counterpart
    pipeline.CLASS_TISSUE,  # compression    -- no counterpart
    pipeline.CLASS_TISSUE,  # bloodPooling   -- no counterpart
    pipeline.CLASS_TISSUE,  # stainDefect    -- no counterpart
)

# The classes lost in the mapping, named so the warning can list them.
_UNREPRESENTABLE: Final[tuple[int, ...]] = (
    CLASS_CHATTER,
    CLASS_COMPRESSION,
    CLASS_BLOOD_POOLING,
    CLASS_STAIN_DEFECT,
)


class FrozenSegDetector:
    """Segments artifacts with this project's own model, for the pipeline."""

    def __init__(
        self,
        checkpointPath: Path,
        architecture: str,
        device: str,
        settings: InferenceSettings,
    ) -> None:
        """Load the detector.

        Args:
            checkpointPath: A checkpoint written by ``frozenqc artifactseg train``.
            architecture: The architecture the checkpoint was fitted with.
            device: Torch device string.
            settings: Inference geometry. Only ``candidateMpp``, ``tileSize``,
                ``overlap`` and ``batchSize`` are used on this path; the ladder
                does not apply.

        Raises:
            ArtifactError: If the checkpoint is missing, unreadable, or was
                fitted with a different architecture. All three are refused
                rather than worked around: a state dictionary loaded loosely into
                the wrong architecture produces a model that runs and is wrong.
        """
        import torch

        from frozenqc.artifactseg.architectures import buildModel

        if not checkpointPath.is_file():
            raise ArtifactError(
                f"No artifact-segmentation checkpoint at {checkpointPath}. Train one with "
                "'frozenqc artifactseg train', or set artifactSeg.checkpoint to an existing file."
            )
        payload = torch.load(checkpointPath, map_location="cpu", weights_only=False)
        state = payload.get("model", payload)
        model = buildModel(architecture, classes=CLASS_COUNT, pretrained=False)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise ArtifactError(
                f"The checkpoint at {checkpointPath} does not fit architecture "
                f"{architecture!r}: {len(missing)} missing and {len(unexpected)} unexpected "
                "tensors. It was almost certainly fitted with a different architecture; "
                "set artifactSeg.architecture to the one recorded in its run.json."
            )
        self._model = model.eval().to(device)
        self._checkpointPath = checkpointPath
        self._architecture = architecture
        self._settings = settings
        self._lookup = np.asarray(_TO_PIPELINE, dtype=np.uint8)
        self._segmenter = SlideArtifactSegmenter(self._model, device, settings)
        _logger.info(
            "Frozen-section segmentation detector ready on %s (%s, %s).",
            device,
            architecture,
            checkpointPath.name,
        )
        _logger.warning(
            "The pipeline vocabulary has no class for %s, so this detector reports them "
            "as tissue on this path and no tile can be rejected for them. All fifteen "
            "classes are preserved by 'frozenqc artifactseg predict'.",
            ", ".join(CLASS_NAMES[index] for index in _UNREPRESENTABLE),
        )

    @property
    def name(self) -> str:
        """Return the canonical method name."""
        return METHOD_FROZEN_SEG

    @property
    def model(self) -> object:
        """Return the loaded network, in eval mode on its device.

        Public so a caller that needs the forward pass without this adapter's
        vocabulary collapse -- the unified pipeline's ice-crystal path -- does
        not reach into a private attribute to get it.
        """
        return self._model

    @property
    def inputMpp(self) -> float:
        """Return the resolution this detector expects its input at."""
        return self._settings.candidateMpp

    def asFingerprint(self) -> dict[str, object]:
        """Return the detector's identity and parameters for cache fingerprinting.

        The checkpoint's *name* is not enough on its own -- two runs both write
        ``best.pt`` -- so the run directory is included, which carries the
        experiment fingerprint.
        """
        return {
            "method": METHOD_FROZEN_SEG,
            "architecture": self._architecture,
            "inputMpp": self._settings.candidateMpp,
            "tile": self._settings.tileSize,
            "overlap": self._settings.overlap,
            "checkpoint": f"{self._checkpointPath.parent.name}/{self._checkpointPath.name}",
        }

    def segment(self, image: np.ndarray) -> np.ndarray:
        """Return a per-pixel class map in the pipeline's vocabulary.

        Args:
            image: An ``(H, W, 3)`` ``uint8`` RGB image at :attr:`inputMpp`.

        Returns:
            An ``(H, W)`` ``uint8`` map of pipeline class indices.

        Raises:
            ArtifactError: If the image is not three-channel.
        """
        if image.ndim != 3 or image.shape[2] != 3:
            raise ArtifactError(f"Expected an (H, W, 3) RGB image, got shape {image.shape}.")
        classes, _ = self._segmenter.segmentImage(image)
        return self._lookup[classes]

    def segmentDetailed(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the full fifteen-class map and its confidence.

        The same forward pass as :meth:`segment`, without the vocabulary
        collapse. Offered so a caller that wants the model's actual answer -- the
        reporting and comparison paths -- does not have to reconstruct it from
        the mapped one, which is impossible.
        """
        return self._segmenter.segmentImage(image)


def pipelineMapping() -> dict[str, str]:
    """Return the class mapping as names, for the report and the console."""
    return {
        CLASS_NAMES[index]: pipeline.CLASS_NAMES[target]
        for index, target in enumerate(_TO_PIPELINE)
    }


def unrepresentableClasses() -> tuple[str, ...]:
    """Return the classes the pipeline vocabulary cannot express."""
    return tuple(CLASS_NAMES[index] for index in _UNREPRESENTABLE)
