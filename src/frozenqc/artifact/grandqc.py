"""GrandQC artifact-segmentation backend.

Purpose:
    Run the published GrandQC U-Net exactly as its authors do, and map its class
    vocabulary onto this project's. GrandQC is the validated reference (Weng et
    al., Nature Communications 2024; tissue Dice 0.957, artifact-free tissue
    0.919-0.938) and is used here as published: the released checkpoint, its own
    seven classes, its own input resolution and its own normalisation. Nothing
    is fitted, fine-tuned or distilled -- the value of a validated model is that
    its numbers transfer, and a model retrained on this cohort's guesses is no
    longer the model those numbers describe.

    It runs at 1.5 um/px, and that costs real time for a reason worth recording,
    because two cheaper routes were tried and both are wrong.

    The MPP2 variant would have let every slide be read straight off a native
    pyramid level -- 2.0 um/px is exactly level 1 for a 20x slide here -- but on
    frozen sections it labels far more of a slide out-of-focus than MPP1.5 does
    on the same image. Feeding the MPP1.5 model a level-1 read upsampled to
    1.5 um/px fails the same way: the model is genuinely focus-sensitive, so
    interpolated pixels read to it as blur, which is exactly what it is trained
    to notice.

    So the input must be a true downsample from a finer level, which for a 20x
    slide means decoding level 0. That is 35 to 101 seconds a slide rather than
    4 to 15, and it is not optional -- the cheap versions do not measure the
    same thing.

    What it cannot do matters as much as what it can. GrandQC was trained on
    FFPE diagnostic slides and has no class for ice-crystal artifact or for
    tears, precisely the defects a frozen section suffers. Against this cohort
    it maps such damage onto whichever of its classes looks nearest, usually
    ``darkSpot``. That gap is why :mod:`frozenqc.artifact.frozen` exists.

Responsibilities:
    Weight resolution and class-vocabulary mapping. Model construction, input
    standardisation and tiled inference belong to :mod:`frozenqc.artifact.unet`.

Dependencies:
    Standard library, NumPy, and the core/artifact layers.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from frozenqc.artifact.constants import (
    GRANDQC_CHANNELS,
    GRANDQC_TO_PROJECT,
    METHOD_GRANDQC,
)
from frozenqc.artifact.unet import ENCODER, TILE, TiledSegmenter, buildUnet
from frozenqc.artifact.weights import ensureGrandQcWeights
from frozenqc.utils.logging import getLogger

_logger = getLogger(__name__)

# The resolution the MPP1.5 checkpoint was trained at. Reading a slide at any
# other resolution and resampling to this one measures something else.
_MODEL_MPP = 1.5

# GrandQC's own background channel (BACK_CLASS in the reference main.py), which
# a tile the caller chose not to run reads as.
_BACKGROUND_CHANNEL = 7


class GrandQcDetector:
    """Segments artifacts with the published GrandQC U-Net, as published."""

    def __init__(self, cacheDir: Path, device: str, batchSize: int, offline: bool = False) -> None:
        """Load the detector.

        Args:
            cacheDir: Root cache directory holding (or receiving) the weights.
            device: Torch device string the model runs on.
            batchSize: Tiles per forward pass.
            offline: Forbid downloading the weights.

        Raises:
            ArtifactError: If the weights cannot be obtained or do not fit the
                expected architecture.
        """
        self._weightsPath = ensureGrandQcWeights(cacheDir, offline)
        model = buildUnet(GRANDQC_CHANNELS, self._weightsPath, device)
        self._segmenter = TiledSegmenter(model, device, batchSize)
        self._lookup = np.asarray(GRANDQC_TO_PROJECT, dtype=np.uint8)
        _logger.info("GrandQC detector ready on %s (%s).", device, self._weightsPath.name)

    @property
    def name(self) -> str:
        """Return the canonical method name."""
        return METHOD_GRANDQC

    @property
    def inputMpp(self) -> float:
        """Return the resolution this GrandQC variant expects."""
        return _MODEL_MPP

    def asFingerprint(self) -> dict[str, object]:
        """Return the detector's identity and parameters for cache fingerprinting."""
        return {
            "method": METHOD_GRANDQC,
            "encoder": ENCODER,
            "inputMpp": _MODEL_MPP,
            "tile": TILE,
            "weights": self._weightsPath.name,
        }

    @property
    def weightsPath(self) -> Path:
        """Return the converted checkpoint the detector loaded."""
        return self._weightsPath

    @property
    def tilesForwarded(self) -> int:
        """Return how many tiles have been pushed through the network."""
        return int(self._segmenter.tilesForwarded)

    def segmentRaw(
        self, image: np.ndarray, includeTile: Callable[[int, int], bool] | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return GrandQC's own channel ids and its winning probability.

        No vocabulary mapping: the unified pipeline maps channels itself, from
        the mapping file, and needs channel 7 (background) and channel 0 kept
        apart from each other for the record even though neither is a finding.

        Args:
            image: An ``(H, W, 3)`` ``uint8`` RGB image at 1.5 um/px.
            includeTile: Optional ``(x, y) -> bool`` over tile origins; a tile it
                rejects is not run and reads as GrandQC's Background. The
                reference implementation skips near-empty tiles the same way.
        """
        return self._segmenter.segmentWithConfidence(image, includeTile, _BACKGROUND_CHANNEL)

    def segment(self, image: np.ndarray) -> np.ndarray:
        """Return a per-pixel class map in this project's vocabulary.

        GrandQC answers in its own eight channels; the lookup renames them onto
        this project's indices without merging or reordering any artifact class,
        so what is cached is the model's own verdict under a shared name.
        """
        return self._lookup[self._segmenter.segment(image)]
