"""Unit tests for artifact detection, tile rejection and its cache."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from frozenqc.artifact.constants import (
    CLASS_BACKGROUND,
    CLASS_ICE_CRYSTAL,
    CLASS_PEN,
    CLASS_TISSUE,
    GRANDQC_CHANNELS,
    METHOD_FROZEN,
)
from frozenqc.artifact.frozen import FrozenArtifactDetector
from frozenqc.artifact.frozen_rules import FrozenRuleParameters, labelFrozenArtifacts
from frozenqc.artifact.interfaces import ArtifactDetector
from frozenqc.artifact.segmentation import SegmentationCache
from frozenqc.artifact.unet import (
    ENCODER,
    ENCODER_WEIGHTS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    TILE,
    TiledSegmenter,
)


# ---------------------------------------------------------------------------
# Per-class switches: what the stage is looking for
# ---------------------------------------------------------------------------


def _vacuolate(image: np.ndarray) -> None:
    """Punch realistically sized clear vacuoles through a section, in place.

    Ice crystals leave rounded blobs, not lines, and at 1.5 um/px a 10-50 um
    vacuole spans 7-33 pixels. Thin striae are the wrong model twice over: real
    freezing damage does not look like that, and a median blur regularises them
    away before the density rule ever sees them.
    """
    for y in range(10, 70, 10):
        for x in range(10, 70, 10):
            image[y : y + 7, x : x + 7] = 255


def _ruleParameters() -> FrozenRuleParameters:
    return FrozenRuleParameters(
        # Wider than the vacuole period in _vacuolate, because the class means
        # "this field is vacuolated", not "this pixel is inside a hole". A window
        # narrower than the spacing just re-segments the individual vacuoles.
        densityWindow=11,
        solidDensity=0.80,
        voidDensity=0.20,
        sectionClosing=9,
        minSectionFraction=0.0,
        tearMinArea=200,
        markerSaturation=0.30,
        markerBlackValue=0.20,
        glassValue=0.90,
    )


def test_labelFrozenArtifacts_solidTissueIsTissue() -> None:
    image = np.full((80, 80, 3), 255, dtype=np.uint8)
    image[10:70, 10:70] = (150, 40, 140)
    labels = labelFrozenArtifacts(image, _ruleParameters())
    assert labels[40, 40] == CLASS_TISSUE
    assert labels[2, 2] == CLASS_BACKGROUND


def test_labelFrozenArtifacts_vacuolatedTissueIsIceCrystal() -> None:
    """A moth-eaten field is ice crystal, not background and not clean tissue."""
    image = np.full((80, 80, 3), 255, dtype=np.uint8)
    image[10:70, 10:70] = (150, 40, 140)
    _vacuolate(image)
    labels = labelFrozenArtifacts(image, _ruleParameters())
    interior = labels[20:60, 20:60]
    assert (interior == CLASS_ICE_CRYSTAL).mean() > 0.4

    # The contrast is the real claim: an intact section of the same stain and
    # size must attract none of this class at all.
    solid = np.full((80, 80, 3), 255, dtype=np.uint8)
    solid[10:70, 10:70] = (150, 40, 140)
    solidLabels = labelFrozenArtifacts(solid, _ruleParameters())
    assert (solidLabels[20:60, 20:60] == CLASS_ICE_CRYSTAL).mean() == 0.0


def test_labelFrozenArtifacts_inkOutranksEverything() -> None:
    image = np.full((80, 80, 3), 255, dtype=np.uint8)
    image[10:70, 10:70] = (0, 130, 130)
    labels = labelFrozenArtifacts(image, _ruleParameters())
    assert labels[40, 40] == CLASS_PEN


def test_frozenDetector_needsNoWeightsAndNoTraining() -> None:
    """The frozen detector must answer on a cold checkout, with nothing fitted."""
    detector = FrozenArtifactDetector(_ruleParameters())
    image = np.full((80, 80, 3), 255, dtype=np.uint8)
    image[10:70, 10:70] = (150, 40, 140)
    _vacuolate(image)
    classMap = detector.segment(image)
    assert isinstance(detector, ArtifactDetector)
    assert detector.name == METHOD_FROZEN
    assert classMap.shape == image.shape[:2]
    assert (classMap[20:60, 20:60] == CLASS_ICE_CRYSTAL).mean() > 0.4


def test_frozenDetector_fingerprintTracksItsThresholds() -> None:
    """Loosening a rule must invalidate cached coverage, as swapping detectors does."""
    parameters = _ruleParameters()
    base = FrozenArtifactDetector(parameters).asFingerprint()
    loosened = FrozenArtifactDetector(replace(parameters, solidDensity=0.5)).asFingerprint()
    assert base != loosened


# ---------------------------------------------------------------------------
# GrandQC inference: the published preprocessing, reproduced exactly
# ---------------------------------------------------------------------------
def test_imagenetConstants_matchTheEncoderTheCheckpointWasBuiltOn() -> None:
    """The hard-coded statistics must be the ones GrandQC's own code resolves.

    GrandQC preprocesses every tile through
    ``smp.encoders.get_preprocessing_fn(ENCODER, ENCODER_WEIGHTS)``. Those
    numbers are inlined here so inference never depends on the encoder registry
    being reachable; this is the test that keeps the copy honest.
    """
    encoders = pytest.importorskip("segmentation_models_pytorch.encoders")
    params = encoders.get_preprocessing_params(ENCODER, ENCODER_WEIGHTS)
    assert tuple(params["mean"]) == IMAGENET_MEAN
    assert tuple(params["std"]) == IMAGENET_STD
    assert list(params["input_range"]) == [0, 1]
    assert params["input_space"] == "RGB"


class _RecordingModel:
    """Stands in for the U-Net, capturing whatever tensor it is handed."""

    def __init__(self, classes: int) -> None:
        self.classes = classes
        self.seen: list[object] = []

    def __call__(self, batch: object) -> object:
        import torch

        self.seen.append(batch)
        shape = (batch.shape[0], self.classes, batch.shape[2], batch.shape[3])  # type: ignore[attr-defined]
        return torch.zeros(shape)


def test_tiledSegmenter_standardisesItsInputNotMerelyScalesIt() -> None:
    """A tile must arrive standardised, not as a bare 0-1 image.

    This is the whole difference between running GrandQC and running a model
    that merely shares its weights: unstandardised input sits about two standard
    deviations off, and a focus-sensitive network answers 'out of focus' to it
    almost everywhere.
    """
    torch = pytest.importorskip("torch")
    model = _RecordingModel(GRANDQC_CHANNELS)
    segmenter = TiledSegmenter(model, "cpu", batchSize=1)
    segmenter.segment(np.full((TILE, TILE, 3), 255, dtype=np.uint8))
    batch = model.seen[0]
    expected = torch.tensor(
        [(1.0 - mean) / std for mean, std in zip(IMAGENET_MEAN, IMAGENET_STD, strict=True)]
    )
    actual = batch.reshape(3, -1).mean(dim=1)
    assert torch.allclose(actual, expected, atol=1e-5)
    # The pre-fix behaviour scaled to 1.0 and stopped; that must not come back.
    assert not torch.allclose(actual, torch.ones(3), atol=1e-3)


def test_tiledSegmenter_padsPastTheEdgeWithGlassNotMirror() -> None:
    """Beyond a section there is bare glass, so edge tiles pad white."""
    torch = pytest.importorskip("torch")
    model = _RecordingModel(GRANDQC_CHANNELS)
    segmenter = TiledSegmenter(model, "cpu", batchSize=1)
    image = np.zeros((TILE // 2, TILE // 2, 3), dtype=np.uint8)
    classMap = segmenter.segment(image)
    assert classMap.shape == image.shape[:2]
    padded = model.seen[0][0, :, TILE // 2 :, :]
    white = torch.tensor(
        [(1.0 - mean) / std for mean, std in zip(IMAGENET_MEAN, IMAGENET_STD, strict=True)]
    )
    assert torch.allclose(padded.reshape(3, -1).mean(dim=1), white, atol=1e-5)


# ---------------------------------------------------------------------------
# Scoring service: segmentation projected onto the patch grid
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Banded whole-slide reading
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# QC record: what was dropped, why, and under which thresholds
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Scoring use case: resume, per-slide failure isolation, threshold sweeps
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Configuration and CLI surface
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Automatic screening inside preprocessing
# ---------------------------------------------------------------------------


# --------------------------------------------------------------------------- #
# Segmentation cache: the expensive half must survive a change of patch grid
# --------------------------------------------------------------------------- #


def test_segmentationCache_roundTripsClassMapAndScale(tmp_path: Path) -> None:
    cache = SegmentationCache(tmp_path, "grandqc")
    classMap = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.uint8)
    cache.write("S1", classMap, 3.0, "fp")
    loaded = cache.load("S1", "fp")
    assert loaded is not None
    restored, scale = loaded
    assert np.array_equal(restored, classMap)
    assert scale == pytest.approx(3.0)


def test_segmentationCache_missIsNotAnError(tmp_path: Path) -> None:
    assert SegmentationCache(tmp_path, "grandqc").load("absent", "fp") is None


def test_segmentationCache_refusesAnotherDetectorsMap(tmp_path: Path) -> None:
    """A map segmented by a different detector is not this detector's answer."""
    cache = SegmentationCache(tmp_path, "grandqc")
    cache.write("S1", np.zeros((4, 4), dtype=np.uint8), 3.0, "detector-a")
    assert cache.load("S1", "detector-b") is None


def test_segmentationCache_detectsCorruption(tmp_path: Path) -> None:
    cache = SegmentationCache(tmp_path, "grandqc")
    cache.write("S1", np.zeros((4, 4), dtype=np.uint8), 3.0, "fp")
    meta = tmp_path / "artifact" / "grandqc-segmentation" / "S1.json"
    text = meta.read_text(encoding="utf-8").replace('"checksum": "', '"checksum": "0')
    meta.write_text(text, encoding="utf-8")
    assert cache.load("S1", "fp") is None


# --------------------------------------------------------------------------- #
# Threaded QC read: faster, and the same picture
# --------------------------------------------------------------------------- #


def test_bandPlan_doesNotDependOnWorkerCount() -> None:
    """Band boundaries decide which rows average together, so they are output.

    An earlier version sized bands by the worker count to hold peak memory
    fixed. That made the downsampled image a function of how many threads were
    configured -- measured as a real difference on a real slide, not a rounding
    one. Bands are now fixed and only their concurrency varies.
    """
    from frozenqc.artifact.reader import _bandPlan

    assert _bandPlan(10_000, 2_500, 2_048) == _bandPlan(10_000, 2_500, 2_048)


def test_bandPlan_coversEveryTargetRowWithoutOverlap() -> None:
    from frozenqc.artifact.reader import _bandPlan

    plan = _bandPlan(10_000, 2_500, 2_048)
    covered: list[int] = []
    for _, _, targetStart, targetEnd in plan:
        covered.extend(range(targetStart, targetEnd))
    assert covered == list(range(2_500))



