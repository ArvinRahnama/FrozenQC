"""Analysis resolution: the screen map and its upsample must agree.

Purpose:
    Pin the equivalence that lets the ladder stop at ``screenMpp`` when no fine
    pass will run. If these ever disagree, the optimisation is silently changing
    every number the module reports and must be reverted, not debugged.

Responsibilities:
    Assert that region extraction and slide statistics are invariant to an exact
    integer nearest-neighbour upsample of the class map, and that the physical
    minimum-area threshold rescales with the resolution it is applied at.

Dependencies:
    numpy, cv2, and the pure geometry in :mod:`frozenqc.artifactseg.regions`.
"""

from __future__ import annotations

import cv2
import numpy as np

from frozenqc.artifactseg.constants import (
    CLASS_ICE_CRYSTAL,
    CLASS_MARKING_DYE,
    CLASS_TEAR,
    CLASS_TISSUE,
)
from frozenqc.artifactseg.regions import (
    computeStatistics,
    extractRegions,
    removeSmallComponents,
)

# The real setting, so the test exercises the threshold the cohort was run with.
_MIN_REGION_MICRONS2 = 400.0
_SCREEN_MPP = 2.0
_CANDIDATE_MPP = 1.0


def _classMap() -> np.ndarray:
    """A map with regions spanning the small-component threshold in both directions."""
    classMap = np.full((320, 480), CLASS_TISSUE, dtype=np.uint8)
    classMap[40:120, 60:200] = CLASS_MARKING_DYE
    classMap[150:170, 300:330] = CLASS_TEAR
    classMap[200:206, 100:106] = CLASS_ICE_CRYSTAL      # small, near the threshold
    classMap[250:252, 400:402] = CLASS_TEAR             # smaller, should be dropped
    classMap[60:70, 380:460] = CLASS_ICE_CRYSTAL
    return classMap


def _analyse(classMap: np.ndarray, confidence: np.ndarray, tissue: np.ndarray, mpp: float,
             scale: float):
    """Run the production analysis chain at one resolution."""
    minAreaPixels = int(round(_MIN_REGION_MICRONS2 / (mpp * mpp)))
    cleaned, _ = removeSmallComponents(classMap, minAreaPixels)
    regions = extractRegions(
        slideId="S1",
        classMap=cleaned,
        confidence=confidence,
        outputMpp=mpp,
        scale=scale,
        nativeMpp=0.5,
    )
    record = computeStatistics(
        slideId="S1",
        patientId="P1",
        classMap=cleaned,
        confidence=confidence,
        tissue=tissue,
        outputMpp=mpp,
        scale=scale,
        nativeMpp=0.5,
        laddersRun=("screen",),
        confidenceFloor=0.5,
        seconds=0.0,
        regions=regions,
    )
    return regions, record


def _upsample(array: np.ndarray, factor: int = 2) -> np.ndarray:
    """Return the exact nearest-neighbour upsample the ladder used to build."""
    return cv2.resize(
        array,
        (array.shape[1] * factor, array.shape[0] * factor),
        interpolation=cv2.INTER_NEAREST,
    )


def test_statisticsAreInvariantToTheNearestNeighbourUpsample() -> None:
    # Verified on the cohort before the ladder was changed: TCGA-02-0003-01A-01-BS1
    # gave 11662 regions and every burden equal to four decimal places at both
    # 1.0 and 2.0 um/px, for 290 s against 47.2 s.
    screen = _classMap()
    screenConfidence = np.full(screen.shape, 200, dtype=np.uint8)
    screenTissue = np.ones(screen.shape, dtype=bool)
    scale = 4.0

    coarse, coarseRecord = _analyse(
        screen, screenConfidence, screenTissue, _SCREEN_MPP, scale
    )
    fine, fineRecord = _analyse(
        _upsample(screen),
        _upsample(screenConfidence),
        _upsample(screenTissue.astype(np.uint8)).astype(bool),
        _CANDIDATE_MPP,
        scale / 2,
    )

    assert len(coarse) == len(fine)
    assert coarseRecord.tissueAreaMicrons2 == fineRecord.tissueAreaMicrons2

    byClass = lambda burdens: {b.className: b for b in burdens}
    coarseBurdens, fineBurdens = byClass(coarseRecord.burdens), byClass(fineRecord.burdens)
    assert set(coarseBurdens) == set(fineBurdens)
    for name, burden in coarseBurdens.items():
        other = fineBurdens[name]
        assert burden.regionCount == other.regionCount, name
        assert burden.areaMicrons2 == other.areaMicrons2, name


def test_theSmallComponentThresholdIsPhysicalNotPixelCounted() -> None:
    # The invariance above holds only because minAreaPixels is derived from
    # outputMpp. Pinned separately: a pixel-count threshold would silently keep
    # four times as much area at the finer resolution.
    screen = _classMap()
    coarsePixels = int(round(_MIN_REGION_MICRONS2 / (_SCREEN_MPP * _SCREEN_MPP)))
    finePixels = int(round(_MIN_REGION_MICRONS2 / (_CANDIDATE_MPP * _CANDIDATE_MPP)))
    assert finePixels == coarsePixels * 4

    coarseCleaned, coarseRemoved = removeSmallComponents(screen, coarsePixels)
    fineCleaned, fineRemoved = removeSmallComponents(_upsample(screen), finePixels)

    assert coarseRemoved == fineRemoved
    # Same decisions, so upsampling the coarse answer reproduces the fine one.
    assert np.array_equal(_upsample(coarseCleaned), fineCleaned)
