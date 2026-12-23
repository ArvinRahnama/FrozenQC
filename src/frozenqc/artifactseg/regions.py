"""Turning a class map into addressable regions and slide statistics.

Purpose:
    Extract the connected artifact regions a reader can navigate to, and compute
    the burden figures the downstream pipeline consumes.

    **Post-processing is applied to a copy and the original is kept.** Removing
    small components is a judgement -- some of them are speckle and some are the
    small tears the model was built to find -- so the rule has to be auditable
    against what it removed. The threshold is specified in square *microns*, not
    pixels, so it means the same thing whether a slide was scanned at 20x or 40x
    and whether the map came from the screen level or the fine level. In pixels
    it would silently mean four times as much tissue on a 40x slide.

    **Region masks are run-length encoded.** A heavily damaged slide carries
    thousands of regions, and a dense boolean mask for each would dominate the
    output; the encoding is over the region's own bounding box, so a long thin
    tear costs almost nothing.

    **Every class appears in the statistics, including the ones at zero.** An
    absent key and a zero value read identically to a program and mean completely
    different things to a reader: "this class did not fire" versus "this class
    was not looked for".

Responsibilities:
    Component extraction, encoding and aggregation. No model, no I/O, no drawing.

Dependencies:
    NumPy, OpenCV, and the artifactseg layer.
"""

from __future__ import annotations

import cv2
import numpy as np

from frozenqc.artifactseg.constants import ARTIFACT_CLASSES, CLASS_BACKGROUND, CLASS_NAMES
from frozenqc.artifactseg.models import (
    ArtifactRegionRecord,
    ClassBurden,
    SlideArtifactStatistics,
)


def encodeRle(mask: np.ndarray) -> tuple[int, ...]:
    """Return a run-length encoding of a boolean mask, row-major.

    The encoding is a flat sequence of run lengths starting with a run of
    ``False``, which is the compact convention and needs no per-run value.
    """
    flat = np.asarray(mask, dtype=bool).ravel()
    if flat.size == 0:
        return ()
    changes = np.flatnonzero(np.diff(flat)) + 1
    boundaries = np.concatenate(([0], changes, [flat.size]))
    runs = np.diff(boundaries)
    if flat[0]:
        # The convention starts with a False run, so a mask beginning True gets
        # an explicit zero-length one rather than inverting the whole sequence.
        return (0, *(int(value) for value in runs))
    return tuple(int(value) for value in runs)


def decodeRle(runs: tuple[int, ...], shape: tuple[int, int]) -> np.ndarray:
    """Return the boolean mask a run-length encoding describes."""
    height, width = shape
    flat = np.zeros(height * width, dtype=bool)
    position = 0
    value = False
    for run in runs:
        flat[position : position + run] = value
        position += run
        value = not value
    return flat.reshape(height, width)


def removeSmallComponents(
    classMap: np.ndarray,
    minAreaPixels: int,
    artifactClasses: tuple[int, ...] | None = None,
    replacement: int | None = None,
    classNames: tuple[str, ...] | None = None,
) -> tuple[np.ndarray, dict[str, int]]:
    """Return a copy with small artifact components reassigned to tissue.

    Only *artifact* components are removed. Tissue and background are left alone:
    a small island of tissue inside a large artifact is a real observation, and
    removing it would inflate the artifact burden rather than clean it.

    Args:
        classMap: ``(H, W)`` class indices.
        minAreaPixels: Components below this area are removed.
        artifactClasses: The ids that are findings. Defaults to this module's
            vocabulary; the unified map passes its own.
        replacement: What a removed component becomes. Defaults to tissue.
        classNames: Names for the removal counts, by id. Defaults to this
            module's vocabulary.

    Returns:
        The cleaned map and a count of how many components were removed per
        class, so the rule can be reported alongside its effect.
    """
    from frozenqc.artifactseg.constants import CLASS_TISSUE

    classes = ARTIFACT_CLASSES if artifactClasses is None else artifactClasses
    fill = CLASS_TISSUE if replacement is None else replacement
    names = CLASS_NAMES if classNames is None else classNames
    cleaned = np.array(classMap, copy=True)
    removed: dict[str, int] = {}
    if minAreaPixels <= 1:
        return cleaned, removed
    for classIndex in classes:
        mask = classMap == classIndex
        if not mask.any():
            continue
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=8
        )
        # A lookup table indexed by label id, not ``np.isin``. The labels are a
        # dense range of small integers, which is exactly the case a table
        # answers in one pass -- while ``np.isin`` promotes to int64 and builds
        # intermediates the size of the whole map. Measured: on a 404-megapixel
        # map it asked for 3.01 GiB and raised, killing a slide after its screen
        # had already been paid for.
        areas = stats[:, cv2.CC_STAT_AREA]
        isSmall = areas < minAreaPixels
        isSmall[0] = False  # label 0 is the background of this component pass
        smallCount = int(np.count_nonzero(isSmall))
        if smallCount == 0:
            continue
        cleaned[isSmall[labels]] = fill
        removed[names[classIndex]] = smallCount
    return cleaned, removed


def extractRegions(
    slideId: str,
    classMap: np.ndarray,
    confidence: np.ndarray,
    outputMpp: float,
    scale: float,
    nativeMpp: float,
    minAreaMicrons2: float = 0.0,
    encodeMasks: bool = True,
) -> tuple[ArtifactRegionRecord, ...]:
    """Return one record per connected artifact region.

    Args:
        slideId: The slide.
        classMap: ``(H, W)`` class indices at ``outputMpp``.
        confidence: ``(H, W)`` ``uint8`` winning probability.
        outputMpp: Resolution of the maps.
        scale: Level-0 pixels per map pixel, for converting coordinates back.
        nativeMpp: The slide's own resolution.
        minAreaMicrons2: Regions smaller than this are omitted.
        encodeMasks: Include the run-length mask. Off for a fast listing.

    Returns:
        Records ordered by class then descending area, so the largest instance of
        each class is first -- which is what a reader opening the list wants.
    """
    pixelArea = outputMpp * outputMpp
    minAreaPixels = int(round(minAreaMicrons2 / pixelArea)) if minAreaMicrons2 > 0 else 0
    records: list[ArtifactRegionRecord] = []
    probability = np.asarray(confidence, dtype=np.float32) / 255.0
    for classIndex in ARTIFACT_CLASSES:
        mask = np.asarray(classMap) == classIndex
        if not mask.any():
            continue
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=8
        )
        for index in range(1, count):
            area = int(stats[index, cv2.CC_STAT_AREA])
            if area < minAreaPixels:
                continue
            left = int(stats[index, cv2.CC_STAT_LEFT])
            top = int(stats[index, cv2.CC_STAT_TOP])
            width = int(stats[index, cv2.CC_STAT_WIDTH])
            height = int(stats[index, cv2.CC_STAT_HEIGHT])
            component = labels[top : top + height, left : left + width] == index
            values = probability[top : top + height, left : left + width][component]
            records.append(
                ArtifactRegionRecord(
                    slideId=slideId,
                    classIndex=classIndex,
                    x=int(round(left * scale)),
                    y=int(round(top * scale)),
                    width=int(round(width * scale)),
                    height=int(round(height * scale)),
                    areaPixels=int(round(area * scale * scale)),
                    areaMicrons2=float(area * pixelArea),
                    confidence=float(values.mean()) if values.size else 0.0,
                    minConfidence=float(values.min()) if values.size else 0.0,
                    detectedAtMpp=outputMpp,
                    nativeMpp=nativeMpp,
                    maskRle=encodeRle(component) if encodeMasks else (),
                )
            )
    records.sort(key=lambda record: (record.classIndex, -record.areaMicrons2))
    return tuple(records)


def computeStatistics(
    slideId: str,
    patientId: str,
    classMap: np.ndarray,
    confidence: np.ndarray,
    tissue: np.ndarray,
    outputMpp: float,
    scale: float,
    nativeMpp: float,
    laddersRun: tuple[str, ...],
    confidenceFloor: float,
    seconds: float,
    regions: tuple[ArtifactRegionRecord, ...] = (),
    resolutionLimited: bool = False,
    artifactClasses: tuple[int, ...] | None = None,
    classNames: tuple[str, ...] | None = None,
) -> SlideArtifactStatistics:
    """Return the per-slide summary the rest of the platform consumes.

    Args:
        slideId: The slide.
        patientId: Owning patient.
        classMap: ``(H, W)`` class indices.
        confidence: ``(H, W)`` ``uint8`` winning probability.
        tissue: ``(H, W)`` boolean tissue mask.
        outputMpp: Resolution of the maps.
        scale: Level-0 pixels per map pixel.
        nativeMpp: The slide's own resolution.
        laddersRun: Which ladder levels contributed.
        confidenceFloor: Probability below which a pixel counts as uncertain.
        seconds: Wall-clock time for the slide.
        regions: Extracted regions, used for the per-class region counts.
        resolutionLimited: The slide is outside the model's resolution contract.
        artifactClasses: The ids to report. Defaults to this module's
            vocabulary; the unified map passes its enabled canonical classes,
            which is how this same function measures the unified burden.
        classNames: Names for those ids. Defaults to this module's vocabulary.

    Returns:
        The statistics, with an entry for every artifact class including those
        that fired nowhere.
    """
    pixelArea = outputMpp * outputMpp
    tissueMask = np.asarray(tissue, dtype=bool)
    tissuePixelsMap = float(tissueMask.sum())
    probability = np.asarray(confidence, dtype=np.float32) / 255.0
    regionCounts: dict[int, int] = {}
    for record in regions:
        regionCounts[record.classIndex] = regionCounts.get(record.classIndex, 0) + 1

    burdens: list[ClassBurden] = []
    for classIndex in ARTIFACT_CLASSES if artifactClasses is None else artifactClasses:
        mask = (np.asarray(classMap) == classIndex) & tissueMask
        pixels = float(mask.sum())
        values = probability[mask]
        burdens.append(
            ClassBurden(
                classIndex=classIndex,
                areaPixels=int(round(pixels * scale * scale)),
                areaMicrons2=float(pixels * pixelArea),
                fractionOfTissue=float(pixels / tissuePixelsMap) if tissuePixelsMap else 0.0,
                regionCount=regionCounts.get(classIndex, 0),
                meanConfidence=float(values.mean()) if values.size else 0.0,
                name=classNames[classIndex] if classNames is not None else "",
            )
        )
    uncertain = (probability < confidenceFloor) & tissueMask
    return SlideArtifactStatistics(
        slideId=slideId,
        patientId=patientId,
        nativeMpp=nativeMpp,
        laddersRun=laddersRun,
        tissueAreaPixels=int(round(tissuePixelsMap * scale * scale)),
        tissueAreaMicrons2=float(tissuePixelsMap * pixelArea),
        burdens=tuple(burdens),
        uncertainFractionOfTissue=(
            float(uncertain.sum() / tissuePixelsMap) if tissuePixelsMap else 0.0
        ),
        processingSeconds=seconds,
        resolutionLimited=resolutionLimited,
    )


def statisticsToDict(statistics: SlideArtifactStatistics) -> dict[str, object]:
    """Return the statistics as the JSON record the pipeline consumes."""
    return {
        "slideId": statistics.slideId,
        "patientId": statistics.patientId,
        "nativeMpp": statistics.nativeMpp,
        "laddersRun": list(statistics.laddersRun),
        # First-class, and near the top, because a reader who misses it will read
        # every number below as a measurement when it is not one.
        "resolutionLimited": statistics.resolutionLimited,
        "tissueArea": statistics.tissueAreaPixels,
        "tissueAreaMicrons2": statistics.tissueAreaMicrons2,
        "artifactArea": statistics.artifactAreaPixels,
        "artifactPercentage": 100.0 * statistics.artifactBurden,
        "uncertainPercentageOfTissue": 100.0 * statistics.uncertainFractionOfTissue,
        "processingSeconds": statistics.processingSeconds,
        "artifacts": {
            burden.className: {
                "area": burden.areaPixels,
                "areaMicrons2": burden.areaMicrons2,
                "percentage": 100.0 * burden.fractionOfTissue,
                "regions": burden.regionCount,
                "meanConfidence": burden.meanConfidence,
            }
            for burden in statistics.burdens
        },
    }


def regionsToRows(regions: tuple[ArtifactRegionRecord, ...]) -> list[dict[str, object]]:
    """Return region records as flat rows for a CSV."""
    return [
        {
            "slideId": record.slideId,
            "class": record.className,
            "x": record.x,
            "y": record.y,
            "width": record.width,
            "height": record.height,
            "areaPixels": record.areaPixels,
            "areaMicrons2": round(record.areaMicrons2, 2),
            "confidence": round(record.confidence, 4),
            "minConfidence": round(record.minConfidence, 4),
            "detectedAtMpp": record.detectedAtMpp,
            "nativeMpp": round(record.nativeMpp, 4),
        }
        for record in regions
    ]


def usableTissueFraction(classMap: np.ndarray, tissue: np.ndarray) -> float:
    """Return the share of tissue carrying no artifact class.

    The single number a downstream stage most often wants: how much of this
    slide is worth encoding.
    """
    tissueMask = np.asarray(tissue, dtype=bool)
    total = float(tissueMask.sum())
    if total <= 0:
        return 0.0
    artifact = np.isin(
        np.asarray(classMap), np.asarray(ARTIFACT_CLASSES, dtype=np.asarray(classMap).dtype)
    )
    background = np.asarray(classMap) == CLASS_BACKGROUND
    return float((tissueMask & ~artifact & ~background).sum() / total)
