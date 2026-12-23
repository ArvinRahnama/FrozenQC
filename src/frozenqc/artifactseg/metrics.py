"""Pixel-, region- and slide-level metrics for artifact segmentation.

Purpose:
    Score a segmentation the three ways this problem is actually judged, and
    refuse to average away the classes that fail.

    **Pixel accuracy is meaningless here and is not offered.** With tissue at
    roughly 54% of on-section area, a model that predicted "tissue" everywhere
    would score 54% pixel accuracy and detect nothing. Every metric here is
    per class, and the macro averages exclude classes with no ground-truth
    support rather than scoring them zero -- a class nobody annotated has no
    Dice, only a division by zero wearing a number's clothes.

    **Region-level metrics answer the question pixel metrics cannot.** A model
    that finds nine tenths of every large tear and none of the small ones can
    have an excellent Dice, because Dice is area-weighted and the large tears
    carry the area. Connected-component detection rate, stratified by region
    size, is what says whether the small ones were found. False positives are
    counted per slide rather than per tile, because that is the unit a reader
    experiences them in.

    **Slide-level burden is what the downstream pipeline consumes**, so its error
    is reported directly rather than inferred from the pixel metrics.

Responsibilities:
    Pure NumPy scoring. No I/O, no model, no thresholding policy.

Dependencies:
    NumPy, OpenCV, and the artifactseg layer.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from frozenqc.artifactseg.constants import ARTIFACT_CLASSES, CLASS_COUNT, IGNORE_INDEX
from frozenqc.artifactseg.models import ClassMetrics

# Region-size bands, in pixels of the map being scored. Reported separately
# because a single detection rate hides the size dependence entirely, and small
# artifacts are both the hardest and the ones a low-resolution model misses.
SIZE_BANDS: tuple[tuple[str, int, int], ...] = (
    ("small", 0, 512),
    ("medium", 512, 8192),
    ("large", 8192, 2**62),
)


class ConfusionAccumulator:
    """Accumulates a confusion matrix over batches, skipping unstated pixels."""

    def __init__(self, classCount: int = CLASS_COUNT, ignoreIndex: int = IGNORE_INDEX) -> None:
        """Initialise the accumulator.

        Args:
            classCount: Number of classes.
            ignoreIndex: Label value to skip.
        """
        self._classCount = classCount
        self._ignoreIndex = ignoreIndex
        self._matrix = np.zeros((classCount, classCount), dtype=np.int64)

    @property
    def matrix(self) -> np.ndarray:
        """Return the accumulated ``(C, C)`` matrix, truth by prediction."""
        return self._matrix.copy()

    def update(self, truth: np.ndarray, predicted: np.ndarray) -> None:
        """Add one batch of label maps.

        Args:
            truth: Ground-truth class indices of any shape.
            predicted: Predicted class indices of the same shape.

        Raises:
            ValueError: If the shapes differ. Checked because a silent broadcast
                would produce a confusion matrix that looks plausible and means
                nothing.
        """
        truthFlat = np.asarray(truth).ravel()
        predictedFlat = np.asarray(predicted).ravel()
        if truthFlat.shape != predictedFlat.shape:
            raise ValueError(
                f"Truth and prediction must have the same shape, got "
                f"{np.asarray(truth).shape} and {np.asarray(predicted).shape}."
            )
        valid = (truthFlat != self._ignoreIndex) & (truthFlat < self._classCount)
        if not valid.any():
            return
        indices = (
            truthFlat[valid].astype(np.int64) * self._classCount
            + np.clip(predictedFlat[valid].astype(np.int64), 0, self._classCount - 1)
        )
        counts = np.bincount(indices, minlength=self._classCount**2)
        self._matrix += counts.reshape(self._classCount, self._classCount)

    def perClass(self) -> tuple[ClassMetrics, ...]:
        """Return per-class metrics from the accumulated matrix."""
        return perClassMetrics(self._matrix)


def perClassMetrics(confusion: np.ndarray) -> tuple[ClassMetrics, ...]:
    """Return per-class metrics from a confusion matrix.

    Args:
        confusion: ``(C, C)`` counts, rows truth and columns prediction.

    Returns:
        One :class:`ClassMetrics` per class, in vocabulary order. A class with no
        support is returned with zeros and ``isSupported`` false, so a report can
        distinguish "scored zero" from "was never tested".
    """
    matrix = np.asarray(confusion, dtype=np.float64)
    total = matrix.sum()
    metrics: list[ClassMetrics] = []
    for index in range(matrix.shape[0]):
        truePositive = matrix[index, index]
        support = matrix[index].sum()
        predicted = matrix[:, index].sum()
        falsePositive = predicted - truePositive
        falseNegative = support - truePositive
        trueNegative = total - truePositive - falsePositive - falseNegative
        precision = _ratio(truePositive, truePositive + falsePositive)
        recall = _ratio(truePositive, truePositive + falseNegative)
        metrics.append(
            ClassMetrics(
                classIndex=index,
                support=int(support),
                dice=_ratio(2.0 * truePositive, 2.0 * truePositive + falsePositive + falseNegative),
                iou=_ratio(truePositive, truePositive + falsePositive + falseNegative),
                precision=precision,
                recall=recall,
                specificity=_ratio(trueNegative, trueNegative + falsePositive),
                f1=_ratio(2.0 * precision * recall, precision + recall),
            )
        )
    return tuple(metrics)


@dataclass(frozen=True, slots=True)
class RegionMetrics:
    """Connected-component detection performance for one class.

    Attributes:
        classIndex: The class.
        trueRegions: Ground-truth components.
        detectedRegions: Ground-truth components matched by a prediction.
        predictedRegions: Predicted components.
        falsePositiveRegions: Predicted components matching no truth component.
        detectionRate: Detected over true.
        precision: Matched predictions over all predictions.
        bySize: Detection rate within each size band, plus the band's count.
    """

    classIndex: int
    trueRegions: int
    detectedRegions: int
    predictedRegions: int
    falsePositiveRegions: int
    detectionRate: float
    precision: float
    bySize: dict[str, tuple[int, float]]


def regionMetrics(
    truth: np.ndarray,
    predicted: np.ndarray,
    classIndex: int,
    iouThreshold: float = 0.25,
    minAreaPixels: int = 16,
) -> RegionMetrics:
    """Return connected-component detection metrics for one class.

    A ground-truth component counts as detected when some predicted component of
    the same class overlaps it at or above ``iouThreshold``. The default of 0.25
    is deliberately loose: the question a region metric answers is "did the model
    point at this artifact", not "did it trace its boundary", which is what the
    pixel metrics are for.

    Args:
        truth: ``(H, W)`` ground-truth class indices.
        predicted: ``(H, W)`` predicted class indices.
        classIndex: The class to score.
        iouThreshold: Overlap at which a truth component counts as found.
        minAreaPixels: Components below this are ignored on both sides, so
            single-pixel speckle does not dominate either count.

    Returns:
        The metrics for this class.
    """
    truthMask = np.asarray(truth) == classIndex
    predictedMask = np.asarray(predicted) == classIndex
    truthCount, truthLabels, truthStats, _ = cv2.connectedComponentsWithStats(
        truthMask.astype(np.uint8), connectivity=8
    )
    predictedCount, predictedLabels, predictedStats, _ = cv2.connectedComponentsWithStats(
        predictedMask.astype(np.uint8), connectivity=8
    )
    truthIds = [
        index
        for index in range(1, truthCount)
        if truthStats[index, cv2.CC_STAT_AREA] >= minAreaPixels
    ]
    predictedIds = [
        index
        for index in range(1, predictedCount)
        if predictedStats[index, cv2.CC_STAT_AREA] >= minAreaPixels
    ]

    matchedPredictions: set[int] = set()
    detected = 0
    bandCounts: dict[str, list[int]] = {name: [0, 0] for name, _, _ in SIZE_BANDS}
    for truthId in truthIds:
        component = truthLabels == truthId
        area = int(truthStats[truthId, cv2.CC_STAT_AREA])
        band = _bandOf(area)
        bandCounts[band][0] += 1
        overlapping = np.unique(predictedLabels[component])
        found = False
        for predictedId in overlapping:
            if predictedId == 0 or predictedId not in predictedIds:
                continue
            other = predictedLabels == predictedId
            union = float((component | other).sum())
            if union <= 0:
                continue
            if float((component & other).sum()) / union >= iouThreshold:
                matchedPredictions.add(int(predictedId))
                found = True
        if found:
            detected += 1
            bandCounts[band][1] += 1

    falsePositives = len(predictedIds) - len(matchedPredictions)
    return RegionMetrics(
        classIndex=classIndex,
        trueRegions=len(truthIds),
        detectedRegions=detected,
        predictedRegions=len(predictedIds),
        falsePositiveRegions=max(0, falsePositives),
        detectionRate=_ratio(detected, len(truthIds)),
        precision=_ratio(len(matchedPredictions), len(predictedIds)),
        bySize={
            name: (counts[0], _ratio(counts[1], counts[0]))
            for name, counts in bandCounts.items()
        },
    )


def burdenError(
    truth: np.ndarray, predicted: np.ndarray, tissueMask: np.ndarray
) -> dict[str, float]:
    """Return per-class burden, predicted and true, over one slide or tile set.

    Burden is affected area over tissue area, which is the quantity the
    downstream pipeline consumes, so its error is reported directly rather than
    left to be inferred from Dice -- a model can have a poor Dice and an
    excellent burden estimate if its errors cancel spatially, and the converse.

    Args:
        truth: Ground-truth class indices.
        predicted: Predicted class indices.
        tissueMask: Where tissue is, for the denominator.

    Returns:
        A mapping of ``"<className>.truth"``, ``"<className>.predicted"`` and
        ``"<className>.error"`` to burdens in ``[0, 1]``.
    """
    from frozenqc.artifactseg.constants import CLASS_NAMES

    tissueArea = float(np.asarray(tissueMask).sum())
    result: dict[str, float] = {}
    for classIndex in ARTIFACT_CLASSES:
        name = CLASS_NAMES[classIndex]
        trueBurden = _ratio(float((np.asarray(truth) == classIndex).sum()), tissueArea)
        predictedBurden = _ratio(
            float((np.asarray(predicted) == classIndex).sum()), tissueArea
        )
        result[f"{name}.truth"] = trueBurden
        result[f"{name}.predicted"] = predictedBurden
        result[f"{name}.error"] = predictedBurden - trueBurden
    return result


def _bandOf(area: int) -> str:
    """Return the size band a component's area falls into."""
    for name, low, high in SIZE_BANDS:
        if low <= area < high:
            return name
    return SIZE_BANDS[-1][0]


def _ratio(numerator: float, denominator: float) -> float:
    """Return a ratio, or 0.0 when the denominator is zero.

    Zero rather than NaN so a table renders, and always paired in this module
    with a support count so the reader can tell an honest zero from an absent
    denominator.
    """
    return float(numerator / denominator) if denominator > 0 else 0.0
