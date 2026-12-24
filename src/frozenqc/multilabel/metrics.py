"""Evaluation of independent masks, from one histogram per patient.

Purpose:
    Count, for every patient and class, how many known pixels of each true value fell
    in each probability bin. Dice at any threshold, average precision, calibration
    error, Brier score and patient-level confidence intervals all follow from those
    counts, so no threshold has to be fixed before the evaluation and patients, not
    pixels, remain the unit of uncertainty.

    A class with no present pixels has no Dice; it is reported as not tested, never
    as zero or one.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

BINS = 100
_CENTRES = (np.arange(BINS) + 0.5) / BINS


class HistogramAccumulator:
    """Per-patient histograms: ``counts[patient][channel, truth, bin]``."""

    def __init__(self, channelNames: Sequence[str]) -> None:
        self.channelNames = tuple(channelNames)
        self.counts: dict[str, np.ndarray] = {}

    @torch.no_grad()
    def update(
        self,
        probabilities: torch.Tensor,
        present: torch.Tensor,
        known: torch.Tensor,
        patients: Sequence[str],
    ) -> None:
        """Add a batch of ``(B, C, H, W)`` tensors, one patient per item."""
        channels = len(self.channelNames)
        bins = (probabilities.float() * BINS).long().clamp_(0, BINS - 1)
        offset = torch.arange(channels, device=bins.device).view(1, -1, 1, 1) * (2 * BINS)
        index = bins + present.long() * BINS + offset
        for item, patient in enumerate(patients):
            flat = torch.bincount(index[item][known[item]], minlength=channels * 2 * BINS)
            table = flat.cpu().numpy().reshape(channels, 2, BINS)
            if patient in self.counts:
                self.counts[patient] += table
            else:
                self.counts[patient] = table.astype(np.int64)

    def total(self) -> np.ndarray:
        """Return the counts pooled over patients."""
        if not self.counts:
            return np.zeros((len(self.channelNames), 2, BINS), dtype=np.int64)
        return np.sum(list(self.counts.values()), axis=0)


@dataclass(frozen=True, slots=True)
class ChannelMetrics:
    """Scores of one class; every score is NaN when the class never occurs."""

    name: str
    patients: int
    presentPixels: int
    threshold: float
    dice: float
    iou: float
    precision: float
    recall: float
    specificity: float
    averagePrecision: float
    calibrationError: float
    brier: float

    @property
    def tested(self) -> bool:
        """Return whether the class occurs at all."""
        return self.presentPixels > 0


def _cuts(table: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return true and false positives at every bin threshold (``p >= bin/BINS``)."""
    truePositive = np.cumsum(table[..., 1, ::-1], axis=-1)[..., ::-1]
    falsePositive = np.cumsum(table[..., 0, ::-1], axis=-1)[..., ::-1]
    return truePositive.astype(np.float64), falsePositive.astype(np.float64)


def diceCurve(table: np.ndarray) -> np.ndarray:
    """Return Dice at every bin threshold."""
    hit, false = _cuts(table)
    positives = table[..., 1, :].sum(axis=-1, keepdims=True)
    return 2.0 * hit / np.maximum(hit + false + positives, 1.0)


def averagePrecision(table: np.ndarray) -> float:
    """Return the area under the precision-recall steps."""
    hit, false = _cuts(table)
    positives = hit[0]
    if positives == 0:
        return float("nan")
    precision = hit / np.maximum(hit + false, 1.0)
    recall = hit / positives
    return float(np.sum((recall - np.append(recall[1:], 0.0)) * precision))


def bestThresholds(total: np.ndarray, default: float = 0.5) -> np.ndarray:
    """Return the Dice-optimal threshold per class. Use on validation data only."""
    curve = diceCurve(total)
    best = np.maximum(np.argmax(curve, axis=-1), 1) / BINS
    return np.where(total[:, 1].sum(axis=-1) > 0, best, default)


def channelMetrics(
    accumulator: HistogramAccumulator, thresholds: np.ndarray
) -> tuple[ChannelMetrics, ...]:
    """Return pooled scores per class at the given thresholds."""
    total = accumulator.total()
    hit, false = _cuts(total)
    results = []
    for channel, name in enumerate(accumulator.channelNames):
        table = total[channel]
        cut = int(round(float(thresholds[channel]) * BINS))
        tp, fp = hit[channel][cut], false[channel][cut]
        positives, negatives = float(table[1].sum()), float(table[0].sum())
        pixels = positives + negatives
        occurs = positives > 0
        binTotal = table.sum(axis=0)
        observed = table[1] / np.maximum(binTotal, 1)
        nan = float("nan")
        results.append(
            ChannelMetrics(
                name=name,
                patients=sum(1 for c in accumulator.counts.values() if c[channel, 1].sum() > 0),
                presentPixels=int(positives),
                threshold=float(thresholds[channel]),
                dice=2 * tp / (tp + fp + positives) if occurs else nan,
                iou=tp / (fp + positives) if occurs else nan,
                precision=tp / (tp + fp) if occurs and tp + fp else nan,
                recall=tp / positives if occurs else nan,
                specificity=1.0 - fp / negatives if negatives else nan,
                averagePrecision=averagePrecision(table),
                calibrationError=float((binTotal * np.abs(observed - _CENTRES)).sum() / pixels)
                if pixels
                else nan,
                brier=float(
                    (table[1] * (1 - _CENTRES) ** 2 + table[0] * _CENTRES**2).sum() / pixels
                )
                if pixels
                else nan,
            )
        )
    return tuple(results)


def macro(metrics: Sequence[ChannelMetrics], field: str, channels: int | None = None) -> float:
    """Return the mean of one score over the classes that were tested."""
    values = [getattr(m, field) for m in metrics[:channels] if m.tested]
    return float(np.nanmean(values)) if values else float("nan")


def patientCounts(accumulator: HistogramAccumulator, thresholds: np.ndarray) -> np.ndarray:
    """Return hits, false marks and present pixels of each patient at given thresholds.

    Returns:
        A ``(patients, C, 3)`` array, patients in sorted order.
    """
    tables = np.stack([accumulator.counts[patient] for patient in sorted(accumulator.counts)])
    cuts = np.round(np.asarray(thresholds) * BINS).astype(int)
    hit, false = _cuts(tables)
    channel = np.arange(tables.shape[1])
    positives = tables[:, :, 1].sum(axis=-1).astype(np.float64)
    return np.stack([hit[:, channel, cuts], false[:, channel, cuts], positives], axis=-1)


def resampledDice(counts: np.ndarray, draws: int = 1000, seed: int = 0) -> np.ndarray:
    """Return each class's Dice in ``draws`` samples of the patients.

    The same seed and number of patients draw the same patients, so results of two
    models can be subtracted sample by sample.
    """
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(counts), np.full(len(counts), 1 / len(counts)), size=draws)
    tp, fp, support = np.moveaxis(np.tensordot(weights, counts, axes=1), -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(support > 0, 2 * tp / (tp + fp + support), np.nan)


def patientInterval(
    accumulator: HistogramAccumulator,
    thresholds: np.ndarray,
    draws: int = 1000,
    seed: int = 0,
) -> np.ndarray:
    """Return a 95% interval of each class's Dice, resampling patients.

    Returns:
        A ``(C, 2)`` array; NaN for classes that never occur.
    """
    dice = resampledDice(patientCounts(accumulator, thresholds), draws, seed)
    interval = np.full((dice.shape[1], 2), np.nan)
    for index in range(dice.shape[1]):
        values = dice[:, index][~np.isnan(dice[:, index])]
        if values.size:
            interval[index] = np.percentile(values, [2.5, 97.5])
    return interval


def fitTemperatures(total: np.ndarray) -> np.ndarray:
    """Return one temperature per class that minimises the binned log-loss.

    Dividing the logits by it calibrates the probabilities without changing their
    order. Fit on validation data only.
    """
    logits = np.log(_CENTRES / (1 - _CENTRES))
    grid = np.exp(np.linspace(np.log(0.25), np.log(6.0), 120))
    scaled = 1.0 / (1.0 + np.exp(-logits[None, :] / grid[:, None]))
    scaled = np.clip(scaled, 1e-7, 1 - 1e-7)
    loss = -(total[:, 1] @ np.log(scaled).T + total[:, 0] @ np.log(1 - scaled).T)
    best = grid[np.argmin(loss, axis=1)]
    return np.where(total[:, 1].sum(axis=-1) > 0, best, 1.0)
