"""Scores computed from histograms equal the direct definitions."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from frozenqc.multilabel.losses import MultiLabelLoss, positiveWeightsFrom, unpack
from frozenqc.multilabel.metrics import (
    BINS,
    HistogramAccumulator,
    averagePrecision,
    bestThresholds,
    channelMetrics,
    fitTemperatures,
    macro,
    patientInterval,
)
from frozenqc.multilabel.taxonomy import TARGET_COUNT


def filled(seed: int = 0, patients: int = 6) -> tuple[HistogramAccumulator, torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    probability = torch.rand((patients, 2, 32, 32), generator=generator)
    present = torch.rand((patients, 2, 32, 32), generator=generator) < probability
    present[:, 1] = False
    known = torch.rand((patients, 2, 32, 32), generator=generator) < 0.8
    accumulator = HistogramAccumulator(("a", "b"))
    accumulator.update(probability, present, known, [f"P{i}" for i in range(patients)])
    return accumulator, probability, present, known


def test_diceMatchesTheDirectDefinitionOnKnownPixels() -> None:
    accumulator, probability, present, known = filled()
    score = channelMetrics(accumulator, np.array([0.4, 0.5]))[0]
    found = (probability[:, 0] >= 0.4) & known[:, 0]
    truth = present[:, 0] & known[:, 0]
    assert score.dice == pytest.approx(float(2 * (found & truth).sum() / (found.sum() + truth.sum())), abs=1e-6)
    assert score.presentPixels == int(truth.sum())


def test_anAbsentClassIsUntestedNotPerfect() -> None:
    accumulator, *_ = filled()
    scores = channelMetrics(accumulator, np.array([0.5, 0.5]))
    assert not scores[1].tested and np.isnan(scores[1].dice)
    assert macro(scores, "dice") == pytest.approx(scores[0].dice)


def test_calibratedScoresHaveSmallCalibrationError() -> None:
    accumulator, *_ = filled(patients=40)
    assert channelMetrics(accumulator, np.array([0.5, 0.5]))[0].calibrationError < 0.05


def test_averagePrecisionSeparatesPerfectFromRandom() -> None:
    perfect = np.zeros((2, BINS))
    perfect[1, -1], perfect[0, 0] = 10, 90
    chance = np.ones((2, BINS))
    assert averagePrecision(perfect) == pytest.approx(1.0)
    assert averagePrecision(chance) == pytest.approx(0.5, abs=0.02)


def test_temperatureUndoesOverconfidence() -> None:
    centres = (np.arange(BINS) + 0.5) / BINS
    logits = np.log(centres / (1 - centres))
    honest = 1 / (1 + np.exp(-logits / 2.0))
    table = np.zeros((1, 2, BINS))
    table[0, 1], table[0, 0] = honest * 1000, (1 - honest) * 1000
    assert fitTemperatures(table)[0] == pytest.approx(2.0, rel=0.1)


def test_intervalResamplesPatientsAndContainsTheEstimate() -> None:
    accumulator, *_ = filled(patients=12)
    thresholds = bestThresholds(accumulator.total())
    low, high = patientInterval(accumulator, thresholds)[0]
    assert low <= channelMetrics(accumulator, thresholds)[0].dice <= high
    assert np.isnan(patientInterval(accumulator, thresholds)[1]).all()


def test_unknownPixelsDoNotReachTheLoss() -> None:
    packed = torch.zeros((1, 8, 8, 2), dtype=torch.int32)
    packed[..., 1] = (1 << TARGET_COUNT) - 1
    present, known = unpack(packed)
    logits = torch.randn((1, TARGET_COUNT, 8, 8), requires_grad=True)
    MultiLabelLoss(torch.ones(TARGET_COUNT))(logits, present, known).backward()
    assert not known.any() and not logits.grad.any()


def test_unpackReadsEveryBit() -> None:
    packed = torch.zeros((1, 1, TARGET_COUNT, 2), dtype=torch.int32)
    packed[0, 0, :, 0] = 1 << torch.arange(TARGET_COUNT)
    present, _ = unpack(packed)
    assert torch.equal(present[0, :, 0], torch.eye(TARGET_COUNT, dtype=torch.bool))


def test_positiveWeightsAreBounded() -> None:
    weights = positiveWeightsFrom(torch.tensor([1, 50, 100]), torch.tensor([100_000, 100, 100]), 10.0)
    assert weights.tolist() == pytest.approx([10.0, 1.0, 1.0])
