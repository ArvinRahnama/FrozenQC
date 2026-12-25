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
    patientCounts,
    patientInterval,
    resampledDice,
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


def test_modelsAreComparedOnTheSamePatients() -> None:
    accumulator, *_ = filled(patients=12)
    counts = patientCounts(accumulator, bestThresholds(accumulator.total()))
    assert np.nanmax(np.abs(resampledDice(counts) - resampledDice(counts))) == 0.0
    worse = counts.copy()
    worse[..., 0] *= 0.5
    change = (resampledDice(counts) - resampledDice(worse))[:, 0]
    assert np.percentile(change, 2.5) > 0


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


def test_missesCostMoreWhereThatIsAsked() -> None:
    present = torch.zeros((1, TARGET_COUNT, 16, 16), dtype=torch.bool)
    present[:, 0, :8] = True
    known = torch.ones_like(present)
    timid, bold = torch.full_like(present, -8.0, dtype=torch.float32), torch.full_like(present, -8.0, dtype=torch.float32)
    timid[:, 0, :4] = 8.0
    bold[:, 0, :12] = 8.0
    ones = torch.ones(TARGET_COUNT)

    def overlapCost(weight: float, logits: torch.Tensor) -> float:
        miss = torch.full((TARGET_COUNT,), weight)
        with_, without = (MultiLabelLoss(ones, share, 0.0, miss)(logits, present, known) for share in (1.0, 0.0))
        return float(with_ - without)

    assert overlapCost(0.8, timid) > overlapCost(0.8, bold)
    assert overlapCost(0.2, timid) < overlapCost(0.2, bold)


def test_consistencyConcernsOnlySureAnswersWithoutALabel() -> None:
    from frozenqc.multilabel.losses import consistencyLoss

    logits = torch.zeros((1, TARGET_COUNT, 8, 8), requires_grad=True)
    steady = torch.full((1, TARGET_COUNT, 8, 8), 0.99)
    steady[:, :, :4] = 0.6
    known = torch.zeros((1, TARGET_COUNT, 8, 8), dtype=torch.bool)
    known[..., :4] = True
    consistencyLoss(logits, steady, known, torch.tensor([1.0])).backward()
    pushed = logits.grad[0, 0] != 0
    assert pushed[4:, 4:].all() and not pushed[:4].any() and not pushed[:, :4].any()


def test_aTeacherIsMatchedAndNotOutdone() -> None:
    from frozenqc.multilabel.losses import teacherLoss, visibleClasses

    taught = torch.rand((2, TARGET_COUNT, 8, 8), generator=torch.Generator().manual_seed(1)).clamp(0.05, 0.95)
    zooms, weights = torch.tensor([0.5, 8.0]), torch.linspace(1.0, 10.0, TARGET_COUNT)
    same = torch.logit(taught).requires_grad_()
    teacherLoss(same, taught, zooms, weights).backward()
    assert same.grad.abs().max() < 1e-6
    other = (torch.logit(taught) - 1.0).requires_grad_()
    teacherLoss(other, taught, zooms, weights).backward()
    pushed = (other.grad != 0).flatten(2).any(2)
    # Only classes that can be seen at the zoom of a view are taught there.
    assert torch.equal(pushed, visibleClasses(zooms).flatten(1)) and not pushed.all()


def test_theSlidesOwnColoursRunFromPaleToDense() -> None:
    from frozenqc.multilabel.reference import DEFAULT_REFERENCE, measureReference

    rng = np.random.default_rng(0)
    picture = np.full((200, 200, 3), 245, np.uint8)
    shade = rng.integers(60, 200, (120, 200, 1))
    picture[:120] = np.concatenate([shade + 40, shade, shade + 30], axis=2)
    measured = measureReference(picture)
    assert (np.diff(measured.mean(axis=1)) < 0).all()
    assert np.array_equal(measureReference(np.full((50, 50, 3), 245, np.uint8)), DEFAULT_REFERENCE)


def test_everyArtifactIsDealtOutEquallyOften() -> None:
    from collections import Counter

    from frozenqc.multilabel.dataset import dealtClasses
    from frozenqc.multilabel.taxonomy import CHANNEL_NAMES, bitsOf

    dealt = [dealtClasses(turn, 0) for turn in range(96)]
    counts = Counter(name for names in dealt for name in names)
    assert set(counts) == set(CHANNEL_NAMES) and min(counts.values()) >= 22
    # Neighbouring canvases, which often share a patient, get different artifacts.
    assert all(not set(a) & set(b) for a, b in zip(dealt[:-1], dealt[1:], strict=True))
    assert all("fold" not in names for names in (dealtClasses(turn, bitsOf("fold")) for turn in range(30)))
