"""Labels keep overlapping artifacts apart and admit what is unknown."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from frozenqc.artifactseg.cleanpool import CleanTileScreen
from frozenqc.artifactseg.synthetic import DEFAULT_CLASS_WEIGHTS, CompositionPolicy
from frozenqc.multilabel.drawn import OverlapFoldGenerator
from frozenqc.multilabel.icemaps import AGREED, DISPUTED
from frozenqc.multilabel.targets import (
    ALL_BITS,
    ICE_BIT,
    SECTION_BITS,
    VOID_BIT,
    MultiLabelAugmenter,
    MultiLabelCompositor,
    suspectBits,
)
from frozenqc.multilabel.taxonomy import CHANNEL_NAMES, CLASSES, bitsOf, hiddenBits
from frozenqc.multilabel.voids import VoidParameters, measureVoids

SIZE = 256


@pytest.fixture
def tissue() -> np.ndarray:
    """Solid pink tissue with mild texture and no holes."""
    rng = np.random.default_rng(0)
    base = np.array([200, 130, 180], dtype=np.float32)
    noise = cv2.GaussianBlur(rng.normal(0, 25, (SIZE, SIZE)).astype(np.float32), (0, 0), 2)
    return np.clip(base + noise[..., None], 0, 225).astype(np.uint8)


def compositor() -> MultiLabelCompositor:
    policy = CompositionPolicy(dict(DEFAULT_CLASS_WEIGHTS), 2, 3, 0.0)
    return MultiLabelCompositor(policy, CleanTileScreen(), VoidParameters())


def test_taxonomyFollowsTheInheritedClassOrder() -> None:
    assert len(CLASSES) == 13
    assert CLASSES[CHANNEL_NAMES.index("iceCrystal")].family == "freezing"


def test_voidsAreFoundWhereTheyWereCutAndNowhereElse(tissue: np.ndarray) -> None:
    truth = np.zeros((SIZE, SIZE), dtype=np.uint8)
    for x in range(40, 220, 36):
        for y in range(40, 220, 36):
            cv2.circle(truth, (x, y), 9, 1, -1)
    image = tissue.copy()
    image[truth > 0] = 250
    found = measureVoids(image, 0.5, VoidParameters())
    overlap = (found.voids & (truth > 0)).sum() / (found.voids | (truth > 0)).sum()
    assert overlap > 0.8
    assert found.field[128, 128]
    assert not measureVoids(tissue, 0.5, VoidParameters()).voids.any()


def test_uniformlyPaleTissueIsNotCalledIce(tissue: np.ndarray) -> None:
    pale = (tissue.astype(np.float32) * 0.35 + 235 * 0.65).astype(np.uint8)
    assert measureVoids(pale, 0.5, VoidParameters()).field.mean() < 0.02


def test_aWideGapIsAGapNotAVoid(tissue: np.ndarray) -> None:
    image = tissue.copy()
    cv2.circle(image, (128, 128), 90, (250, 250, 250), -1)
    found = measureVoids(image, 0.5, VoidParameters())
    assert found.gaps[128, 128] and not found.voids[128, 128]


def test_theSameSeedRebuildsTheSameTile(tissue: np.ndarray) -> None:
    first = compositor().compose(tissue, 0.5, np.random.default_rng(5))
    second = compositor().compose(tissue, 0.5, np.random.default_rng(5))
    assert np.array_equal(first.image, second.image) and np.array_equal(first.targets, second.targets)


def test_presentAndUnknownNeverCoincide(tissue: np.ndarray) -> None:
    maker = compositor()
    for seed in range(12):
        targets = maker.compose(tissue, 0.5, np.random.default_rng(seed)).targets
        assert not (targets[..., 0] & targets[..., 1]).any()


def test_overlappingArtifactsKeepBothLabels(tissue: np.ndarray) -> None:
    present = np.zeros((SIZE, SIZE), dtype=np.uint16)
    unknown = np.zeros_like(present)
    maker = compositor()
    left, right = np.zeros((SIZE, SIZE), bool), np.zeros((SIZE, SIZE), bool)
    left[:, :150] = True
    right[:, 100:] = True
    maker._mark("fold", left, present, unknown)
    maker._mark("outOfFocus", right, present, unknown)
    assert present[0, 125] == bitsOf("fold", "outOfFocus")


def test_nothingIsClaimedAboutTissueUnderOpaqueInk() -> None:
    present = np.full((4, 4), ICE_BIT, dtype=np.uint16)
    unknown = np.zeros_like(present)
    compositor()._mark("markingDye", np.ones((4, 4), bool), present, unknown)
    present &= ~unknown
    assert (present == bitsOf("markingDye")).all()
    assert (unknown == SECTION_BITS & ~bitsOf("markingDye")).all()


def test_aTearLeavesNoTissueToBeDamaged() -> None:
    present = np.full((4, 4), ICE_BIT | VOID_BIT, dtype=np.uint16)
    unknown = np.zeros_like(present)
    compositor()._mark("tear", np.ones((4, 4), bool), present, unknown)
    assert (present == bitsOf("tear")).all() and not unknown.any()


def test_augmentationMarksPixelsFromOutsideAsUnknown(tissue: np.ndarray) -> None:
    from frozenqc.artifactseg.augment import AugmentationPolicy

    policy = AugmentationPolicy(flip=False, quarterTurns=False, rotationDegrees=12, scaleJitter=0.0,
                                brightnessJitter=0, contrastJitter=0, stainJitter=0, probability=1.0)
    targets = np.zeros((SIZE, SIZE, 2), dtype=np.uint16)
    targets[..., 0] = ICE_BIT
    _, moved = MultiLabelAugmenter(policy).apply(tissue, targets, np.random.default_rng(3))
    outside = moved[..., 1] == ALL_BITS
    assert outside.any() and (moved[..., 0][~outside] == ICE_BIT).all() and not moved[..., 0][outside].any()


def test_whatAViewCannotShowIsUnknownNotAbsent(tissue: np.ndarray) -> None:
    wide = compositor().compose(tissue, 8.0, np.random.default_rng(1))
    unseen = bitsOf("outOfFocus", "iceCrystal", "compression", "chatter") | VOID_BIT
    assert (wide.targets[..., 1] & unseen == unseen).all()
    assert not wide.targets[..., 0].ravel()[0] & unseen
    assert hiddenBits(0.5) == 0


def test_wideViewsTakeIceLabelsMeasuredCloseUp(tissue: np.ndarray) -> None:
    maker = MultiLabelCompositor(CompositionPolicy({"iceCrystal": 1.0}, 1, 1, 1.0), CleanTileScreen(), VoidParameters())
    ice = np.zeros((SIZE, SIZE), dtype=np.uint8)
    ice[:80], ice[80:160] = AGREED, DISPUTED
    targets = maker.compose(tissue, 2.0, np.random.default_rng(0), ice).targets & ICE_BIT
    assert targets[40, 100].tolist() == [ICE_BIT, 0]
    assert targets[120, 100].tolist() == [0, ICE_BIT]
    assert targets[200, 100].tolist() == [0, 0]


def test_anUnlabelledDarkStripIsNotTaughtAsNormal(tissue: np.ndarray) -> None:
    image = tissue.copy()
    image[100:130] = (image[100:130].astype(np.float32) ** 2.6 / 255**1.6).astype(np.uint8)
    suspicious = suspectBits(image, np.ones((SIZE, SIZE), bool), 4.0) & bitsOf("fold") != 0
    assert suspicious[105:125].all() and not suspicious[:85].any() and not suspicious[145:].any()


def test_singleDarkNucleiAreNotTakenForInk(tissue: np.ndarray) -> None:
    image = tissue.copy()
    for x in range(20, 250, 40):
        cv2.circle(image, (x, 128), 8, (20, 15, 35), -1)
    ink = bitsOf("markingDye")
    whole = np.ones((SIZE, SIZE), bool)
    assert (suspectBits(image, whole, 0.5) & ink != 0).mean() < 0.02
    cv2.rectangle(image, (60, 20), (200, 90), (15, 12, 20), -1)
    assert (suspectBits(image, whole, 0.5) & ink != 0)[30:80, 70:190].all()


@pytest.mark.parametrize("mpp", [0.5, 4.0])
def test_drawnFoldsAreDarkSharpAndLabelledWhereTheyAre(tissue: np.ndarray, mpp: float) -> None:
    generator = OverlapFoldGenerator(mpp)
    whole = np.ones((SIZE, SIZE), bool)
    for seed in range(30):
        image, mask, info = generator.draw(tissue, whole, np.random.default_rng(seed))
        if "layers" not in info or not 0.05 < mask.mean() < 0.8:
            continue
        assert image[mask].mean() < tissue[mask].mean() - 20
        away = cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)) == 0
        assert np.abs(image[away].astype(int) - tissue[away]).mean() < 2
        return
    raise AssertionError("no suitable fold drawn")
