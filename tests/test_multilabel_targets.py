"""Labels keep overlapping artifacts apart and admit what is unknown."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from frozenqc.artifactseg.cleanpool import CleanTileScreen
from frozenqc.artifactseg.synthetic import DEFAULT_CLASS_WEIGHTS, CompositionPolicy
from frozenqc.multilabel.drawn import OverlapFoldGenerator
from frozenqc.multilabel.icemaps import AGREED, DISPUTED
from frozenqc.multilabel.inkmaps import measureInk
from frozenqc.multilabel.targets import (
    ICE_BIT,
    SECTION_BITS,
    VOID_BIT,
    MultiLabelCompositor,
    suspectBits,
)
from frozenqc.multilabel.taxonomy import CHANNEL_NAMES, CLASSES, bit, bitsOf, hiddenBits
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


def test_realColouredInkIsInkAndNoFold(tissue: np.ndarray) -> None:
    image = tissue.copy()
    image[:, :90] = (20, 95, 100)
    image[100:140, 150:240] = (90, 20, 110)
    fold, dye = (CHANNEL_NAMES.index(name) for name in ("fold", "markingDye"))
    assert (measureInk(image, 2.0)[:, 100:] != 1).all()
    tile = compositor().compose(image, 2.0, np.random.default_rng(0), require=())
    present, unknown = tile.targets[128, 30]
    assert present & bit(dye) and not present & bit(fold)
    assert not unknown & (bit(dye) | bit(fold))
    # A dark purple strip may be a fold, so nothing is claimed there.
    assert tile.targets[120, 200, 1] & bit(fold)
    assert not (tile.targets[200, 200] & (bit(dye) | bit(fold))).any()


def test_inkIsJudgedAlikeAtEveryZoom() -> None:
    picture = np.full((64, 64, 3), (200, 130, 180), dtype=np.uint8)
    picture[:, 20:40] = (30, 60, 190)
    wide = measureInk(picture, 8.0)
    close = measureInk(np.kron(picture, np.ones((16, 16, 1), dtype=np.uint8)), 0.5)
    assert (wide == close[8::16, 8::16]).all()
    assert (wide == 1).any() and (wide == 0).any()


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


def test_whatAViewCannotShowIsUnknownNotAbsent(tissue: np.ndarray) -> None:
    wide = compositor().compose(tissue, 8.0, np.random.default_rng(1))
    unseen = bitsOf("outOfFocus", "iceCrystal", "compression", "chatter") | VOID_BIT
    assert (wide.targets[..., 1] & unseen == unseen).all()
    assert not wide.targets[..., 0].ravel()[0] & unseen
    assert hiddenBits(1.0) == 0 and hiddenBits(0.5) == bitsOf("fold")
    shared = compositor().compose(tissue, 0.5, np.random.default_rng(1), forEveryZoom=True)
    assert not (shared.targets[..., 1] & bitsOf("fold")).all()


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


def sectionWithStrip(gap: bool = False) -> np.ndarray:
    """An overview at 8 um per pixel: a section, one dark diagonal strip, one round dark patch."""
    rng = np.random.default_rng(0)
    image = np.full((400, 400, 3), 244, dtype=np.float32)
    image[40:360, 40:360] = (205, 150, 190)
    image[40:360, 40:360] += rng.normal(0, 6, (320, 320, 1))
    strip = np.zeros((400, 400), np.uint8)
    cv2.line(strip, (90, 100), (250, 220), 1, 9)
    cv2.circle(strip, (290, 100), 22, 1, -1)
    image[strip > 0] = image[strip > 0] ** 2 / 244
    if gap:
        image[40:46, 40:360] = (150, 80, 130)
    return image.clip(0, 255).astype(np.uint8)


def test_aLongDarkStripIsAFoldAndARoundPatchIsDoubtful() -> None:
    from frozenqc.multilabel.foldmaps import DOUBTFUL, FOLD, FoldParameters, measureFolds

    found = measureFolds(sectionWithStrip(gap=True), 8.0, FoldParameters())
    assert found[160, 170] == FOLD and found[100, 290] == DOUBTFUL
    assert not (found[60:360, 45:80] == FOLD).any()
    # The dark rim of a section has glass on one side and is not called a fold.
    assert not (found[36:52] == FOLD).any()


def test_aLongVesselFullOfBloodIsNoFold() -> None:
    from frozenqc.multilabel.foldmaps import FOLD, FoldParameters, measureFolds

    image = sectionWithStrip(gap=True)
    before = measureFolds(image, 8.0, FoldParameters())
    # The same strip, equally dense, once with the tint of blood.
    strip = before == FOLD
    image[strip] = (200, 25, 30)
    after = measureFolds(image, 8.0, FoldParameters())
    assert strip.any() and not after[strip].any()


def test_measuredFoldsBecomeLabelsWithAnUnknownEdge(tissue: np.ndarray) -> None:
    maker = MultiLabelCompositor(CompositionPolicy({"fold": 1.0}, 1, 1, 1.0), CleanTileScreen(), VoidParameters())
    folds = np.zeros((SIZE, SIZE), dtype=np.float32)
    folds[100:140], folds[95:100], folds[140:145] = 1.0, 0.4, 0.4
    targets = maker.compose(tissue, 4.0, np.random.default_rng(0), folds=folds).targets & bitsOf("fold")
    assert targets[120, 50].tolist() == [bitsOf("fold"), 0]
    assert targets[97, 50].tolist() == [0, bitsOf("fold")]
    assert targets[30, 50].tolist() == [0, 0]


def test_labelMapsAreReadAtTheRightPlaceAtAnyZoom(tmp_path) -> None:
    from frozenqc.multilabel.labelmaps import LabelMapStore

    store = LabelMapStore(tmp_path, 8.0)
    labels = np.zeros((100, 120), dtype=np.uint8)
    labels[40:60, 50:90] = 1
    store.write("S", labels)
    # The marked box spans 400-720 um across and 320-480 um down.
    for mpp in (1.0, 2.0, 5.0):
        side = 200
        left, top = 560 - side * mpp / 2, 400 - side * mpp / 2
        for view in (store.crop("S", left, top, side, mpp), store.share("S", 1, left, top, side, mpp) > 0.5):
            ys, xs = np.nonzero(view)
            box = [left + xs.min() * mpp, top + ys.min() * mpp, left + (xs.max() + 1) * mpp, top + (ys.max() + 1) * mpp]
            inside = [max(400, left), max(320, top), min(720, left + side * mpp), min(480, top + side * mpp)]
            assert np.allclose(box, inside, atol=mpp + 0.6)
    assert not store.crop("S", -5000, -5000, 50, 1.0).any()


def test_whatCannotBeSeenIsNotAskedFor(tissue: np.ndarray) -> None:
    maker = compositor()
    before = np.full((64, 64, 3), 150, np.uint8)
    mask = np.ones((64, 64), bool)
    after = before.copy()
    after[:, 32:] = 120
    faint = maker._faint("stainDefect", before, after, mask, 2.0)
    assert (faint[:, :20] == bitsOf("stainDefect")).all() and not faint[:, 44:].any()


def test_anEarlierModelCanOnlyTakeClaimsAway(tissue: np.ndarray) -> None:
    maker = compositor()
    doubt = np.zeros((SIZE, SIZE), dtype=np.uint16)
    doubt[:100] = bitsOf("tear", "fold")
    plain = MultiLabelCompositor(CompositionPolicy({"fold": 1.0}, 1, 1, 1.0), CleanTileScreen(), VoidParameters())
    targets = plain.compose(tissue, 2.0, np.random.default_rng(0), doubt=doubt).targets
    assert (targets[:100, :, 1] & bitsOf("tear")).all() and not (targets[120:, :, 1] & bitsOf("tear")).any()
    # Folds are measured, so the earlier model has no say there; and it never adds a label.
    assert not (targets[:100, :, 1] & bitsOf("fold")).any() and not targets[..., 0].any()
    wild = maker.compose(tissue, 2.0, np.random.default_rng(0), untouched=True)
    assert wild.drawn == () and (wild.targets[..., 1] & bitsOf("tear", "stainDefect") != 0).all()


def test_requiredArtifactsAreDrawn(tissue: np.ndarray) -> None:
    tile = compositor().compose(tissue, 1.0, np.random.default_rng(0), require=("tear", "chatter"))
    assert set(tile.drawn) == {"tear", "chatter"}


def test_squeezedTissueIsDenserOnlyInItsBandAndNothingIsMirrored(tissue: np.ndarray) -> None:
    from frozenqc.multilabel.drawn import SqueezeGenerator

    dots = tissue.copy()
    for x in range(8, SIZE, 16):
        for y in range(8, SIZE, 16):
            cv2.circle(dots, (x, y), 2, (60, 30, 90), -1)
    whole = np.ones((SIZE, SIZE), bool)
    for seed in range(8):
        image, mask, _ = SqueezeGenerator(1.0).draw(dots, whole, np.random.default_rng(seed))
        dark = image[..., 0] < 110
        assert dark[mask].mean() > 1.15 * dark[~mask].mean()
        # The border keeps its own tissue, give or take what the wobble moves.
        assert np.abs(image[:3].astype(int) - dots[:3]).mean() < 45


def test_drawnStainDefectsAreStrongEnoughToSee(tissue: np.ndarray) -> None:
    from frozenqc.multilabel.drawn import VisibleStainDefectGenerator

    for seed in range(20):
        image, mask, _ = VisibleStainDefectGenerator(2.0).draw(
            tissue, np.ones((SIZE, SIZE), bool), np.random.default_rng(seed)
        )
        core = cv2.erode(mask.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
        if core.any():
            assert np.abs(image[core].astype(int) - tissue[core]).mean() > 6


def test_fastShapeOperationsGiveTheSameLabels() -> None:
    from frozenqc.artifactseg.cleanpool import measureVacuolation
    from frozenqc.multilabel.morphology import closeDisc, openDisc
    from frozenqc.multilabel.targets import sparseTissue

    rng = np.random.default_rng(0)
    noise = cv2.GaussianBlur(rng.normal(0, 1, (700, 700)).astype(np.float32), (0, 0), 6)
    mask = noise > -0.02
    for side in (5, 21, 61):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))
        for ours, operation in ((closeDisc, cv2.MORPH_CLOSE), (openDisc, cv2.MORPH_OPEN)):
            theirs = cv2.morphologyEx(mask.astype(np.uint8), operation, kernel) > 0
            assert (ours(mask, side) != theirs).mean() < 0.02
    for mpp in (0.5, 1.0):
        original = measureVacuolation(mask, mpp, CleanTileScreen())
        damaged, uncertain = sparseTissue(mask, mpp, CleanTileScreen())
        assert (damaged != original.damaged).mean() < 0.02 and (uncertain != original.uncertain).mean() < 0.02
