"""Tests for the frozen-section artifact segmentation module.

The invariants worth protecting here are not mostly about numerical accuracy --
that is what validation measures -- but about the things that would make a good
number meaningless: unstated pixels leaking into the loss, provenances mixing
silently, a split that is not disjoint, a seam in the reassembly, a class
vocabulary that drifts between two files.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from frozenqc.artifact import constants as pipelineConstants
from frozenqc.artifactseg.augment import (
    EXCLUDED_TRANSFORMS,
    AugmentationPolicy,
    TileAugmenter,
    describePolicy,
)
from frozenqc.artifactseg.cleanpool import CleanTileMiner, CleanTileScreen
from frozenqc.artifactseg.constants import (
    ABOVE_SECTION_CLASSES,
    ARTIFACT_CLASSES,
    CLASS_BACKGROUND,
    CLASS_COLOURS,
    CLASS_COUNT,
    CLASS_FOLD,
    CLASS_ICE_CRYSTAL,
    CLASS_LABELS,
    CLASS_MARKING_DYE,
    CLASS_NAMES,
    CLASS_TEAR,
    CLASS_TISSUE,
    FIELD_CLASSES,
    IGNORE_INDEX,
    LABEL_PRIORITY,
    PROVENANCE_EXPERT,
    PROVENANCE_MODEL,
    PROVENANCE_ORDER,
    PROVENANCE_SYNTHETIC,
    TEST_SET_PROVENANCES,
    classIndex,
    strongestProvenance,
)
from frozenqc.artifactseg.detector import pipelineMapping, unrepresentableClasses
from frozenqc.artifactseg.losses import SegmentationLoss, inverseSqrtWeights
from frozenqc.artifactseg.metrics import ConfusionAccumulator, perClassMetrics, regionMetrics
from frozenqc.artifactseg.models import AnnotationRegion, AnnotationShape, SlideAnnotations
from frozenqc.artifactseg.raster import rasteriseRegions
from frozenqc.artifactseg.regions import (
    computeStatistics,
    decodeRle,
    encodeRle,
    extractRegions,
    removeSmallComponents,
)
from frozenqc.artifactseg.split import ArtifactSplitter, siteOf
from frozenqc.artifactseg.store import AnnotationStore, ArtifactSegStoreError, CleanPoolStore
from frozenqc.artifactseg.synthetic import (
    DEFAULT_CLASS_WEIGHTS,
    ArtifactCompositor,
    CompositionPolicy,
    availableGenerators,
    buildGenerators,
)
from frozenqc.artifactseg.tiling import BandedCanvas, cosineWindow, planTiles
from frozenqc.core.exceptions import DataIntegrityError, ResearchPlatformError


def makeTile(seed: int = 0, size: int = 256) -> np.ndarray:
    """Return a plausible H&E-ish tile: pink tissue with darker nuclei."""
    rng = np.random.default_rng(seed)
    tile = np.zeros((size, size, 3), dtype=np.uint8)
    tile[..., 0] = 210
    tile[..., 1] = 150
    tile[..., 2] = 190
    nuclei = rng.random((size, size)) < 0.06
    tile[nuclei] = (110, 60, 140)
    return tile


# --------------------------------------------------------------------------- #
# Vocabulary                                                                    #
# --------------------------------------------------------------------------- #


def test_classVocabularyIsInternallyConsistent() -> None:
    assert len(CLASS_NAMES) == CLASS_COUNT
    assert len(set(CLASS_NAMES)) == CLASS_COUNT
    assert set(CLASS_LABELS) == set(CLASS_NAMES)
    assert set(CLASS_COLOURS) == set(CLASS_NAMES)
    assert CLASS_NAMES[CLASS_BACKGROUND] == "background"
    assert CLASS_NAMES[CLASS_TISSUE] == "tissue"


def test_labelPriorityCoversEveryClassExactlyOnce() -> None:
    # An overlap resolved by a priority table that omits a class would silently
    # fall through to whichever mask was written last.
    assert sorted(LABEL_PRIORITY) == list(range(CLASS_COUNT))


def test_artifactClassesExcludeBackgroundAndTissue() -> None:
    assert CLASS_BACKGROUND not in ARTIFACT_CLASSES
    assert CLASS_TISSUE not in ARTIFACT_CLASSES
    assert len(ARTIFACT_CLASSES) == CLASS_COUNT - 2


def test_fieldClassesAreArtifacts() -> None:
    assert set(FIELD_CLASSES).issubset(set(ARTIFACT_CLASSES))


def test_classIndexRaisesOnUnknownName() -> None:
    # Defaulting would relabel an artifact as bare glass.
    with pytest.raises(KeyError):
        classIndex("notAClass")


def test_ignoreIndexCannotCollideWithAClass() -> None:
    assert IGNORE_INDEX >= CLASS_COUNT
    assert IGNORE_INDEX <= 255


# --------------------------------------------------------------------------- #
# Provenance                                                                    #
# --------------------------------------------------------------------------- #


def test_strongestProvenancePrefersExpert() -> None:
    assert strongestProvenance((PROVENANCE_MODEL, PROVENANCE_EXPERT)) == PROVENANCE_EXPERT


def test_strongestProvenanceRejectsEmptyAndUnknown() -> None:
    with pytest.raises(ValueError):
        strongestProvenance(())
    with pytest.raises(ValueError):
        strongestProvenance(("invented",))


def test_onlyHumanProvenancesMaySupplyATestSet() -> None:
    # The whole scientific standing of the evaluation rests on this line.
    assert PROVENANCE_SYNTHETIC not in TEST_SET_PROVENANCES
    assert PROVENANCE_MODEL not in TEST_SET_PROVENANCES
    assert set(TEST_SET_PROVENANCES).issubset(set(PROVENANCE_ORDER))


# --------------------------------------------------------------------------- #
# Synthetic generation                                                          #
# --------------------------------------------------------------------------- #


def test_everyGeneratorProducesAWellFormedMask() -> None:
    tile = makeTile()
    tissue = np.zeros(tile.shape[:2], dtype=bool)
    tissue[32:224, 32:224] = True
    aboveSection = {CLASS_NAMES[index] for index in ABOVE_SECTION_CLASSES}
    for name, generator in buildGenerators(0.5).items():
        image, mask, _ = generator.draw(tile.copy(), tissue, np.random.default_rng(7))
        assert image.shape == tile.shape, name
        assert image.dtype == np.uint8, name
        assert mask.shape == tile.shape[:2], name
        if name not in aboveSection:
            # A statement about the section cannot exist off the section. The
            # contaminant classes are exempt: a hair really does cross onto the
            # glass, and so does a bubble.
            assert not bool((mask & ~tissue).any()), name


def test_generatorsAreReproducibleFromTheirSeed() -> None:
    # A synthetic training set that cannot be regenerated is not an experiment.
    tile = makeTile(3)
    tissue = np.ones(tile.shape[:2], dtype=bool)
    generator = buildGenerators(0.5)["iceCrystal"]
    first = generator.draw(tile.copy(), tissue, np.random.default_rng(11))
    second = generator.draw(tile.copy(), tissue, np.random.default_rng(11))
    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])


def test_registryCoversEveryArtifactClassItClaims() -> None:
    available = set(availableGenerators())
    assert available == set(DEFAULT_CLASS_WEIGHTS)
    assert available.issubset({CLASS_NAMES[index] for index in ARTIFACT_CLASSES})


def test_buildGeneratorsRefusesAnUnknownClass() -> None:
    with pytest.raises(KeyError):
        buildGenerators(0.5, classes=("notAClass",))


def test_compositorLabelsEveryPixelAndNeverIgnores() -> None:
    tile = makeTile(5)
    compositor = ArtifactCompositor(
        buildGenerators(0.5), CompositionPolicy(DEFAULT_CLASS_WEIGHTS, 1, 3, cleanFraction=0.0)
    )
    result = compositor.compose(tile, np.random.default_rng(2))
    # Synthetic tiles are fully stated: the source tile was chosen as clean, so
    # everything not drawn on is a positive claim of tissue or background.
    assert not bool((result.labels == IGNORE_INDEX).any())
    assert set(np.unique(result.labels)).issubset(set(range(CLASS_COUNT)))


def test_compositorCanProduceACleanTile() -> None:
    tile = makeTile(6)
    compositor = ArtifactCompositor(
        buildGenerators(0.5), CompositionPolicy(DEFAULT_CLASS_WEIGHTS, 1, 2, cleanFraction=1.0)
    )
    result = compositor.compose(tile, np.random.default_rng(4))
    assert result.recipes == ()
    assert set(np.unique(result.labels)).issubset({CLASS_BACKGROUND, CLASS_TISSUE})


def test_compositorRecordsARecipePerDrawnArtifact() -> None:
    tile = makeTile(8)
    compositor = ArtifactCompositor(
        buildGenerators(0.5), CompositionPolicy({"tear": 1.0}, 1, 1, cleanFraction=0.0)
    )
    result = compositor.compose(tile, np.random.default_rng(1))
    for recipe in result.recipes:
        assert recipe.className in CLASS_NAMES
        assert recipe.seed >= 0
        assert 0.0 <= recipe.areaFraction <= 1.0


# --------------------------------------------------------------------------- #
# Clean-tile mining                                                             #
# --------------------------------------------------------------------------- #


def makeMiner(**overrides: float) -> CleanTileMiner:
    return CleanTileMiner(CleanTileScreen(**overrides), 0.30, 0.20, 0.90)


def test_minerRejectsATileThatIsMostlyGlass() -> None:
    tile = np.full((256, 256, 3), 245, dtype=np.uint8)
    tile[:40, :40] = (120, 70, 150)
    reason, _ = makeMiner().screenTile(tile, 0.5)
    assert reason == "offSection"


def test_minerBlamesInkOnInkNotOnCoverage() -> None:
    # Ink is excluded from the tissue mask, so it lowers coverage too. Reporting
    # "offSection" for an inked tile is true and useless.
    tile = makeTile(9)
    tile[:, :80] = (10, 130, 130)  # saturated teal: outside the H&E hue band
    reason, _ = makeMiner().screenTile(tile, 0.5)
    assert reason == "ink"


def test_minerMeasurementsAreInRange() -> None:
    measured = makeMiner().measure(makeTile(10), 0.5)
    for key in ("coverage", "tissueFraction", "vacuoleFraction", "inkFraction", "darkFraction"):
        assert 0.0 <= measured[key] <= 1.0, key
    assert measured["focusScore"] >= 0.0


def test_minerRejectionIsFirstFailureNotAllFailures() -> None:
    # The report exists to say why a slide contributed nothing; a tile off the
    # section will also fail focus, and that is not the reason.
    tile = np.full((256, 256, 3), 250, dtype=np.uint8)
    reason, _ = makeMiner().screenTile(tile, 0.5)
    assert reason == "offSection"


# --------------------------------------------------------------------------- #
# Rasterisation                                                                 #
# --------------------------------------------------------------------------- #


def makeRegion(classIdx: int, box: tuple[int, int, int, int], provenance: str = PROVENANCE_EXPERT):
    x0, y0, x1, y1 = box
    return AnnotationRegion(
        slideId="S",
        classIndex=classIdx,
        provenance=provenance,
        shape=AnnotationShape.RECTANGLE,
        geometry=np.asarray([[x0, y0], [x1, y1]], dtype=np.int32),
        drawnAtMpp=0.5,
        annotator="test",
    )


def test_unannotatedPixelsAreIgnoredNotBackground() -> None:
    # The single most important line in sparse-annotation training.
    labels = rasteriseRegions([makeRegion(CLASS_FOLD, (10, 10, 40, 40))], (0, 0), (64, 64), 1.0)
    assert labels[0, 0] == IGNORE_INDEX
    assert labels[20, 20] == CLASS_FOLD


def test_overlapsResolveByPriorityNotByDrawingOrder() -> None:
    box = (0, 0, 40, 40)
    forward = rasteriseRegions(
        [makeRegion(CLASS_ICE_CRYSTAL, box), makeRegion(CLASS_MARKING_DYE, box)],
        (0, 0),
        (48, 48),
        1.0,
    )
    reverse = rasteriseRegions(
        [makeRegion(CLASS_MARKING_DYE, box), makeRegion(CLASS_ICE_CRYSTAL, box)],
        (0, 0),
        (48, 48),
        1.0,
    )
    assert np.array_equal(forward, reverse)
    # Dye occludes; ice crystal does not. Dye wins.
    assert forward[10, 10] == CLASS_MARKING_DYE


def test_rasterisationHonoursTheTileOriginAndScale() -> None:
    # A 40 level-0 pixel region read at scale 2 covers 20 tile pixels, so it
    # fills the top-left quarter of a 40-pixel tile and nothing beyond it.
    labels = rasteriseRegions(
        [makeRegion(CLASS_TEAR, (100, 100, 140, 140))], (100, 100), (40, 40), 2.0
    )
    assert labels[0, 0] == CLASS_TEAR
    assert labels[19, 19] == CLASS_TEAR
    assert labels[39, 39] == IGNORE_INDEX


def test_regionsOutsideTheTileAreSkipped() -> None:
    labels = rasteriseRegions(
        [makeRegion(CLASS_FOLD, (5000, 5000, 5100, 5100))], (0, 0), (64, 64), 1.0
    )
    assert bool((labels == IGNORE_INDEX).all())


# --------------------------------------------------------------------------- #
# Split                                                                         #
# --------------------------------------------------------------------------- #


def makePatients() -> tuple[str, ...]:
    return tuple(
        f"TCGA-{site}-{index:04d}"
        for site in ("02", "06", "12", "19", "32", "76")
        for index in range(10)
    )


def test_siteOfReadsTheBarcodeAndRefusesRubbish() -> None:
    assert siteOf("TCGA-02-0001") == "02"
    with pytest.raises(DataIntegrityError):
        siteOf("nonsense")


def test_splitIsDisjointAndHoldsSitesOut() -> None:
    split = ArtifactSplitter(42, 0.2, 0.15, ("32", "76")).split(makePatients())
    split.assertDisjoint()
    split.assertSitesHeldOut()
    assert set(split.testExternal) == {p for p in makePatients() if siteOf(p) in {"32", "76"}}
    for name in ("train", "validation", "testInternal"):
        assert all(siteOf(p) not in {"32", "76"} for p in split.of(name))


def test_splitIsStratifiedSoEverySiteReachesEveryInternalArm() -> None:
    split = ArtifactSplitter(7, 0.2, 0.2, ()).split(makePatients())
    counts = split.siteCounts()
    for name in ("train", "validation", "testInternal"):
        assert set(counts[name]) == {"02", "06", "12", "19", "32", "76"}, name


def test_splitIsDeterministicInItsSeed() -> None:
    first = ArtifactSplitter(3, 0.2, 0.2, ("32",)).split(makePatients())
    second = ArtifactSplitter(3, 0.2, 0.2, ("32",)).split(makePatients())
    assert first.train == second.train


def test_splitRefusesFractionsThatLeaveNoTrainingPatients() -> None:
    with pytest.raises(DataIntegrityError):
        ArtifactSplitter(1, 0.6, 0.5, ()).split(makePatients())


def test_splitOfUnknownNameRaises() -> None:
    split = ArtifactSplitter(1, 0.2, 0.2, ()).split(makePatients())
    with pytest.raises(KeyError):
        split.of("nope")


# --------------------------------------------------------------------------- #
# Tiling and reassembly                                                         #
# --------------------------------------------------------------------------- #


def test_tilePlanEndsFlushWithTheImageEdge() -> None:
    plan = planTiles(1300, 900, 512, 0.25)
    assert plan.xs[-1] + plan.tileSize == 1300
    assert plan.ys[-1] + plan.tileSize == 900


def test_tilePlanHandlesAnImageSmallerThanOneTile() -> None:
    plan = planTiles(100, 80, 512, 0.25)
    assert plan.xs == (0,) and plan.ys == (0,)


def test_tilePlanRefusesAnAbsurdOverlap() -> None:
    with pytest.raises(ResearchPlatformError):
        planTiles(1000, 1000, 512, 0.95)


def test_cosineWindowFallsToZeroAtTheBorder() -> None:
    window = cosineWindow(64)
    assert window[0, 0] < 0.01
    assert window[32, 32] > 0.9


def test_reassemblyOfAConstantFieldHasNoSeam() -> None:
    # If a seam existed anywhere it would appear as a value that is not the
    # constant, at a tile boundary.
    plan = planTiles(1300, 900, 512, 0.25)
    canvas = BandedCanvas(plan, classCount=3)
    tile = np.zeros((3, 512, 512), dtype=np.float32)
    tile[1] = 0.8
    tile[0] = 0.15
    tile[2] = 0.05
    for rowIndex, _ in enumerate(plan.ys):
        canvas.addRow(rowIndex, [(x, tile) for x in plan.xs])
    classMap, confidence, _ = canvas.finish()
    assert set(np.unique(classMap)) == {1}
    assert int(confidence.max()) - int(confidence.min()) <= 1


def test_bandedCanvasRefusesOutOfOrderRows() -> None:
    plan = planTiles(1300, 900, 512, 0.25)
    canvas = BandedCanvas(plan, classCount=3)
    tile = np.zeros((3, 512, 512), dtype=np.float32)
    with pytest.raises(ResearchPlatformError):
        canvas.addRow(1, [(0, tile)])


# --------------------------------------------------------------------------- #
# Loss                                                                          #
# --------------------------------------------------------------------------- #


def test_lossIgnoresUnstatedPixels() -> None:
    torch = pytest.importorskip("torch")
    loss = SegmentationLoss("crossEntropy", classCount=4)
    logits = torch.zeros(1, 4, 8, 8)
    logits[:, 2] = 10.0
    stated = torch.full((1, 8, 8), 2, dtype=torch.long)
    mixed = stated.clone()
    mixed[:, :4] = IGNORE_INDEX
    # The ignored half is wrong-free by construction, so ignoring it cannot make
    # the loss worse; if it were counted as class 255 the call would raise.
    assert float(loss(logits, mixed)) == pytest.approx(float(loss(logits, stated)), abs=1e-5)


def test_lossOnAFullyUnstatedBatchIsZeroAndDifferentiable() -> None:
    torch = pytest.importorskip("torch")
    loss = SegmentationLoss("compound", classCount=4)
    logits = torch.zeros(1, 4, 8, 8, requires_grad=True)
    targets = torch.full((1, 8, 8), IGNORE_INDEX, dtype=torch.long)
    value = loss(logits, targets)
    value.backward()
    assert float(value.detach()) == 0.0
    assert logits.grad is not None


def test_everyLossVariantRunsAndIsFinite() -> None:
    torch = pytest.importorskip("torch")
    logits = torch.randn(2, CLASS_COUNT, 16, 16)
    targets = torch.randint(0, CLASS_COUNT, (2, 16, 16))
    for name in ("crossEntropy", "dice", "focal", "tversky", "focalTversky", "compound"):
        value = float(SegmentationLoss(name)(logits, targets))
        assert np.isfinite(value), name


def test_unknownLossIsRefused() -> None:
    with pytest.raises(ResearchPlatformError):
        SegmentationLoss("notALoss")


def test_inverseSqrtWeightsAreNormalisedAndFavourRareClasses() -> None:
    counts = np.asarray([1000, 1000, 10] + [100] * (CLASS_COUNT - 3))
    weights = inverseSqrtWeights(counts)
    assert weights.mean() == pytest.approx(1.0, abs=1e-5)
    assert weights[2] > weights[0]
    # Square root, not inverse frequency: the rare class is favoured by about
    # ten, not a hundred.
    assert weights[2] / weights[0] == pytest.approx(10.0, rel=0.05)


def test_absentClassGetsAFiniteWeight() -> None:
    counts = np.zeros(CLASS_COUNT, dtype=np.int64)
    counts[1] = 10_000
    assert np.isfinite(inverseSqrtWeights(counts)).all()


# --------------------------------------------------------------------------- #
# Metrics                                                                       #
# --------------------------------------------------------------------------- #


def test_confusionSkipsIgnoredPixels() -> None:
    accumulator = ConfusionAccumulator(classCount=4)
    truth = np.asarray([[0, 1], [IGNORE_INDEX, IGNORE_INDEX]])
    accumulator.update(truth, np.asarray([[0, 1], [3, 3]]))
    assert accumulator.matrix.sum() == 2


def test_confusionRefusesMismatchedShapes() -> None:
    accumulator = ConfusionAccumulator(classCount=4)
    with pytest.raises(ValueError):
        accumulator.update(np.zeros((4, 4)), np.zeros((2, 2)))


def test_perfectPredictionGivesDiceOne() -> None:
    accumulator = ConfusionAccumulator(classCount=4)
    truth = np.asarray([[0, 1], [2, 3]])
    accumulator.update(truth, truth)
    for metric in accumulator.perClass():
        assert metric.dice == pytest.approx(1.0)


def test_anUntestedClassIsMarkedUntestedNotZero() -> None:
    confusion = np.zeros((4, 4), dtype=np.int64)
    confusion[0, 0] = 10
    metrics = perClassMetrics(confusion)
    assert metrics[0].isSupported
    assert not metrics[3].isSupported


def test_regionMetricsCountComponentsNotPixels() -> None:
    truth = np.zeros((64, 64), dtype=np.uint8)
    truth[4:20, 4:20] = CLASS_TEAR
    truth[40:56, 40:56] = CLASS_TEAR
    predicted = np.zeros_like(truth)
    predicted[4:20, 4:20] = CLASS_TEAR
    result = regionMetrics(truth, predicted, CLASS_TEAR)
    assert result.trueRegions == 2
    assert result.detectedRegions == 1
    assert result.detectionRate == pytest.approx(0.5)


# --------------------------------------------------------------------------- #
# Regions and statistics                                                        #
# --------------------------------------------------------------------------- #


def test_rleRoundTrips() -> None:
    rng = np.random.default_rng(0)
    mask = rng.random((17, 23)) > 0.6
    assert np.array_equal(decodeRle(encodeRle(mask), mask.shape), mask)


def test_rleRoundTripsAMaskThatStartsTrue() -> None:
    mask = np.ones((4, 4), dtype=bool)
    assert np.array_equal(decodeRle(encodeRle(mask), mask.shape), mask)


def test_smallComponentsAreRemovedAndCounted() -> None:
    classMap = np.full((64, 64), CLASS_TISSUE, dtype=np.uint8)
    classMap[0:2, 0:2] = CLASS_TEAR
    classMap[20:50, 20:50] = CLASS_TEAR
    cleaned, removed = removeSmallComponents(classMap, minAreaPixels=100)
    assert cleaned[0, 0] == CLASS_TISSUE
    assert cleaned[30, 30] == CLASS_TEAR
    assert removed["tear"] == 1


def test_postProcessingLeavesTissueIslandsAlone() -> None:
    # A small island of tissue inside an artifact is an observation; removing it
    # would inflate the burden rather than clean it.
    classMap = np.full((32, 32), CLASS_TEAR, dtype=np.uint8)
    classMap[15:17, 15:17] = CLASS_TISSUE
    cleaned, _ = removeSmallComponents(classMap, minAreaPixels=100)
    assert cleaned[15, 15] == CLASS_TISSUE


def test_statisticsReportEveryClassIncludingThoseAtZero() -> None:
    classMap = np.full((32, 32), CLASS_TISSUE, dtype=np.uint8)
    classMap[:8, :8] = CLASS_ICE_CRYSTAL
    tissue = np.ones_like(classMap, dtype=bool)
    statistics = computeStatistics(
        slideId="S",
        patientId="P",
        classMap=classMap,
        confidence=np.full(classMap.shape, 200, dtype=np.uint8),
        tissue=tissue,
        outputMpp=1.0,
        scale=2.0,
        nativeMpp=0.5,
        laddersRun=("screen",),
        confidenceFloor=0.5,
        seconds=1.0,
    )
    assert len(statistics.burdens) == len(ARTIFACT_CLASSES)
    ice = statistics.burdenOf("iceCrystal")
    assert ice is not None and ice.fractionOfTissue == pytest.approx(64 / 1024)
    assert statistics.burdenOf("chatter").fractionOfTissue == 0.0
    assert statistics.artifactBurden == pytest.approx(64 / 1024)


def test_extractedRegionsCarryLevelZeroCoordinates() -> None:
    classMap = np.full((64, 64), CLASS_TISSUE, dtype=np.uint8)
    classMap[10:30, 10:30] = CLASS_TEAR
    regions = extractRegions(
        slideId="S",
        classMap=classMap,
        confidence=np.full(classMap.shape, 128, dtype=np.uint8),
        outputMpp=1.0,
        scale=2.0,
        nativeMpp=0.5,
    )
    assert len(regions) == 1
    assert regions[0].x == 20 and regions[0].y == 20
    assert regions[0].areaMicrons2 == pytest.approx(400.0)
    assert regions[0].className == "tear"


# --------------------------------------------------------------------------- #
# Pipeline detector mapping                                                     #
# --------------------------------------------------------------------------- #


def test_pipelineMappingCoversEveryClass() -> None:
    mapping = pipelineMapping()
    assert set(mapping) == set(CLASS_NAMES)
    assert set(mapping.values()).issubset(set(pipelineConstants.CLASS_NAMES))


def test_unrepresentableClassesAreNamedAndMapToTissue() -> None:
    # The loss is real; the point is that it is stated rather than hidden.
    mapping = pipelineMapping()
    lost = unrepresentableClasses()
    assert set(lost) == {"chatter", "compression", "bloodPooling", "stainDefect"}
    for name in lost:
        assert mapping[name] == "tissue"


def test_frozenSegIsARegisteredPipelineMethod() -> None:
    assert "frozenseg" in pipelineConstants.SUPPORTED_METHODS


# --------------------------------------------------------------------------- #
# Stores                                                                        #
# --------------------------------------------------------------------------- #


def test_annotationStoreRoundTrips(tmp_path: Path) -> None:
    store = AnnotationStore(tmp_path)
    annotations = SlideAnnotations(
        slideId="S1",
        patientId="P1",
        regions=(makeRegion(CLASS_FOLD, (0, 0, 10, 10)),),
        nativeMpp=0.5,
    )
    store.write(annotations)
    loaded = store.load("S1")
    assert loaded is not None
    assert loaded.regionCount == 1
    assert loaded.regions[0].className == "fold"
    assert loaded.regions[0].provenance == PROVENANCE_EXPERT


def test_annotationStoreAccumulatesRatherThanReplacing(tmp_path: Path) -> None:
    store = AnnotationStore(tmp_path)
    base = SlideAnnotations("S1", "P1", (makeRegion(CLASS_FOLD, (0, 0, 5, 5)),), 0.5)
    store.write(base)
    store.append(SlideAnnotations("S1", "P1", (makeRegion(CLASS_TEAR, (6, 6, 9, 9)),), 0.5))
    loaded = store.load("S1")
    assert loaded is not None and loaded.regionCount == 2


def test_annotationStoreRefusesAnUnknownProvenance(tmp_path: Path) -> None:
    store = AnnotationStore(tmp_path)
    store.write(SlideAnnotations("S1", "P1", (makeRegion(CLASS_FOLD, (0, 0, 5, 5)),), 0.5))
    path = tmp_path / "artifactseg" / "annotations" / "S1.json"
    path.write_text(path.read_text(encoding="utf-8").replace('"expert"', '"invented"'), "utf-8")
    with pytest.raises(ArtifactSegStoreError):
        store.load("S1")


def test_annotationClassCountsIncludeZeros(tmp_path: Path) -> None:
    annotations = SlideAnnotations("S1", "P1", (makeRegion(CLASS_FOLD, (0, 0, 5, 5)),), 0.5)
    counts = annotations.classCounts()
    assert counts["fold"] == 1
    assert counts["tear"] == 0
    assert set(counts) == set(CLASS_NAMES)


def test_cleanPoolStoreIgnoresAnEntryFromAnotherFingerprint(tmp_path: Path) -> None:
    CleanPoolStore(tmp_path, "fingerprintA").write("S1", "P1", 0.5, 0.5, ({"x": 0, "y": 0},), {}, 1)
    assert CleanPoolStore(tmp_path, "fingerprintA").load("S1") is not None
    # A different screen means a different definition of "clean"; blending the
    # two in one pool would make the training set two datasets.
    assert CleanPoolStore(tmp_path, "fingerprintB").load("S1") is None


# --------------------------------------------------------------------------- #
# Augmentation                                                                  #
# --------------------------------------------------------------------------- #


def test_augmentationNeverInventsALabel() -> None:
    augmenter = TileAugmenter(AugmentationPolicy(probability=1.0))
    labels = np.full((64, 64), CLASS_TISSUE, dtype=np.uint8)
    image = makeTile(12, 64)
    for seed in range(20):
        _, augmented = augmenter.apply(image, labels, np.random.default_rng(seed))
        # Only the original class or "nobody looked" may appear; a rotation must
        # not fill the corners with an invented background.
        assert set(np.unique(augmented)).issubset({CLASS_TISSUE, IGNORE_INDEX})


def test_augmentationPreservesShapeAndDtype() -> None:
    augmenter = TileAugmenter(AugmentationPolicy(probability=1.0))
    image = makeTile(13, 64)
    labels = np.full((64, 64), CLASS_TISSUE, dtype=np.uint8)
    out, augmented = augmenter.apply(image, labels, np.random.default_rng(0))
    assert out.shape == image.shape and out.dtype == np.uint8
    assert augmented.shape == labels.shape and augmented.dtype == np.uint8


def test_excludedTransformsAreDocumentedWithTheClassTheyWouldForge() -> None:
    # "We did not use them" has to be a recorded decision, not an oversight.
    assert "gaussianBlur" in EXCLUDED_TRANSFORMS
    assert "elasticDeformation" in EXCLUDED_TRANSFORMS
    for reason in EXCLUDED_TRANSFORMS.values():
        assert reason.strip()
    described = describePolicy(AugmentationPolicy())
    assert set(described["excluded"]) == set(EXCLUDED_TRANSFORMS)


def test_cleanPoolDistinguishesExaminedFromContributing(tmp_path: Path) -> None:
    # Mining examines every slide and most of this cohort gives nothing back, so
    # "has a record" and "has a tile" are different populations. A split built on
    # the first overstates the trainable cohort -- measured, 415 patients against
    # 338 -- and fills the held-out arms with patients that cannot be scored.
    store = CleanPoolStore(tmp_path, "fingerprint")
    store.write("withTiles", "P1", 0.5, 0.5, ({"x": 0, "y": 0},), {}, 10)
    store.write("examinedOnly", "P2", 0.5, 0.5, (), {"vacuolated": 10}, 10)
    assert set(store.slideIds()) == {"withTiles", "examinedOnly"}
    assert set(store.slideIdsWithTiles()) == {"withTiles"}


def test_anExaminedSlideWithNoTilesIsStillARecordNotAMiss(tmp_path: Path) -> None:
    # "Examined and empty" is a genuine result about that slide, so it must not
    # read as "never mined" -- otherwise every re-run re-examines it forever.
    store = CleanPoolStore(tmp_path, "fingerprint")
    store.write("empty", "P1", 0.5, 0.5, (), {"vacuolated": 240}, 240)
    payload = store.load("empty")
    assert payload is not None
    assert payload["accepted"] == 0
    assert payload["rejections"]["vacuolated"] == 240


# --------------------------------------------------------------------------- #
# Read planning and post-processing at whole-slide scale
# --------------------------------------------------------------------------- #
def test_refinePlanCollapsesToAGridWhenTheScreenFiresEverywhere() -> None:
    # The ladder assumes a minority of tissue needs the fine pass. When the model
    # flags most of it, tiling each component's bounding box separately explodes:
    # measured on one 40x slide, 72.3% flagged produced 43466 reads where a
    # disjoint grid covers the whole slide in 176. Overlapping bounding boxes
    # also re-read the same pixels, which the grid cannot do.
    from frozenqc.artifactseg.inference import InferenceSettings, SlideArtifactSegmenter

    settings = InferenceSettings(screenMpp=2.0, candidateMpp=1.0, fineMpp=0.5, tileSize=64)
    # A speckled mask: many small components interleaved across the slide.
    flags = np.zeros((512, 512), dtype=bool)
    flags[::4, ::4] = True
    boxes = SlideArtifactSegmenter._boxesOf(
        SlideArtifactSegmenter.__new__(SlideArtifactSegmenter),
        flags,
        screenScale=4.0,
        nativeMpp=0.5,
        settings=settings,
    )
    components = int(cv2.connectedComponentsWithStats(flags.astype(np.uint8), 8)[0]) - 1
    assert components > 10_000
    assert len(boxes) < components / 100
    # Grid cells are disjoint: no level-0 pixel is read twice.
    assert len(set(boxes)) == len(boxes)
    origins = [(x, y) for x, y, _, _ in boxes]
    assert len(set(origins)) == len(origins)


def test_refinePlanStaysTightWhenOnlyASmallRegionIsFlagged() -> None:
    # The grid must not replace per-component boxes when the flags are sparse and
    # local -- refining a whole cell for one small artifact would throw away the
    # saving the ladder exists for.
    from frozenqc.artifactseg.inference import InferenceSettings, SlideArtifactSegmenter

    settings = InferenceSettings(screenMpp=2.0, candidateMpp=1.0, fineMpp=0.5, tileSize=64)
    flags = np.zeros((512, 512), dtype=bool)
    flags[100:120, 100:120] = True
    boxes = SlideArtifactSegmenter._boxesOf(
        SlideArtifactSegmenter.__new__(SlideArtifactSegmenter),
        flags,
        screenScale=4.0,
        nativeMpp=0.5,
        settings=settings,
    )
    assert len(boxes) == 1
    _, _, width, height = boxes[0]
    # Tight around the flagged square (20 screen px x 4), not a whole grid cell.
    assert width <= 100 and height <= 100


def test_smallComponentRemovalDoesNotAllocateTheMapManyTimesOver() -> None:
    # `np.isin` promotes to int64 and builds intermediates the size of the whole
    # map: on a 404-megapixel class map it asked for 3.01 GiB and raised, losing a
    # slide whose screen had already been paid for. A label-indexed lookup table
    # answers the same question in one pass.
    from frozenqc.artifactseg.constants import CLASS_ICE_CRYSTAL, CLASS_TISSUE
    from frozenqc.artifactseg.regions import removeSmallComponents

    classMap = np.full((256, 256), CLASS_TISSUE, dtype=np.uint8)
    classMap[10:14, 10:14] = CLASS_ICE_CRYSTAL  # 16 px, below the floor
    classMap[100:150, 100:150] = CLASS_ICE_CRYSTAL  # 2500 px, kept
    cleaned, removed = removeSmallComponents(classMap, minAreaPixels=100)
    assert cleaned[11, 11] == CLASS_TISSUE
    assert cleaned[120, 120] == CLASS_ICE_CRYSTAL
    assert removed["iceCrystal"] == 1


def test_smallComponentRemovalKeepsEverythingWhenNothingIsSmall() -> None:
    from frozenqc.artifactseg.constants import CLASS_ICE_CRYSTAL, CLASS_TISSUE
    from frozenqc.artifactseg.regions import removeSmallComponents

    classMap = np.full((64, 64), CLASS_TISSUE, dtype=np.uint8)
    classMap[10:40, 10:40] = CLASS_ICE_CRYSTAL
    cleaned, removed = removeSmallComponents(classMap, minAreaPixels=100)
    assert removed == {}
    assert np.array_equal(cleaned, classMap)


def test_aSlideCoarserThanTrainingIsMarkedOutOfDistribution() -> None:
    # Twenty of this cohort's 1097 slide files are scanned at 2.004 um/px against
    # a model fitted at 0.5. On one of them the output was 47% bubbleEdge and 37%
    # outOfFocus at confidence 0.9 -- upsampled blur read as defocus. The number
    # is not salvageable, so the file has to say so; a log line does not survive
    # into whatever reads the summary later.
    from frozenqc.artifactseg.constants import CLASS_TISSUE
    from frozenqc.artifactseg.regions import computeStatistics, statisticsToDict

    classMap = np.full((32, 32), CLASS_TISSUE, dtype=np.uint8)
    confidence = np.full((32, 32), 230, dtype=np.uint8)
    tissue = np.ones((32, 32), dtype=bool)
    record = computeStatistics(
        slideId="S1",
        patientId="P1",
        classMap=classMap,
        confidence=confidence,
        tissue=tissue,
        outputMpp=1.0,
        scale=2.0,
        nativeMpp=2.004,
        laddersRun=("screen", "candidate"),
        confidenceFloor=0.5,
        seconds=1.0,
        resolutionLimited=True,
    )
    assert record.resolutionLimited is True
    assert statisticsToDict(record)["resolutionLimited"] is True


def test_aNormallyScannedSlideIsNotMarkedLimited() -> None:
    from frozenqc.artifactseg.constants import CLASS_TISSUE
    from frozenqc.artifactseg.regions import computeStatistics, statisticsToDict

    record = computeStatistics(
        slideId="S1",
        patientId="P1",
        classMap=np.full((32, 32), CLASS_TISSUE, dtype=np.uint8),
        confidence=np.full((32, 32), 230, dtype=np.uint8),
        tissue=np.ones((32, 32), dtype=bool),
        outputMpp=1.0,
        scale=2.0,
        nativeMpp=0.5037,
        laddersRun=("screen", "candidate", "fine"),
        confidenceFloor=0.5,
        seconds=1.0,
    )
    assert record.resolutionLimited is False
    assert statisticsToDict(record)["resolutionLimited"] is False


def test_hatchDoesNotAllocateCoordinateGridsTheSizeOfTheImage() -> None:
    # `np.mgrid[:h, :w]` builds two int64 arrays the full size of the image: on a
    # 21384 x 44944 map that is 7.16 GiB each, and it raised mid-cohort AFTER the
    # slide had already been segmented. Broadcasting two 1-D ranges touches the
    # same pixels and allocates only the boolean result.
    from frozenqc.artifactseg.visualize import hatch

    image = np.zeros((64, 96, 3), dtype=np.uint8)
    mask = np.zeros((64, 96), dtype=bool)
    mask[10:40, 10:40] = True
    result = hatch(image, mask)
    assert result.shape == image.shape
    # Hatched inside the mask, untouched outside it.
    assert (result[mask] != 0).any()
    assert (result[~mask] == 0).all()


def test_hatchOnAnEmptyMaskLeavesTheImageAlone() -> None:
    from frozenqc.artifactseg.visualize import hatch

    image = np.full((16, 16, 3), 200, dtype=np.uint8)
    assert np.array_equal(hatch(image, np.zeros((16, 16), dtype=bool)), image)


def test_reviewImagesRenderAtTheRequestedSizeNotTheMapSize() -> None:
    # At map resolution the largest slides here compose 961-megapixel PNGs that no
    # viewer opens. These are review pictures; maps.npz holds the real data.
    from frozenqc.artifactseg.constants import CLASS_ICE_CRYSTAL, CLASS_TISSUE
    from frozenqc.artifactseg.visualize import artifactOnly, confidenceMap

    classMap = np.full((400, 600), CLASS_TISSUE, dtype=np.uint8)
    classMap[100:300, 100:300] = CLASS_ICE_CRYSTAL
    uncertain = np.zeros((400, 600), dtype=bool)
    uncertain[350:390, 20:60] = True
    picture = artifactOnly(classMap, uncertain, size=(150, 100))
    assert picture.shape == (100, 150, 3)

    confidence = np.full((400, 600), 200, dtype=np.uint8)
    tissue = np.ones((400, 600), dtype=bool)
    assert confidenceMap(confidence, tissue, size=(150, 100)).shape == (100, 150, 3)


def test_downsampledClassMapStaysALabelRatherThanAnAverage() -> None:
    # Nearest neighbour, not interpolation: the average of two class indices is a
    # third class, and a review picture that invents one is worse than useless.
    from frozenqc.artifactseg.constants import CLASS_ICE_CRYSTAL, CLASS_TEAR, CLASS_TISSUE
    from frozenqc.artifactseg.visualize import artifactOnly, classPalette

    classMap = np.full((200, 200), CLASS_TISSUE, dtype=np.uint8)
    classMap[:100] = CLASS_ICE_CRYSTAL
    classMap[100:] = CLASS_TEAR
    picture = artifactOnly(classMap, size=(50, 50))
    palette = classPalette()
    present = {tuple(colour) for colour in picture.reshape(-1, 3)}
    allowed = {
        tuple(palette[CLASS_ICE_CRYSTAL]),
        tuple(palette[CLASS_TEAR]),
        (255, 255, 255),
    }
    assert present <= allowed


def test_screenOnlyMapsAreStoredAtTheResolutionActuallyMeasured(tmp_path: Path) -> None:
    # Without the fine pass every output pixel is the screen's own answer
    # upsampled nearest-neighbour, so storing at candidateMpp writes four bytes
    # where the measurement supports one. Measured on this cohort: 214-291 MB a
    # slide, ~204 GB over 815 slides, on a disk with 125 GB free.
    from frozenqc.artifactseg.artifacts import PredictionWriter

    prediction = _makePrediction(laddersRun=("screen", "candidate"))
    writer = PredictionWriter(tmp_path, "run", screenMpp=2.0)
    slideDir = writer.write(prediction, thumbnail=None, writeImages=False)
    with np.load(slideDir / "maps.npz") as maps:
        assert maps["classMap"].shape == (16, 16)  # halved from 32x32
        assert float(maps["mpp"]) == pytest.approx(2.0)
        assert float(maps["scale"]) == pytest.approx(4.0)


def test_mapsAreKeptWholeWhereverTheFinePassContributed(tmp_path: Path) -> None:
    # Fine-pass pixels are real measurements at the assembled resolution and must
    # never be sampled away.
    from frozenqc.artifactseg.artifacts import PredictionWriter

    prediction = _makePrediction(laddersRun=("screen", "candidate", "fine"))
    writer = PredictionWriter(tmp_path, "run", screenMpp=2.0)
    slideDir = writer.write(prediction, thumbnail=None, writeImages=False)
    with np.load(slideDir / "maps.npz") as maps:
        assert maps["classMap"].shape == (32, 32)
        assert float(maps["mpp"]) == pytest.approx(1.0)


def test_reductionIsExactNotLossy(tmp_path: Path) -> None:
    # The upsample was nearest neighbour, so sampling back down at the same
    # integer factor must recover the screen's pixels bit for bit.
    import cv2

    from frozenqc.artifactseg.artifacts import PredictionWriter

    screen = np.arange(16 * 16, dtype=np.uint8).reshape(16, 16) % 15
    upsampled = cv2.resize(screen, (32, 32), interpolation=cv2.INTER_NEAREST)
    prediction = _makePrediction(laddersRun=("screen", "candidate"), classMap=upsampled)
    slideDir = PredictionWriter(tmp_path, "run", screenMpp=2.0).write(
        prediction, thumbnail=None, writeImages=False
    )
    with np.load(slideDir / "maps.npz") as maps:
        assert np.array_equal(maps["classMap"], screen)


def _makePrediction(laddersRun: tuple, classMap: np.ndarray | None = None):
    """Build a minimal prediction for the writer tests."""
    from frozenqc.artifactseg.constants import CLASS_TISSUE
    from frozenqc.artifactseg.models import SlideArtifactStatistics, SlidePrediction

    if classMap is None:
        classMap = np.full((32, 32), CLASS_TISSUE, dtype=np.uint8)
    statistics = SlideArtifactStatistics(
        slideId="S1",
        patientId="P1",
        nativeMpp=0.5,
        laddersRun=laddersRun,
        tissueAreaPixels=1024,
        tissueAreaMicrons2=1024.0,
        burdens=(),
        uncertainFractionOfTissue=0.0,
        processingSeconds=1.0,
    )
    return SlidePrediction(
        statistics=statistics,
        classMap=classMap,
        confidence=np.full(classMap.shape, 200, dtype=np.uint8),
        regions=(),
        outputMpp=1.0,
        scale=2.0,
        tissue=np.ones(classMap.shape, dtype=bool),
    )


def test_artifactOnlyDrawsNothingOutsideTheTissueMask() -> None:
    # Measured on TCGA-02-0011-01B-01-BS1, whose tissue is 13.5% of the frame:
    # the ungated picture painted 91.4% of it, against a reported burden of 78%
    # of tissue. The statistics were right and the picture disagreed with them,
    # which reads as a broken model rather than a broken renderer.
    from frozenqc.artifactseg.constants import CLASS_MARKING_DYE, CLASS_TISSUE
    from frozenqc.artifactseg.visualize import artifactOnly

    classMap = np.full((200, 200), CLASS_MARKING_DYE, dtype=np.uint8)
    classMap[50:150, 50:150] = CLASS_TISSUE
    tissue = np.zeros((200, 200), dtype=bool)
    tissue[40:160, 40:160] = True

    ungated = artifactOnly(classMap)
    gated = artifactOnly(classMap, tissue=tissue)
    painted = (gated != 255).any(axis=-1)

    assert painted[~tissue].sum() == 0, "painted bare glass"
    assert painted.sum() < (ungated != 255).any(axis=-1).sum()
    # Only the ring of dye that lies inside the mask survives.
    assert painted[40:50, 40:160].all()


def test_artifactOnlyResizesTheTissueMaskWithTheClassMap() -> None:
    # The mask arrives at map resolution and the picture is rendered small; if
    # only one of them is resized the gate lands in the wrong place.
    from frozenqc.artifactseg.constants import CLASS_TEAR
    from frozenqc.artifactseg.visualize import artifactOnly

    classMap = np.full((400, 400), CLASS_TEAR, dtype=np.uint8)
    tissue = np.zeros((400, 400), dtype=bool)
    tissue[:200] = True

    picture = artifactOnly(classMap, size=(100, 100), tissue=tissue)
    painted = (picture != 255).any(axis=-1)
    assert picture.shape == (100, 100, 3)
    assert painted[:50].all() and not painted[50:].any()


def test_predictionMapsCarryTheTissueMaskTheStatisticsWereMeasuredIn(tmp_path) -> None:
    # Every number in summary.json is measured inside this mask. A reader that
    # re-derives one from the thumbnail gets a slightly different mask and cannot
    # reproduce the figures.
    from frozenqc.artifactseg.artifacts import PredictionWriter

    prediction = _makePrediction(("screen",))
    slideDir = PredictionWriter(tmp_path, "exp", screenMpp=0.0).write(
        prediction, thumbnail=None, writeImages=False
    )
    with np.load(slideDir / "maps.npz") as stored:
        assert "tissue" in stored
        assert stored["tissue"].shape == stored["classMap"].shape
        assert np.array_equal(stored["tissue"].astype(bool), prediction.tissue)


def test_cohortSummaryExcludesResolutionLimitedSlides(tmp_path) -> None:
    # Their numbers exist so the fact is visible, not because they mean anything:
    # one such slide read 95.72% burden with 47% bubbleEdge at confidence 0.91,
    # which was upsampling blur being read as defocus. Averaging them into a
    # cohort median publishes a figure the per-slide files each declare unusable.
    # Measured on this cohort, including them moved the median 11.4% -> 10.8%.
    from frozenqc.artifactseg.artifacts import CohortSummaryWriter

    usable = tuple(_statistics(f"U{i}", "P1", 0.10, False) for i in range(9))
    limited = (_statistics("L1", "P2", 0.96, True),)
    csvPath, markdownPath = CohortSummaryWriter(tmp_path, "run").write(usable + limited)

    report = markdownPath.read_text(encoding="utf-8")
    assert "9** usable" in report
    assert "1** excluded as resolution-limited" in report
    assert "10.0%" in report, "median should be the usable slides' 10%, not pulled by the 96%"
    assert "96" not in report.split("## Excluded")[0]
    assert "P2" in report.split("## Excluded")[1]

    rows = csvPath.read_text(encoding="utf-8").splitlines()
    assert "resolutionLimited" in rows[0]
    flags = [row.split(",")[rows[0].split(",").index("resolutionLimited")] for row in rows[1:]]
    assert flags.count("1") == 1 and flags.count("0") == 9


def test_cohortSummaryRefusesToInventABurdenWhenEverySlideIsLimited(tmp_path) -> None:
    from frozenqc.artifactseg.artifacts import CohortSummaryWriter

    limited = tuple(_statistics(f"L{i}", "P1", 0.9, True) for i in range(3))
    _, markdownPath = CohortSummaryWriter(tmp_path, "run").write(limited)
    report = markdownPath.read_text(encoding="utf-8")
    assert "No burden can be reported" in report
    assert "90" not in report


def _statistics(slideId: str, patientId: str, burden: float, limited: bool):
    """Build a statistics record with one class carrying the whole burden."""
    from frozenqc.artifactseg.constants import CLASS_BUBBLE_EDGE
    from frozenqc.artifactseg.models import ClassBurden, SlideArtifactStatistics

    return SlideArtifactStatistics(
        slideId=slideId,
        patientId=patientId,
        nativeMpp=2.004 if limited else 0.5,
        laddersRun=("screen",),
        tissueAreaPixels=1000,
        tissueAreaMicrons2=1000.0,
        burdens=(
            ClassBurden(
                classIndex=CLASS_BUBBLE_EDGE,
                areaPixels=int(1000 * burden),
                areaMicrons2=1000.0 * burden,
                fractionOfTissue=burden,
                regionCount=1,
                meanConfidence=0.91,
            ),
        ),
        uncertainFractionOfTissue=0.0,
        processingSeconds=1.0,
        resolutionLimited=limited,
    )


def test_importingAnnotationsChangesTheExperimentId(tmp_path, monkeypatch) -> None:
    # Annotations decide the fitted weights as surely as the loss does. Without
    # them in the fingerprint, a run fitted on 598 annotated tiles overwrote the
    # checkpoint of the run that was not, under an id describing neither -- and
    # that id, unet-effnetb0_57f7ddded1bb, is the one every published cohort
    # number was produced under.
    from frozenqc.artifactseg.factory import annotationFingerprint, experimentId
    from frozenqc.artifactseg.models import AnnotationRegion, AnnotationShape, SlideAnnotations
    from frozenqc.artifactseg.store import AnnotationStore

    config = _configWithCache(tmp_path, monkeypatch)
    bare = experimentId(config)
    assert annotationFingerprint(config) == "none"

    store = AnnotationStore(tmp_path)
    store.write(
        SlideAnnotations(
            slideId="S1",
            patientId="P1",
            regions=(
                AnnotationRegion(
                    slideId="S1",
                    classIndex=1,
                    provenance="assisted",
                    shape=AnnotationShape.POLYGON,
                    geometry=np.array([[0, 0], [10, 0], [10, 10]], dtype=np.int32),
                    drawnAtMpp=0.5,
                    annotator="test",
                ),
            ),
            nativeMpp=0.5,
        )
    )
    annotated = experimentId(config)
    assert annotated != bare, "importing labels left the experiment id unchanged"
    assert annotationFingerprint(config) != "none"


def test_anUnannotatedRunKeepsTheIdentifierItAlwaysHad(tmp_path, monkeypatch) -> None:
    # Absent rather than "none" in the mapping, so adding this field did not
    # rename every historical run and make published results untraceable.
    from frozenqc.artifactseg.factory import experimentFingerprint

    config = _configWithCache(tmp_path, monkeypatch)
    digest = experimentFingerprint(config)
    # An empty annotation directory is not the same as an annotation: creating
    # one must not move the fingerprint either.
    (tmp_path / "artifactseg" / "annotations").mkdir(parents=True, exist_ok=True)
    assert experimentFingerprint(config) == digest


def _configWithCache(tmp_path, monkeypatch):
    """Return the project config with its cache pointed at a temp directory."""
    import dataclasses
    from pathlib import Path

    from frozenqc.config.service import loadConfig

    config = loadConfig(Path("configs/default.yaml"), None)
    return dataclasses.replace(config, paths=dataclasses.replace(config.paths, cacheDir=tmp_path))
