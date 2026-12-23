"""Domain data contracts for the frozen-section artifact model.

Purpose:
    Represent what is annotated, what is trained on, what is predicted and what
    is reported, as immutable records with pure derived accessors.

    Two of these carry more weight than the rest. :class:`AnnotationRegion` makes
    provenance a required field, so no label can enter the system without saying
    where it came from. :class:`SlideArtifactStatistics` is the per-WSI summary
    the downstream pipeline consumes, and it reports every class in the
    vocabulary including the ones that fired nowhere -- an absent class and a
    zero-area class read identically in a dictionary, and they are very different
    facts about a slide.

Responsibilities:
    Hold data and expose small pure accessors. No image analysis, no I/O and no
    serialisation format decisions.

Dependencies:
    Standard library, NumPy, and the artifactseg constants.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from frozenqc.artifactseg.constants import (
    ARTIFACT_CLASSES,
    CLASS_BACKGROUND,
    CLASS_COUNT,
    CLASS_NAMES,
    CLASS_TISSUE,
    IGNORE_INDEX,
    TEST_SET_PROVENANCES,
)


class AnnotationShape(Enum):
    """How a region's extent is described."""

    POLYGON = "polygon"
    RECTANGLE = "rectangle"
    MASK = "mask"


@dataclass(frozen=True, slots=True, eq=False)
class AnnotationRegion:
    """One labelled region on one slide.

    Equality is disabled because the payload may hold a NumPy mask; regions are
    compared by identity or by their fields explicitly, never by value.

    Coordinates are level-0 slide pixels throughout, whatever resolution the
    region was drawn at, so an annotation stays valid if the viewer's zoom, the
    tile size or the ladder ever changes. ``drawnAtMpp`` records the resolution
    it was actually drawn at, because a boundary traced at 4 um/px is not
    accurate to a micron and a metric computed as though it were would flatter
    the model.

    Attributes:
        slideId: Slide the region belongs to.
        classIndex: Class from :data:`CLASS_NAMES`.
        provenance: Where this label came from. Required; there is no default,
            because a label whose origin is unknown cannot be scored, filtered
            or defended.
        shape: How ``geometry`` should be read.
        geometry: For a polygon, an ``(N, 2)`` ``int32`` array of level-0
            ``(x, y)`` vertices. For a rectangle, a ``(2, 2)`` array of
            top-left and bottom-right. For a mask, a ``(2, 2)`` bounding box,
            with the mask itself in ``mask``.
        mask: Optional ``(h, w)`` boolean array for ``MASK`` regions, in the
            bounding box's own frame at ``drawnAtMpp``.
        drawnAtMpp: Resolution the region was delineated at.
        annotator: Who or what produced it.
        note: Free text, e.g. why a difficult region was called what it was.
    """

    slideId: str
    classIndex: int
    provenance: str
    shape: AnnotationShape
    geometry: np.ndarray
    drawnAtMpp: float
    annotator: str
    mask: np.ndarray | None = None
    note: str = ""

    @property
    def className(self) -> str:
        """Return the region's class name."""
        return CLASS_NAMES[self.classIndex]

    @property
    def bounds(self) -> tuple[int, int, int, int]:
        """Return the level-0 ``(x0, y0, x1, y1)`` bounding box of the region."""
        points = np.asarray(self.geometry, dtype=np.int64).reshape(-1, 2)
        return (
            int(points[:, 0].min()),
            int(points[:, 1].min()),
            int(points[:, 0].max()),
            int(points[:, 1].max()),
        )

    @property
    def isTestable(self) -> bool:
        """Return whether this region's provenance may supply a test-set pixel."""
        return self.provenance in TEST_SET_PROVENANCES


@dataclass(frozen=True, slots=True)
class SlideAnnotations:
    """Every region annotated on one slide.

    Attributes:
        slideId: The slide.
        patientId: Owning patient, carried so a split never has to re-derive it
            from a barcode at split time.
        regions: The regions, in the order they were created.
        nativeMpp: The slide's own level-0 resolution.
    """

    slideId: str
    patientId: str
    regions: tuple[AnnotationRegion, ...]
    nativeMpp: float

    @property
    def regionCount(self) -> int:
        """Return the number of annotated regions."""
        return len(self.regions)

    def classCounts(self) -> dict[str, int]:
        """Return how many regions carry each class, including classes at zero.

        Classes at zero are reported rather than omitted: "no fold was drawn" and
        "fold was never offered" look the same in a sparse dictionary and mean
        very different things when deciding whether a class is trainable.
        """
        counts = dict.fromkeys(CLASS_NAMES, 0)
        for region in self.regions:
            counts[region.className] += 1
        return counts

    def provenances(self) -> tuple[str, ...]:
        """Return the distinct provenances present, strongest first."""
        seen = {region.provenance for region in self.regions}
        return tuple(p for p in TEST_SET_PROVENANCES if p in seen) + tuple(
            sorted(seen - set(TEST_SET_PROVENANCES))
        )


@dataclass(frozen=True, slots=True)
class SyntheticRecipe:
    """Exactly what was composited into one tile, so it can be reproduced.

    Recorded per tile rather than per run because the generator is randomised:
    without the seed and the parameters, a synthetic training set cannot be
    regenerated, and a synthetic set that cannot be regenerated is not a
    reproducible experiment.

    Attributes:
        classIndex: The class that was injected.
        generator: Canonical name of the generator that drew it.
        seed: The seed that produced this instance.
        parameters: The generator's own parameters for this instance.
        areaFraction: Fraction of the tile the injected artifact covers.
    """

    classIndex: int
    generator: str
    seed: int
    parameters: dict[str, float]
    areaFraction: float

    @property
    def className(self) -> str:
        """Return the injected class's name."""
        return CLASS_NAMES[self.classIndex]


@dataclass(frozen=True, slots=True, eq=False)
class TileSample:
    """One training or evaluation tile with its label map.

    Attributes:
        slideId: Source slide.
        patientId: Source patient, so the loader can assert the split without a
            second lookup.
        x: Level-0 x of the tile's top-left corner.
        y: Level-0 y of the tile's top-left corner.
        mpp: Resolution the tile's pixels are at.
        image: ``(H, W, 3)`` ``uint8`` RGB.
        labels: ``(H, W)`` ``uint8`` class indices, with
            :data:`IGNORE_INDEX` where nothing has been stated.
        provenance: The strongest provenance contributing to this tile.
        recipes: Synthetic recipes applied, empty for a purely observed tile.
    """

    slideId: str
    patientId: str
    x: int
    y: int
    mpp: float
    image: np.ndarray
    labels: np.ndarray
    provenance: str
    recipes: tuple[SyntheticRecipe, ...] = ()

    @property
    def labelledFraction(self) -> float:
        """Return the fraction of pixels that carry a statement at all."""
        labels = np.asarray(self.labels)
        if labels.size == 0:
            return 0.0
        return float((labels != IGNORE_INDEX).mean())

    def classFractions(self) -> np.ndarray:
        """Return the ``(CLASS_COUNT,)`` share of *labelled* pixels per class.

        Normalised over labelled pixels rather than over the tile, so a sparsely
        annotated tile reports the composition of what was annotated instead of
        being dominated by the part nobody looked at.
        """
        labels = np.asarray(self.labels).ravel()
        stated = labels[labels != IGNORE_INDEX]
        fractions = np.zeros(CLASS_COUNT, dtype=np.float32)
        if stated.size == 0:
            return fractions
        counts = np.bincount(stated, minlength=CLASS_COUNT)[:CLASS_COUNT]
        return (counts / float(stated.size)).astype(np.float32)


@dataclass(frozen=True, slots=True)
class ArtifactRegionRecord:
    """One detected artifact region, addressable back on the slide.

    This is the record the downstream pipeline uses to retrieve the exact
    region, so it carries everything needed to reopen it without consulting any
    other file: the level-0 box, the resolution it was found at, and the
    resolution the pixels should be read at to see it as the model did.

    Attributes:
        slideId: Slide the region is on.
        classIndex: Predicted class.
        x: Level-0 x of the bounding box.
        y: Level-0 y of the bounding box.
        width: Bounding-box width in level-0 pixels.
        height: Bounding-box height in level-0 pixels.
        areaPixels: Region area in level-0 pixels.
        areaMicrons2: Region area in square microns, which is the comparable
            quantity across a cohort scanned at three resolutions.
        confidence: Mean predicted probability of the winning class over the
            region.
        minConfidence: Lowest per-pixel probability in the region, so a region
            that is confident on average but ragged at its edge can be told from
            one that is uniformly certain.
        detectedAtMpp: Ladder resolution the region was decided at.
        nativeMpp: The slide's own resolution.
        maskRle: Run-length encoding of the region mask within its bounding box,
            at ``detectedAtMpp``. Run-length rather than a dense array because a
            slide can carry thousands of regions and the dense form would
            dominate the output size.
    """

    slideId: str
    classIndex: int
    x: int
    y: int
    width: int
    height: int
    areaPixels: int
    areaMicrons2: float
    confidence: float
    minConfidence: float
    detectedAtMpp: float
    nativeMpp: float
    maskRle: tuple[int, ...] = ()

    @property
    def className(self) -> str:
        """Return the region's class name."""
        return CLASS_NAMES[self.classIndex]

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        """Return the level-0 ``(x, y, width, height)`` bounding box."""
        return (self.x, self.y, self.width, self.height)


@dataclass(frozen=True, slots=True)
class ClassBurden:
    """How much of one slide's tissue one artifact class affects.

    Attributes:
        classIndex: The class.
        areaPixels: Affected area in level-0 pixels.
        areaMicrons2: Affected area in square microns.
        fractionOfTissue: Affected area over total tissue area.
        regionCount: Number of connected regions.
        meanConfidence: Mean winning-class probability over the affected area.
        name: The class's name when it belongs to a vocabulary other than this
            module's -- the unified map's, through ``computeStatistics``. Empty
            means this module's vocabulary, which is every existing caller.
    """

    classIndex: int
    areaPixels: int
    areaMicrons2: float
    fractionOfTissue: float
    regionCount: int
    meanConfidence: float
    name: str = ""

    @property
    def className(self) -> str:
        """Return the class's name."""
        return self.name or CLASS_NAMES[self.classIndex]


@dataclass(frozen=True, slots=True)
class SlideArtifactStatistics:
    """The per-WSI summary the rest of the platform consumes.

    Attributes:
        slideId: The slide.
        patientId: Owning patient.
        nativeMpp: The slide's own resolution.
        laddersRun: Which ladder levels actually ran. A slide scanned at
            2.0 um/px cannot supply the fine level without a digital zoom, so
            this says what was measured rather than implying all three.
        tissueAreaPixels: Total tissue area at level 0.
        tissueAreaMicrons2: Total tissue area in square microns.
        burdens: Per-class burden, one entry for every artifact class including
            those at zero.
        uncertainFractionOfTissue: Share of tissue whose prediction fell below
            the confidence floor.
        processingSeconds: Wall-clock time for the whole slide.
        resolutionLimited: The slide is scanned coarser than the model was fitted
            at, so every number above it is out of distribution and must not be
            read as a measurement. Twenty of this cohort's 1097 slide files are
            2.004 um/px against a model fitted at 0.5; on one of them the output
            was 47% bubbleEdge and 37% outOfFocus at confidence 0.9, which is
            upsampled blur being read as defocus.
    """

    slideId: str
    patientId: str
    nativeMpp: float
    laddersRun: tuple[str, ...]
    tissueAreaPixels: int
    tissueAreaMicrons2: float
    burdens: tuple[ClassBurden, ...]
    uncertainFractionOfTissue: float
    processingSeconds: float
    resolutionLimited: bool = False

    @property
    def artifactAreaPixels(self) -> int:
        """Return the total area affected by any artifact class."""
        return sum(burden.areaPixels for burden in self.burdens)

    @property
    def artifactBurden(self) -> float:
        """Return affected tissue area over total tissue area.

        The transparent research metric, defined once here so a figure and a CSV
        cannot disagree about it. Classes can overlap only if the segmentation is
        multi-label; it is not -- a pixel wins one class -- so this sum is a
        partition and cannot exceed one.
        """
        if self.tissueAreaPixels <= 0:
            return 0.0
        return float(self.artifactAreaPixels) / float(self.tissueAreaPixels)

    def burdenOf(self, className: str) -> ClassBurden | None:
        """Return the burden record for one class, or ``None`` if not present."""
        for burden in self.burdens:
            if burden.className == className:
                return burden
        return None


@dataclass(frozen=True, slots=True, eq=False)
class SlidePrediction:
    """Everything one slide's inference produced.

    Attributes:
        statistics: The summary.
        classMap: ``(H, W)`` ``uint8`` class indices at ``outputMpp``.
        confidence: ``(H, W)`` ``uint8`` winning-class probability, quantised to
            0-255. Quantised rather than float because the cohort's full float
            probability maps would not fit on the disk this runs on, and the
            quantisation step is 1/255 of a probability, far below the noise in
            the prediction itself.
        probabilities: Optional ``(C, H, W)`` ``uint8`` per-class probabilities,
            written only when explicitly requested.
        regions: The detected regions.
        tissue: ``(H, W)`` boolean tissue mask at ``outputMpp``. Carried because
            every honest rendering of a prediction needs it: confidence over bare
            glass is not a finding, and an overlay that hatches the whole
            background as uncertain buries the tissue it was drawn to show.
        outputMpp: Resolution the maps are at.
        scale: Level-0 pixels per output pixel.
        rawClassMap: The class map before any post-processing, retained so a
            post-processing rule can always be audited against what it removed.
    """

    statistics: SlideArtifactStatistics
    classMap: np.ndarray
    confidence: np.ndarray
    regions: tuple[ArtifactRegionRecord, ...]
    outputMpp: float
    scale: float
    tissue: np.ndarray | None = None
    probabilities: np.ndarray | None = None
    rawClassMap: np.ndarray | None = None

    @property
    def slideId(self) -> str:
        """Return the slide identifier."""
        return self.statistics.slideId


@dataclass(frozen=True, slots=True)
class ClassMetrics:
    """Pixel-level metrics for one class.

    Attributes:
        classIndex: The class.
        support: Ground-truth pixels of this class in the evaluated set.
        dice: Sorensen-Dice coefficient.
        iou: Intersection over union.
        precision: Positive predictive value.
        recall: Sensitivity.
        specificity: True-negative rate.
        f1: Harmonic mean of precision and recall.
    """

    classIndex: int
    support: int
    dice: float
    iou: float
    precision: float
    recall: float
    specificity: float
    f1: float

    @property
    def className(self) -> str:
        """Return the class's name."""
        return CLASS_NAMES[self.classIndex]

    @property
    def isSupported(self) -> bool:
        """Return whether the class appeared at all in the ground truth.

        A class with no support has no metric, only a division by zero dressed
        up as a number. Reports must show it as untested rather than as 0.0.
        """
        return self.support > 0


@dataclass(frozen=True, slots=True)
class SegmentationReport:
    """The full metric panel over an evaluated split.

    Attributes:
        split: Which split was evaluated.
        provenance: The provenance of the ground truth it was measured against.
        tileCount: Tiles evaluated.
        slideCount: Slides evaluated.
        perClass: One entry per class in vocabulary order.
        confusion: ``(C, C)`` confusion matrix over labelled pixels.
    """

    split: str
    provenance: str
    tileCount: int
    slideCount: int
    perClass: tuple[ClassMetrics, ...]
    confusion: np.ndarray = field(default_factory=lambda: np.zeros((CLASS_COUNT, CLASS_COUNT)))

    def macroDice(self, supportedOnly: bool = True) -> float:
        """Return the macro-averaged Dice.

        Args:
            supportedOnly: Average only over classes that actually appear in the
                ground truth. Averaging over absent classes silently rewards a
                model for the classes nobody tested, which is the commonest way
                a macro score is inflated.

        Returns:
            The mean Dice, or 0.0 when nothing qualifies.
        """
        entries = [
            metric
            for metric in self.perClass
            if metric.classIndex in ARTIFACT_CLASSES and (metric.isSupported or not supportedOnly)
        ]
        if not entries:
            return 0.0
        return float(sum(metric.dice for metric in entries) / len(entries))

    def untestedClasses(self) -> tuple[str, ...]:
        """Return the classes with no ground-truth support, in vocabulary order."""
        return tuple(
            metric.className
            for metric in self.perClass
            if not metric.isSupported and metric.classIndex not in (CLASS_BACKGROUND, CLASS_TISSUE)
        )
