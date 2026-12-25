"""Typed, immutable configuration.

Purpose:
    Everything tunable, validated once when the program starts. Parsing lives in
    :mod:`frozenqc.config.service`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from frozenqc.core.constants import MAX_THUMBNAIL_MAX_SIZE
from frozenqc.core.exceptions import ConfigurationError
from frozenqc.data.slides import SlideRoot
from frozenqc.multilabel.voids import VoidParameters


@dataclass(frozen=True, slots=True)
class PathsConfig:
    """Filesystem locations.

    Attributes:
        slideRoots: Where the slides are. Read by address, never copied.
        cacheDir: Reusable intermediate results of this project.
        outputsDir: Generated results.
        checkpointsDir: Training checkpoints.
        logsDir: Log files.
        priorProjectDir: Optional root of the project this work continues from.
            Read once by ``frozenqc import-prior`` and never written to.
    """

    slideRoots: tuple[SlideRoot, ...]
    cacheDir: Path
    outputsDir: Path
    checkpointsDir: Path
    logsDir: Path
    priorProjectDir: Path | None = None


@dataclass(frozen=True, slots=True)
class ComputeConfig:
    """Throughput settings. None of them changes a result.

    Attributes:
        qcReadWorkers: Threads decoding the bands of one slide.
    """

    qcReadWorkers: int = 4

    def __post_init__(self) -> None:
        if self.qcReadWorkers < 1:
            raise ConfigurationError("compute.qcReadWorkers must be >= 1.")


def _validateThumbnailMaxSize(value: int, name: str) -> None:
    """Check a thumbnail longest-side setting against the supported range.

    Args:
        value: The configured longest side, in pixels.
        name: Dotted config key, used in the error message.

    Raises:
        ConfigurationError: If ``value`` is outside ``[1, MAX_THUMBNAIL_MAX_SIZE]``.
    """
    if value < 1:
        raise ConfigurationError(f"{name} must be >= 1.")
    if value > MAX_THUMBNAIL_MAX_SIZE:
        raise ConfigurationError(
            f"{name} must be <= {MAX_THUMBNAIL_MAX_SIZE}, got {value}. Thumbnails are "
            f"downsampled slide overviews; {MAX_THUMBNAIL_MAX_SIZE}px already costs ~200 MB "
            f"per image, and larger values buy no detail the slide pyramid can serve."
        )


@dataclass(frozen=True, slots=True)
class TissueConfig:
    """Tissue-detection options.

    Tissue is found by optical density with slide-marking ink held out of the
    threshold; the ``marker*`` values define what counts as ink. See
    :mod:`frozenqc.preprocessing.tissue` for why saturation was abandoned.

    Attributes:
        maskMaxSize: Longest-side size (pixels) of the image the mask is computed
            on; smaller is faster and coarser.
        medianBlurKernel: Odd kernel size for median blur (``0`` disables it).
        morphKernelSize: Kernel size for morphological open/close.
        minComponentAreaFraction: Connected components smaller than this fraction
            of the mask area are removed.
        markerSaturation: Saturation floor, in ``[0, 1]``, above which a pixel in
            the non-H&E hue band counts as coloured ink.
        markerBlackValue: Value ceiling, in ``[0, 1]``, below which a pixel counts
            as an opaque dark flood.
        glassValue: Value ceiling, in ``[0, 1]``, above which a pixel is bare
            glass and can be neither ink nor tissue.
    """

    maskMaxSize: int
    medianBlurKernel: int
    morphKernelSize: int
    minComponentAreaFraction: float
    markerSaturation: float
    markerBlackValue: float
    glassValue: float

    def __post_init__(self) -> None:
        _validateThumbnailMaxSize(self.maskMaxSize, "tissue.maskMaxSize")
        if self.morphKernelSize < 1:
            raise ConfigurationError("tissue.morphKernelSize must be >= 1.")
        if not 0.0 <= self.minComponentAreaFraction < 1.0:
            raise ConfigurationError("tissue.minComponentAreaFraction must be in [0, 1).")
        for name, value in (
            ("markerSaturation", self.markerSaturation),
            ("markerBlackValue", self.markerBlackValue),
            ("glassValue", self.glassValue),
        ):
            if not 0.0 <= value <= 1.0:
                raise ConfigurationError(f"tissue.{name} must be in [0, 1].")
        if self.markerBlackValue >= self.glassValue:
            raise ConfigurationError(
                "tissue.markerBlackValue must be below tissue.glassValue; "
                "dark ink and bare glass cannot overlap."
            )


_OPTIMIZER_CHOICES: frozenset[str] = frozenset({"adamw", "sgd", "lion", "lamb"})


_SCHEDULER_CHOICES: frozenset[str] = frozenset(
    {"none", "cosine", "warmup_cosine", "onecycle", "plateau", "polynomial"}
)


@dataclass(frozen=True, slots=True)
class OptimizerConfig:
    """Optimizer configuration.

    Attributes:
        name: Optimizer name (``"adamw"``, ``"sgd"``, ``"lion"`` or ``"lamb"``).
        learningRate: Base learning rate.
        weightDecay: Decoupled weight-decay coefficient.
        momentum: Momentum factor (used by SGD).
        beta1: First moment decay (Adam-family and Lion).
        beta2: Second moment decay (Adam-family and LAMB).
    """

    name: str
    learningRate: float
    weightDecay: float
    momentum: float
    beta1: float
    beta2: float

    def __post_init__(self) -> None:
        if self.name not in _OPTIMIZER_CHOICES:
            raise ConfigurationError(
                f"optimizer.name must be one of {sorted(_OPTIMIZER_CHOICES)}, got {self.name!r}."
            )
        if self.learningRate <= 0.0:
            raise ConfigurationError("optimizer.learningRate must be > 0.")
        if self.weightDecay < 0.0:
            raise ConfigurationError("optimizer.weightDecay must be >= 0.")
        if not 0.0 <= self.momentum < 1.0:
            raise ConfigurationError("optimizer.momentum must be in [0, 1).")
        if not 0.0 < self.beta1 < 1.0 or not 0.0 < self.beta2 < 1.0:
            raise ConfigurationError("optimizer.beta1 and optimizer.beta2 must be in (0, 1).")


@dataclass(frozen=True, slots=True)
class SchedulerConfig:
    """Learning-rate scheduler configuration.

    Attributes:
        name: Scheduler name (``"none"``, ``"cosine"``, ``"warmup_cosine"``,
            ``"onecycle"``, ``"plateau"`` or ``"polynomial"``).
        warmupEpochs: Number of linear-warmup epochs (warmup schedulers only).
        minLrRatio: Final learning rate as a fraction of the base rate.
        plateauPatience: Epochs without improvement before ``plateau`` reduces LR.
        plateauFactor: Multiplicative LR reduction factor for ``plateau``.
        polyPower: Polynomial decay power for ``polynomial``.
    """

    name: str
    warmupEpochs: int
    minLrRatio: float
    plateauPatience: int
    plateauFactor: float
    polyPower: float

    def __post_init__(self) -> None:
        if self.name not in _SCHEDULER_CHOICES:
            raise ConfigurationError(
                f"scheduler.name must be one of {sorted(_SCHEDULER_CHOICES)}, got {self.name!r}."
            )
        if self.warmupEpochs < 0:
            raise ConfigurationError("scheduler.warmupEpochs must be >= 0.")
        if not 0.0 <= self.minLrRatio <= 1.0:
            raise ConfigurationError("scheduler.minLrRatio must be in [0, 1].")
        if self.plateauPatience < 0:
            raise ConfigurationError("scheduler.plateauPatience must be >= 0.")
        if not 0.0 < self.plateauFactor < 1.0:
            raise ConfigurationError("scheduler.plateauFactor must be in (0, 1).")
        if self.polyPower <= 0.0:
            raise ConfigurationError("scheduler.polyPower must be > 0.")


@dataclass(frozen=True, slots=True)
class ReproducibilityConfig:
    """Global reproducibility configuration.

    Attributes:
        seed: Global random seed.
        deterministic: Whether to request deterministic algorithms.
    """

    seed: int
    deterministic: bool


@dataclass(frozen=True, slots=True)
class ArtifactSegConfig:
    """This project's own frozen-section artifact segmentation model.

    Distinct from ``artifact``, which selects and thresholds a *detector*. This
    section describes a model this project trains from its own slides: how the
    clean pool is mined, what the synthetic engine draws, how the split is cut,
    which architecture is fitted, and how a whole slide is then inferred.

    Attributes:
        enabled: Master switch for the stage.
        checkpoint: Checkpoint the pipeline detector loads. Empty means the
            detector is unavailable and ``artifact.method: frozenseg`` will fail
            with that message rather than silently falling back.
        screenMpp: Resolution the whole slide is screened at. 2.0 is an exact
            native pyramid read for the 86% of this cohort scanned at 20x; every
            finer resolution forces a level-0 decode and costs 2.7 times as much.
        candidateMpp: Resolution suspicious regions are refined at.
        fineMpp: Resolution flagged regions are finally segmented at.
        tileSize: Tile side length, in pixels, at every ladder level.
        overlap: Fraction of a tile shared with its neighbour during inference.
            Never zero for segmentation: an artifact at a tile boundary is seen
            only at the edge of a receptive field.
        poolTilesPerSlide: Most clean tiles taken from any one slide. Caps the
            contribution of the handful of unusually intact slides that would
            otherwise dominate the pool.
        poolWorkers: Slides mined concurrently. ``0`` derives a value from the
            machine, which is the right default: whole slides are independent, so
            the pass is embarrassingly parallel, and mining one at a time leaves
            most of a modern machine idle. The derived value leaves headroom --
            each concurrent slide holds a screening image and a band buffer, so
            memory, not cores, is usually the binding constraint.
        poolScreenMpp: Resolution the mining pass locates candidates at.
            Deliberately coarser than ``screenMpp``: mining only has to find
            *where* to look, and the decision is made at ``fineMpp`` regardless.
            Measured, the difference is large -- a whole-slide read costs 10.1 s
            at 2.0 um/px and 2.1 s at 4.0, and the mask arithmetic over it is
            four times cheaper again, which over 815 slides is the difference
            between roughly nineteen hours and six.
        poolCoarseMicrons: Side length, in microns, of the coarse screening
            window used to locate candidates before confirming them at
            ``fineMpp``.
        poolStrideFraction: Coarse stride as a fraction of the coarse window.
        minCoverage: Share of a tile that must lie inside the section footprint.
        maxVacuoleFraction: Share of the footprint allowed below
            ``vacuoleSolidDensity``. This used to be the boundary between normal
            intercellular space and ice-crystal damage, set near the cohort's
            15th percentile -- which drew every training canvas from the
            least-vacuolated 7.6% of the cohort and, since the compositor then
            called the remaining vacuolation ``tissue``, taught the model that
            this cohort's commonest defect is normal. Freezing damage is labelled
            now, so what is left for this threshold is only whether enough intact
            tissue remains to composite into, and it is permissive.
        vacuoleSolidDensity: Local tissue density below which the section counts
            as freezing-damaged. Fitted to 360 blind judgements rather than
            chosen from a quantile; see
            ``docs/DATA_PROTOCOL.md``.
        vacuoleUncertainDensity: Density above which the section counts as
            intact. Between the two the pixels are labelled ignore, because the
            boundary between normal frozen intercellular space and freezing
            damage is a clinical judgement nobody on this project has made.
        vacuoleOpeningMicrons: Opening radius applied to the damaged mask, so a
            field of freezing damage is labelled and isolated speckle is not.
        maxInkFraction: Share of a clean tile allowed to be marker or dye.
        minFocusScore: Contrast-normalised high-frequency floor for a clean tile.
        maxDarkFraction: Share of a clean tile allowed to be very dark.
        maxSaturationOutliers: Share allowed outside the H&E hue band.
        syntheticCleanFraction: Share of training tiles left entirely clean, so
            the model sees normal tissue and does not learn that every tile
            contains something.
        syntheticMinArtifacts: Fewest artifacts composited into a damaged tile.
        syntheticMaxArtifacts: Most artifacts composited into a damaged tile.
        splitSeed: Seed for the patient split.
        validationFraction: Share of internal patients used for selection.
        internalTestFraction: Share of internal patients held out.
        externalSites: Tissue source sites reserved wholly for the external test
            arm. Artifact prevalence tracks the laboratory hard in this cohort --
            teal dye is 48% of TCGA-02 slides and 0% of TCGA-28 -- so without a
            site-held-out arm a good score may only mean the model learned which
            laboratory a slide came from.
        architecture: Which registered network to fit.
        pretrained: Initialise encoders from ImageNet.
        loss: Which loss to use.
        classWeighting: Derive per-class weights from measured pixel counts.
        crossEntropyWeight: Weight of the cross-entropy term in the compound.
        diceWeight: Weight of the Dice term in the compound.
        focalTverskyWeight: Weight of the focal-Tversky term in the compound.
        focalGamma: Focusing exponent of the focal loss.
        tverskyAlpha: False-positive penalty. Below ``tverskyBeta`` deliberately:
            a missed defect passes bad tissue downstream, a false positive only
            discards good tissue.
        tverskyBeta: False-negative penalty.
        focalTverskyGamma: Focusing exponent of focal Tversky.
        epochs: Maximum training epochs.
        batchSize: Tiles per forward pass.
        accumulation: Forward passes per optimiser step.
        numWorkers: Dataloader worker processes.
        amp: Mixed precision on CUDA.
        precision: Autocast precision.
        device: Compute device.
        gradClipNorm: Maximum gradient norm; 0 disables clipping.
        earlyStoppingPatience: Epochs without improvement before stopping.
        seed: Base seed for every random source in the stage.
        validateEvery: Epochs between validation passes.
        augmentRotationDegrees: Maximum free rotation.
        augmentScaleJitter: Maximum relative scale change.
        augmentBrightnessJitter: Maximum additive brightness shift.
        augmentContrastJitter: Maximum multiplicative contrast change.
        augmentStainJitter: Maximum relative H and E concentration perturbation.
            Past roughly 0.25 this becomes the ``stainDefect`` class.
        augmentProbability: Chance of applying each bounded transform.
        confidenceFloor: Winning-class probability below which a pixel is flagged
            uncertain rather than trusted.
        minRegionMicrons2: Smallest connected region kept after post-processing.
            Specified physically so the rule means the same at every resolution.
        writeProbabilities: Also write full per-class probability maps. Off by
            default: nine classes of float over this cohort would be about a
            terabyte, on a disk with 131 GB free.
        batchSizeInference: Tiles per forward pass during whole-slide inference.
    """

    enabled: bool
    checkpoint: str
    screenMpp: float
    candidateMpp: float
    fineMpp: float
    tileSize: int
    overlap: float
    poolTilesPerSlide: int
    poolWorkers: int
    poolScreenMpp: float
    poolCoarseMicrons: float
    poolStrideFraction: float
    minCoverage: float
    maxVacuoleFraction: float
    maxInkFraction: float
    minFocusScore: float
    maxDarkFraction: float
    maxSaturationOutliers: float
    vacuoleSolidDensity: float
    vacuoleUncertainDensity: float
    vacuoleOpeningMicrons: float
    syntheticCleanFraction: float
    syntheticMinArtifacts: int
    syntheticMaxArtifacts: int
    splitSeed: int
    validationFraction: float
    internalTestFraction: float
    externalSites: tuple[str, ...]
    architecture: str
    pretrained: bool
    loss: str
    classWeighting: bool
    crossEntropyWeight: float
    diceWeight: float
    focalTverskyWeight: float
    focalGamma: float
    tverskyAlpha: float
    tverskyBeta: float
    focalTverskyGamma: float
    epochs: int
    batchSize: int
    accumulation: int
    numWorkers: int
    amp: bool
    precision: str
    device: str
    gradClipNorm: float
    earlyStoppingPatience: int
    seed: int
    validateEvery: int
    augmentRotationDegrees: float
    augmentScaleJitter: float
    augmentBrightnessJitter: float
    augmentContrastJitter: float
    augmentStainJitter: float
    augmentProbability: float
    confidenceFloor: float
    minRegionMicrons2: float
    writeProbabilities: bool
    batchSizeInference: int


@dataclass(frozen=True, slots=True)
class MultiLabelConfig:
    """The FrozenQC model.

    Attributes:
        encoder: Encoder name in segmentation-models-pytorch.
        decoder: ``unet`` or ``unetplusplus``.
        pretrained: Start the encoder from ImageNet weights.
        initFrom: Optional weights file of another model to continue from, with the same
            encoder and decoder. Recorded with the run: models are only comparable if
            what they started from had seen as much.
        teacher: Optional directory of a finished model whose answers are learned along
            with the labels. It gives a larger network the head start of a smaller one
            with other weights. It counts as something the network has seen.
        teacherWeight: Weight of the teacher's answers at the start. It falls to a quarter
            of that by the end, so that the labels have the last word.
        voidHead: Also outline individual ice voids.
        zoomConditioning: Tell the network the zoom of each view.
        dropout: Channel dropout before the heads.
        decoderWidths: Channels of the five decoder stages.
        attention: Let the decoder weigh channels and places.
        slideReference: Tell the network the slide's own colours.
        sharedContext: Give close views the answers of a wider one.
        tileSize: Side of a view in pixels, at every zoom.
        mpp: Resolution of the closest view used on whole slides, in microns per pixel.
        trainZooms: Resolutions the network is trained at. Views are drawn around
            these with some jitter, so everything between them is covered too.
        zoomShares: Share of training views at each of them.
        zooms: Resolutions combined on whole slides, closest first. Those a slide
            was not scanned finely enough for are left out.
        fusionCanvases: Wide validation canvases used to learn how to combine them.
        voids: Definition of an ice void.
        tilesPerSlide: Most mined tiles used from one slide.
        tilesPerEpoch: Views per epoch.
        validationTiles: Fixed validation views, spread over the validation patients.
        wildTilesPerSlide: Positions per slide on slides too damaged to draw into.
        epochs: Training epochs.
        batchSize: Views per step.
        viewsPerCanvas: Close views cut from one canvas, each used in another step.
        canvasesKept: Canvases that wait in memory to be mixed; each takes 8 MB.
        aimedViews: Share of training views placed on an artifact, all classes alike.
        loaderThreads: Views prepared at the same time.
        learningRate: Peak learning rate.
        weightDecay: Weight decay.
        encoderRate: Learning rate of the pretrained encoder relative to the rest.
        diceWeight: Weight of the overlap term.
        missWeights: Cost of a miss against a false mark, by class, from 0 to 1. Classes
            not named get one half, which makes the overlap term Dice.
        drawWeights: How often each artifact is drawn, relative to the others.
        consistencyWeight: Weight of giving the same answer under other colours where
            nothing is labelled.
        averaging: Share of the averaged network kept at every step.
        contextDropout: Share of close views trained without a wider one.
        voidWeight: Weight of the void channel.
        positiveWeightCap: Largest weight given to present pixels of a rare class.
        patience: Epochs without improvement before stopping.
        seed: Seed of every random draw.
        overlap: Share of a tile shared with its neighbour at inference.
        outputMpp: Resolution of the written masks. Memory grows with its inverse square:
            the largest slides here need about 170 million pixels at 2.0.
        batchSizeInference: Tiles per step at inference.
        readWorkers: Threads reading tiles at inference.
        marginMicrons: Distance beyond the tissue that is still examined, so ink,
            debris and bubbles at the section edge are not missed.
        reviewEntropy: Binary entropy, in bits, above which a pixel is marked for
            manual review.
        writeProbabilities: Also write one probability map per class.
    """

    encoder: str = "tu-tf_efficientnetv2_s.in21k_ft_in1k"
    decoder: str = "unet"
    pretrained: bool = True
    initFrom: str = ""
    teacher: str = ""
    teacherWeight: float = 1.0
    voidHead: bool = True
    zoomConditioning: bool = True
    dropout: float = 0.1
    decoderWidths: tuple[int, ...] = (256, 128, 96, 64, 32)
    attention: bool = True
    slideReference: bool = True
    sharedContext: bool = True
    tileSize: int = 512
    mpp: float = 0.5
    trainZooms: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
    zoomShares: tuple[float, ...] = (0.08, 0.22, 0.12, 0.2, 0.22, 0.16)
    zooms: tuple[float, ...] = (0.5, 2.0, 4.0, 8.0)
    fusionCanvases: int = 96
    voids: VoidParameters = field(default_factory=VoidParameters)
    tilesPerSlide: int = 40
    tilesPerEpoch: int = 5000
    validationTiles: int = 800
    wildTilesPerSlide: int = 12
    epochs: int = 30
    batchSize: int = 6
    viewsPerCanvas: int = 4
    canvasesKept: int = 64
    aimedViews: float = 0.33
    loaderThreads: int = 10
    learningRate: float = 3e-4
    weightDecay: float = 1e-3
    encoderRate: float = 0.5
    diceWeight: float = 1.0
    missWeights: dict[str, float] = field(
        default_factory=lambda: {
            "fold": 0.65, "tear": 0.65, "compression": 0.65, "markingDye": 0.6, "bloodPooling": 0.55,
            "fragmentation": 0.45, "iceVoid": 0.4,
        }
    )
    drawWeights: dict[str, float] = field(
        default_factory=lambda: {
            "fold": 2.2, "darkSpot": 0.9, "foreignObject": 1.0, "bubbleEdge": 1.0, "outOfFocus": 2.0,
            "iceCrystal": 1.4, "tear": 2.0, "markingDye": 1.2, "fragmentation": 2.0, "chatter": 1.2,
            "compression": 2.2, "bloodPooling": 1.4, "stainDefect": 2.2,
        }
    )
    consistencyWeight: float = 0.2
    averaging: float = 0.998
    contextDropout: float = 0.25
    voidWeight: float = 0.5
    positiveWeightCap: float = 10.0
    patience: int = 8
    seed: int = 42
    overlap: float = 0.25
    outputMpp: float = 2.0
    batchSizeInference: int = 8
    readWorkers: int = 8
    marginMicrons: float = 100.0
    reviewEntropy: float = 0.9
    writeProbabilities: bool = False

    def __post_init__(self) -> None:
        if self.tileSize % 32:
            raise ConfigurationError("multilabel.tileSize must be a multiple of 32.")
        ratio = self.outputMpp / self.mpp
        if ratio < 1 or abs(ratio - round(ratio)) > 1e-6 or self.tileSize % round(ratio):
            raise ConfigurationError(
                "multilabel.outputMpp must be a whole multiple of multilabel.mpp."
            )
        if self.canvasesKept < self.batchSize:
            raise ConfigurationError("multilabel.canvasesKept must be at least multilabel.batchSize.")
        if not 0.0 <= self.aimedViews <= 1.0:
            raise ConfigurationError("multilabel.aimedViews must lie between 0 and 1.")
        if len(self.decoderWidths) != 5:
            raise ConfigurationError("multilabel.decoderWidths needs five numbers.")
        if self.teacherWeight < 0.0:
            raise ConfigurationError("multilabel.teacherWeight must not be negative.")
        if any(not 0.0 < weight < 1.0 for weight in self.missWeights.values()):
            raise ConfigurationError("multilabel.missWeights must lie between 0 and 1.")
        if len(self.trainZooms) != len(self.zoomShares) or min(self.zoomShares, default=0) <= 0:
            raise ConfigurationError("multilabel.zoomShares needs one positive share per training zoom.")
        if not self.zooms or list(self.zooms) != sorted(self.zooms) or self.zooms[0] != self.mpp:
            raise ConfigurationError("multilabel.zooms must rise and start with multilabel.mpp.")
        if min(self.zooms) < min(self.trainZooms) or max(self.zooms) > max(self.trainZooms):
            raise ConfigurationError("multilabel.zooms must lie within the training zooms.")
        if not 0.0 <= self.overlap < 0.9:
            raise ConfigurationError("multilabel.overlap must be in [0, 0.9).")
        if min(self.epochs, self.batchSize, self.batchSizeInference, self.readWorkers) < 1:
            raise ConfigurationError("multilabel counts must be at least 1.")


@dataclass(frozen=True, slots=True)
class AppConfig:
    """The whole configuration.

    ``artifactSeg`` describes the inherited single-label model, kept as the
    baseline. ``multilabel`` describes the FrozenQC model.
    """

    paths: PathsConfig
    tissue: TissueConfig
    optimizer: OptimizerConfig
    scheduler: SchedulerConfig
    reproducibility: ReproducibilityConfig
    artifactSeg: ArtifactSegConfig
    compute: ComputeConfig = field(default_factory=ComputeConfig)
    multilabel: MultiLabelConfig = field(default_factory=MultiLabelConfig)
