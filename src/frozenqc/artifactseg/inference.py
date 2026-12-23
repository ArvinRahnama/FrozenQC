"""Multi-scale whole-slide inference.

Purpose:
    Segment a complete slide, spending expensive resolution only where it is
    needed, and produce one geometrically correct map aligned to the original.

    **The ladder exists because of a measurement, not a convention.** On this
    cohort's pyramid, level 1 is a factor of four on 1090 of 1097 slides and
    there is no intermediate level. Timed on a 768-megapixel slide: reading the
    whole slide at 2.0 um/px takes 10.1 s, because that is an exact native level
    read; at 1.5, 1.0 or 0.5 it takes about 27 s, because all three force a
    level-0 decode. So the cost of fine resolution is *the decode*, and it is the
    same whatever fine resolution is asked for. The saving is therefore not in
    choosing a coarser working resolution -- which is what a whole-slide model at
    1.5 um/px does, and it buys nothing -- but in never decoding level 0 over the
    parts of the slide that do not need it.

    That is what this does:

    1. **Screen** the whole slide at ``screenMpp`` in one cheap native read.
    2. **Flag** where the screen saw an artifact, was unsure, or sits next to
       either -- dilated, because a boundary drawn coarsely is drawn imprecisely.
    3. **Refine** only the flagged boxes at ``fineMpp``, read region by region so
       no whole-slide array at full resolution is ever materialised. A median
       slide at 0.5 um/px would be 2.3 GB of RGB and the largest in this cohort
       about 15 GB.
    4. **Assemble** both into one map at ``candidateMpp`` -- finer than the
       published reference works at, and finer than the screen, without ever
       holding the finest resolution whole.

    Unflagged tissue keeps the screen's answer, upsampled. That is a real
    limitation and it is stated in the output: ``laddersRun`` records which
    levels actually ran, and a region the screen never flagged was never looked
    at closely. The flagging rule is deliberately generous for that reason.

Responsibilities:
    Orchestrating reads, batching and assembly. No model construction, no region
    extraction, no statistics, no drawing.

Dependencies:
    torch (imported lazily), NumPy, OpenCV, and the artifactseg/artifact/wsi
    layers.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from frozenqc.artifact.reader import readSlideAtMpp
from frozenqc.artifactseg.constants import (
    ARTIFACT_CLASSES,
    CLASS_BACKGROUND,
    CLASS_COUNT,
    LEVEL_CANDIDATE,
    LEVEL_FINE,
    LEVEL_SCREEN,
)
from frozenqc.artifactseg.synthetic.base import tissueMaskOf
from frozenqc.artifactseg.tiling import (
    BandedCanvas,
    TorchBandedCanvas,
    cosineWindow,
    planTiles,
)
from frozenqc.artifactseg.training import IMAGENET_MEAN, IMAGENET_STD
from frozenqc.utils.logging import getLogger
from frozenqc.wsi.interfaces import SlideHandle
from frozenqc.wsi.magnification import nativeMppOf

_logger = getLogger(__name__)

# How far, in microns, a flagged region is grown before it is refined. A boundary
# the screen drew at 2 um/px is accurate to a few of its own pixels, so refining
# exactly the flagged pixels would refine the interior of an artifact and leave
# its edge -- the part that most needs the resolution -- decided coarsely.
_FLAG_DILATION_MICRONS = 60.0

# Largest side, in fine-resolution pixels, of a single refinement read. Bounds
# peak memory per region regardless of how large a flagged territory is: a slide
# that is one continuous artifact is refined in pieces rather than in one 15 GB
# array.
_MAX_REFINE_SIDE = 4096

# How much coarser than the model's training resolution a slide may be scanned
# before its output is declared out of distribution.
#
# Not a safety margin picked for comfort: 1.5 sits above the rounding noise in a
# reported micron-per-pixel (0.5037 is a 0.5 um/px scan) and well below the next
# real step, which in this cohort is a factor of four. Measured across the 1097
# slide files: 942 at 0.5, 135 at 0.25, and **20 at 2.004 um/px** -- the whole
# TCGA-06-54xx series, which carries no pyramid level finer than this module's
# own screen.
_NATIVE_MPP_TOLERANCE = 1.5


@dataclass(frozen=True, slots=True)
class InferenceSettings:
    """Geometry and thresholds for one inference run.

    Attributes:
        screenMpp: Resolution the whole slide is screened at.
        candidateMpp: Resolution the output maps are produced at.
        fineMpp: Resolution flagged regions are refined at.
        tileSize: Tile side length at every level.
        overlap: Fraction of a tile shared with its neighbour.
        batchSize: Tiles per forward pass.
        confidenceFloor: Winning probability below which a pixel is treated as
            uncertain -- flagged for refinement, and reported as uncertain in the
            statistics rather than silently trusted.
        refine: Run the fine pass at all. Off gives a screen-only result, which
            is faster and is honestly labelled as such in ``laddersRun``.
        keepProbabilities: Retain full per-class probabilities.
        blendOnDevice: Blend overlapping tiles with torch on the network's own
            device instead of in NumPy. Bit-identical output, several times
            faster on a GPU; off by default so every existing caller runs
            exactly the code it always ran. Ignored when ``keepProbabilities``
            is set, which only the NumPy canvas supports.
    """

    screenMpp: float = 2.0
    candidateMpp: float = 1.0
    fineMpp: float = 0.5
    tileSize: int = 512
    overlap: float = 0.25
    batchSize: int = 8
    confidenceFloor: float = 0.5
    refine: bool = True
    keepProbabilities: bool = False
    blendOnDevice: bool = False


@dataclass(frozen=True, slots=True, eq=False)
class SlideMaps:
    """The assembled maps for one slide, before regions or statistics.

    Attributes:
        classMap: ``(H, W)`` ``uint8`` class indices at ``outputMpp``.
        confidence: ``(H, W)`` ``uint8`` winning probability, 0-255.
        tissue: ``(H, W)`` boolean tissue mask at the same resolution.
        outputMpp: Resolution of the maps.
        scale: Level-0 pixels per output pixel.
        nativeMpp: The slide's own resolution.
        laddersRun: Which ladder levels actually contributed.
        refinedFraction: Share of tissue that the fine pass actually looked at.
        seconds: Wall-clock time.
        probabilities: Optional ``(C, H, W)`` ``uint8`` per-class probabilities.
        resolutionLimited: The slide is scanned coarser than the model was fitted
            at, so its output is out of distribution and must not be reported as
            a measurement. Carried on the result rather than only logged, because
            a log line does not survive into the file someone reads later.
    """

    classMap: np.ndarray
    confidence: np.ndarray
    tissue: np.ndarray
    outputMpp: float
    scale: float
    nativeMpp: float
    laddersRun: tuple[str, ...]
    refinedFraction: float
    seconds: float
    probabilities: np.ndarray | None = None
    resolutionLimited: bool = False


class SlideArtifactSegmenter:
    """Runs the multi-scale ladder over one slide."""

    def __init__(
        self,
        model: Any,
        device: str,
        settings: InferenceSettings,
        useAmp: bool = True,
        readWorkers: int = 4,
    ) -> None:
        """Initialise the segmenter.

        Args:
            model: A network mapping ``(B, 3, T, T)`` to ``(B, C, T, T)`` logits.
            device: Torch device string.
            settings: Geometry and thresholds.
            useAmp: Run the forward under fp16 autocast on CUDA. Safe here for
                the same reason it is safe in the existing artifact stage: only
                the softmax is read, and a reduced mantissa cannot reorder
                classes by enough to change an arg-max that was not already a
                tie.
            readWorkers: Threads decoding the screening read.
        """
        self._model = model
        self._device = device
        self._settings = settings
        self._readWorkers = readWorkers
        self._useAmp = useAmp and device.startswith("cuda")
        self._window = cosineWindow(settings.tileSize)
        # Tiles pushed through the network since construction. Read by the
        # runtime comparison, which has to count passes rather than infer them.
        self.tilesForwarded = 0

    def predict(self, handle: SlideHandle) -> SlideMaps:
        """Segment one open slide.

        Args:
            handle: An open slide handle.

        Returns:
            The assembled maps.

        Raises:
            ValueError: If the slide reports no resolution, since every physical
                threshold in this module would then be meaningless.
        """
        started = time.time()
        resolved = nativeMppOf(handle.metadata)
        if resolved is None:
            raise ValueError(
                "Slide reports neither microns-per-pixel nor objective power, so it "
                "cannot be segmented at a fixed physical resolution."
            )
        nativeMpp = resolved[0]
        settings = self._settings
        resolutionLimited = nativeMpp > settings.fineMpp * _NATIVE_MPP_TOLERANCE

        screenImage, screenScale = readSlideAtMpp(handle, settings.screenMpp, self._readWorkers)
        screenClasses, screenConfidence = self.segmentImage(screenImage)
        screenTissue = tissueMaskOf(screenImage)
        _logger.info(
            "Screened %d x %d at %.2f um/px in %.1f s.",
            screenImage.shape[1],
            screenImage.shape[0],
            settings.screenMpp,
            time.time() - started,
        )
        del screenImage

        # The upsample to candidateMpp exists so the fine pass has somewhere finer
        # to write. With no fine pass it manufactures four interpolated pixels for
        # every pixel that was measured, and everything downstream pays for them:
        # connected components, region extraction and run-length encoding all run
        # over four times the array, for an array carrying no more information.
        #
        # Measured on TCGA-02-0003-01A-01-BS1 at 10692x22472: analysis takes about
        # 290 s at candidateMpp against 47.2 s at screenMpp, and the class areas,
        # region counts and tissue area come out identical -- 11662 regions either
        # way, every burden equal to four decimal places. They have to be. The
        # upsample is nearest-neighbour by an exact integer factor, so components
        # are in one-to-one correspondence and areas scale by exactly that factor
        # squared, while minAreaPixels is already derived from outputMpp and
        # rescales with it. The peak allocation drops with it, from 3.8 GB to under
        # a gigabyte on that slide.
        willRefine = (
            not resolutionLimited
            and settings.refine
            and settings.fineMpp < settings.candidateMpp
        )
        ladders = [LEVEL_SCREEN]
        if willRefine:
            ratio = settings.screenMpp / settings.candidateMpp
            outputHeight = max(1, int(round(screenClasses.shape[0] * ratio)))
            outputWidth = max(1, int(round(screenClasses.shape[1] * ratio)))
            classMap = cv2.resize(
                screenClasses, (outputWidth, outputHeight), interpolation=cv2.INTER_NEAREST
            )
            confidence = cv2.resize(
                screenConfidence, (outputWidth, outputHeight), interpolation=cv2.INTER_NEAREST
            )
            tissue = cv2.resize(
                screenTissue.astype(np.uint8),
                (outputWidth, outputHeight),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
            outputScale = screenScale / ratio
            outputMpp = settings.candidateMpp
            ladders.append(LEVEL_CANDIDATE)
        else:
            # Reported as screen alone, because that is the only level that ran.
            # Claiming 'candidate' for an interpolation nothing measured put a
            # resolution in every summary that no pixel supports.
            classMap = screenClasses
            confidence = screenConfidence
            tissue = screenTissue
            outputScale = screenScale
            outputMpp = settings.screenMpp

        refinedPixels = 0
        if resolutionLimited:
            # Refining below the slide's own resolution cannot add information --
            # it upsamples, and hands the model blur it was never fitted on. The
            # model is calibrated for `fineMpp`; a slide scanned coarser than that
            # is out of its distribution at every ladder level, not only the fine
            # one, so the fact is recorded on the slide rather than corrected.
            _logger.warning(
                "This slide is scanned at %.2f um/px, coarser than the %.2f um/px the model "
                "was fitted at. The fine pass is skipped -- there is no finer data to read -- "
                "and every class on it is OUT OF DISTRIBUTION. Observed on one such slide: "
                "47%% bubbleEdge and 37%% outOfFocus at confidence 0.9, which is upsampling "
                "blur being read as defocus. Its numbers are unusable, not a finding.",
                nativeMpp,
                settings.fineMpp,
            )
        elif willRefine:
            flags = self._flagged(screenClasses, screenConfidence, screenTissue, settings.screenMpp)
            boxes = self._boxesOf(flags, screenScale, nativeMpp, settings)
            _logger.info(
                "Flagged %.1f%% of tissue for refinement, in %d box(es).",
                100.0 * float(flags.sum()) / max(float(screenTissue.sum()), 1.0),
                len(boxes),
            )
            for box in boxes:
                refinedPixels += self._refineBox(
                    handle, box, nativeMpp, classMap, confidence, outputScale
                )
            if boxes:
                ladders.append(LEVEL_FINE)

        tissuePixels = max(float(tissue.sum()), 1.0)
        return SlideMaps(
            classMap=classMap,
            confidence=confidence,
            tissue=tissue,
            outputMpp=outputMpp,
            scale=outputScale,
            nativeMpp=nativeMpp,
            laddersRun=tuple(ladders),
            refinedFraction=min(1.0, refinedPixels / tissuePixels),
            seconds=time.time() - started,
            resolutionLimited=resolutionLimited,
        )

    def segmentImage(
        self,
        image: np.ndarray,
        includeTile: Callable[[int, int], bool] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Segment one whole image with overlapping tiles and merge the result.

        Public because the pipeline detector needs exactly this and nothing else:
        it is handed an image that has already been read, so it wants the tiled
        forward pass without the ladder that owns its own reads.

        Args:
            image: An ``(H, W, 3)`` ``uint8`` RGB image at the working resolution.
            includeTile: Optional ``(x, y) -> bool`` over tile origins. A tile it
                rejects is never run, and every pixel no accepted tile covers comes
                back as class 0 with confidence 0 -- "not examined", which a caller
                can tell apart from any real answer, whose winning probability is
                at least one over the class count. ``None`` runs every tile, which
                is the behaviour every existing caller has.

        Returns:
            The ``(H, W)`` ``uint8`` class map and its ``uint8`` confidence.
        """
        settings = self._settings
        height, width = image.shape[:2]
        if height < settings.tileSize or width < settings.tileSize:
            padded = np.full(
                (max(height, settings.tileSize), max(width, settings.tileSize), 3),
                255,
                dtype=np.uint8,
            )
            padded[:height, :width] = image
            classes, confidence = self.segmentImage(padded, includeTile)
            return classes[:height, :width], confidence[:height, :width]

        plan = planTiles(width, height, settings.tileSize, settings.overlap)
        onDevice = settings.blendOnDevice and not settings.keepProbabilities
        canvas: BandedCanvas | TorchBandedCanvas = (
            TorchBandedCanvas(plan, CLASS_COUNT, self._device)
            if onDevice
            else BandedCanvas(plan, CLASS_COUNT, settings.keepProbabilities)
        )
        for rowIndex, y in enumerate(plan.ys):
            tiles: list[tuple[int, np.ndarray]] = []
            xs = (
                plan.xs
                if includeTile is None
                else tuple(x for x in plan.xs if includeTile(x, y))
            )
            for start in range(0, len(xs), settings.batchSize):
                chunk = xs[start : start + settings.batchSize]
                batch = np.stack(
                    [image[y : y + settings.tileSize, x : x + settings.tileSize] for x in chunk]
                )
                probabilities = self._forward(batch, keepOnDevice=onDevice)
                tiles.extend((x, probabilities[index]) for index, x in enumerate(chunk))
            canvas.addRow(rowIndex, tiles)
        classes, confidence, _ = canvas.finish()
        return classes, confidence

    def _forward(self, batch: np.ndarray, keepOnDevice: bool = False) -> Any:
        """Run the model over a batch of tiles and return softmax probabilities.

        As a NumPy array by default; as a tensor left on the device when
        ``keepOnDevice``, for the device canvas. On that path the tiles cross
        to the device as bytes -- a quarter of the traffic -- and are
        standardised there, with the same float32 operations in the same order.
        """
        import torch

        self.tilesForwarded += int(batch.shape[0])
        if keepOnDevice:
            tensor = torch.from_numpy(batch).to(self._device).permute(0, 3, 1, 2).float()
            mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=self._device)
            std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=self._device)
            tensor = tensor.div_(255.0).sub_(mean.view(1, 3, 1, 1)).div_(std.view(1, 3, 1, 1))
        else:
            tensor = torch.from_numpy(batch).permute(0, 3, 1, 2).float().div_(255.0)
            mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
            std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
            tensor = tensor.sub_(mean).div_(std).to(self._device)
        with (
            torch.no_grad(),
            torch.amp.autocast("cuda", dtype=torch.float16, enabled=self._useAmp),
        ):
            logits = self._model(tensor)
            probabilities = torch.softmax(logits.float(), dim=1)
        if keepOnDevice:
            return probabilities
        return probabilities.cpu().numpy()

    def _flagged(
        self,
        classes: np.ndarray,
        confidence: np.ndarray,
        tissue: np.ndarray,
        mpp: float,
    ) -> np.ndarray:
        """Return where the fine pass should look.

        Generous on purpose. A pixel is flagged when the screen called it an
        artifact, or was unsure about it, or it lies within a short distance of
        either. Anything the screen confidently called clean tissue is never
        looked at again, so the rule has to be wrong in the direction of
        refining too much.
        """
        artifact = np.isin(classes, np.asarray(ARTIFACT_CLASSES, dtype=classes.dtype))
        uncertain = confidence < int(round(self._settings.confidenceFloor * 255))
        flags = (artifact | uncertain) & tissue
        radius = max(1, int(round(_FLAG_DILATION_MICRONS / max(mpp, 1e-3))))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1,) * 2)
        return cv2.dilate(flags.astype(np.uint8), kernel).astype(bool) & tissue

    def _boxesOf(
        self,
        flags: np.ndarray,
        screenScale: float,
        nativeMpp: float,
        settings: InferenceSettings,
    ) -> tuple[tuple[int, int, int, int], ...]:
        """Return the level-0 boxes to refine, split to bound peak memory.

        Two plans are built and the cheaper is taken, because which one wins
        depends entirely on how much of the slide the screen flagged, and that
        varies by two orders of magnitude across this cohort.

        *Per component* tiles each flagged component's bounding box. It is tight
        when the flags are few and separated -- a handful of small artifacts on
        clean tissue refine only themselves.

        *Grid* lays one lattice of disjoint cells over the whole slide and keeps
        the cells any flag touches. It reads more area per flag, but never reads
        a pixel twice and its count is bounded by the slide.

        The per-component plan degrades badly when the screen fires everywhere,
        and on this cohort it does: **measured on one 40x slide, 72.3% of tissue
        flagged, the per-component plan asked for 43 466 reads where the grid
        covers the entire slide in 176** -- 247x the reads, many of them
        re-reading pixels a neighbouring component's box had already fetched,
        because bounding boxes of interleaved components overlap freely. Read
        count is what dominates here: each read carries fixed decode and seek
        cost, so tens of thousands of small scattered reads lose to a few
        hundred large sequential ones even though they touch fewer pixels.

        Choosing by count rather than by a flagged-fraction threshold means the
        rule tunes itself to the slide and there is no magic number to be wrong
        about.
        """
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            flags.astype(np.uint8), connectivity=8
        )
        maxSideLevel0 = max(1, int(_MAX_REFINE_SIDE * settings.fineMpp / max(nativeMpp, 1e-6)))
        perComponent: list[tuple[int, int, int, int]] = []
        for index in range(1, count):
            left = int(stats[index, cv2.CC_STAT_LEFT] * screenScale)
            top = int(stats[index, cv2.CC_STAT_TOP] * screenScale)
            width = max(1, int(stats[index, cv2.CC_STAT_WIDTH] * screenScale))
            height = max(1, int(stats[index, cv2.CC_STAT_HEIGHT] * screenScale))
            for y in range(top, top + height, maxSideLevel0):
                for x in range(left, left + width, maxSideLevel0):
                    perComponent.append(
                        (
                            x,
                            y,
                            min(maxSideLevel0, left + width - x),
                            min(maxSideLevel0, top + height - y),
                        )
                    )
        grid = self._gridBoxes(flags, screenScale, maxSideLevel0)
        if len(grid) < len(perComponent):
            _logger.info(
                "Refining on a %d-cell grid rather than %d per-component boxes "
                "(%.0fx fewer reads, none repeated).",
                len(grid),
                len(perComponent),
                len(perComponent) / max(1, len(grid)),
            )
            return grid
        return tuple(perComponent)

    @staticmethod
    def _gridBoxes(
        flags: np.ndarray, screenScale: float, maxSideLevel0: int
    ) -> tuple[tuple[int, int, int, int], ...]:
        """Return the disjoint level-0 grid cells that any flag falls inside.

        The lattice is anchored at the slide origin, not at the flags, so cells
        are shared between components instead of being redrawn per component --
        which is precisely what stops the same pixels being read twice.
        """
        cellScreen = max(1, int(round(maxSideLevel0 / max(screenScale, 1e-6))))
        height, width = flags.shape[:2]
        boxes: list[tuple[int, int, int, int]] = []
        for top in range(0, height, cellScreen):
            rows = flags[top : top + cellScreen]
            if not rows.any():
                continue
            for left in range(0, width, cellScreen):
                if not rows[:, left : left + cellScreen].any():
                    continue
                x0 = int(left * screenScale)
                y0 = int(top * screenScale)
                boxes.append(
                    (
                        x0,
                        y0,
                        min(maxSideLevel0, int(width * screenScale) - x0),
                        min(maxSideLevel0, int(height * screenScale) - y0),
                    )
                )
        return tuple(boxes)

    def _refineBox(
        self,
        handle: SlideHandle,
        box: tuple[int, int, int, int],
        nativeMpp: float,
        classMap: np.ndarray,
        confidence: np.ndarray,
        outputScale: float,
    ) -> int:
        """Refine one box at the fine resolution and write it into the output.

        Returns:
            How many output pixels were replaced, so the caller can report what
            share of the tissue was actually examined closely.
        """
        settings = self._settings
        x0, y0, width0, height0 = box
        fineScale = settings.fineMpp / max(nativeMpp, 1e-6)
        fineWidth = max(1, int(round(width0 / fineScale)))
        fineHeight = max(1, int(round(height0 / fineScale)))
        region = handle.readRegion((x0, y0), 0, (width0, height0))
        if (region.shape[1], region.shape[0]) != (fineWidth, fineHeight):
            interpolation = cv2.INTER_AREA if region.shape[1] > fineWidth else cv2.INTER_LINEAR
            region = cv2.resize(region, (fineWidth, fineHeight), interpolation=interpolation)
        fineClasses, fineConfidence = self.segmentImage(region)

        outX = int(round(x0 / outputScale))
        outY = int(round(y0 / outputScale))
        outWidth = max(1, int(round(width0 / outputScale)))
        outHeight = max(1, int(round(height0 / outputScale)))
        outWidth = min(outWidth, classMap.shape[1] - outX)
        outHeight = min(outHeight, classMap.shape[0] - outY)
        if outWidth <= 0 or outHeight <= 0:
            return 0
        # Nearest neighbour for the class map: a downsampled label must stay a
        # label. The confidence is averaged, because it is a continuous quantity
        # and averaging it is what "how sure were we over this output pixel"
        # actually means.
        classMap[outY : outY + outHeight, outX : outX + outWidth] = cv2.resize(
            fineClasses, (outWidth, outHeight), interpolation=cv2.INTER_NEAREST
        )
        confidence[outY : outY + outHeight, outX : outX + outWidth] = cv2.resize(
            fineConfidence, (outWidth, outHeight), interpolation=cv2.INTER_AREA
        )
        return outWidth * outHeight


def uncertainMask(confidence: np.ndarray, floor: float) -> np.ndarray:
    """Return where the winning probability fell below a floor.

    Kept as a separate mask rather than folded into the class map, so an
    ambiguous region can be flagged without being silently reassigned to
    background -- which would understate the artifact burden exactly where the
    model is least reliable.
    """
    return np.asarray(confidence) < int(round(floor * 255))


def cleanTissueMask(classMap: np.ndarray, tissue: np.ndarray) -> np.ndarray:
    """Return the tissue a downstream stage may use: on-section and undamaged."""
    artifact = np.isin(classMap, np.asarray(ARTIFACT_CLASSES, dtype=classMap.dtype))
    return np.asarray(tissue) & ~artifact & (classMap != CLASS_BACKGROUND)
