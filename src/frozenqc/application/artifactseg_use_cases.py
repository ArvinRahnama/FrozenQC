"""Use cases for the frozen-section artifact segmentation model.

Purpose:
    Sequence the stage's work -- mine the clean pool, cut the split, fit a model
    -- keeping orchestration out of both the domain services and the CLI.

    Each use case takes its collaborators already constructed and its parameters
    already parsed, so the sequence can be read without also reading a factory,
    and tested without a configuration file.

Responsibilities:
    Ordering and reporting. No image maths, no torch, no argument parsing.

Dependencies:
    Standard library, NumPy, and the artifactseg/dataset/wsi layers.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from frozenqc.artifact.reader import readSlideAtMpp
from frozenqc.artifactseg.cleanpool import CleanTileMiner, CleanTileScreen
from frozenqc.artifactseg.dataset import (
    ArtifactTileDataset,
    SlidePixelCache,
    annotatedTileSpecs,
    buildSlideAccess,
    cleanTileSpecs,
)
from frozenqc.artifactseg.maskcache import VacuolationMaskCache
from frozenqc.artifactseg.split import ArtifactSplit, ArtifactSplitter, siteOf
from frozenqc.artifactseg.store import AnnotationStore, CleanPoolStore, SplitStore
from frozenqc.data.slides import DatasetManifest
from frozenqc.utils.logging import getLogger
from frozenqc.wsi.interfaces import SlideReader
from frozenqc.wsi.magnification import nativeMppOf

if TYPE_CHECKING:
    from frozenqc.artifactseg.export import ExportRequest

_logger = getLogger(__name__)


def _asCompleted(futures: dict) -> object:
    """Yield futures as they finish, imported lazily to keep the header short."""
    from concurrent.futures import as_completed

    return as_completed(futures)


@dataclass(frozen=True, slots=True)
class MinedSlide:
    """What mining one slide produced.

    Attributes:
        slideId: The slide.
        status: ``ok``, ``skipped`` (already cached) or ``failed``.
        coarseCandidates: Positions the cheap screen accepted.
        confirmed: Positions the full screen then accepted.
        rejections: Count per screen that rejected first, at full resolution.
        seconds: Wall-clock time.
        message: Detail, e.g. an error.
    """

    slideId: str
    status: str
    coarseCandidates: int
    confirmed: int
    rejections: dict[str, int]
    seconds: float
    message: str = ""


@dataclass(frozen=True, slots=True)
class MiningSummary:
    """Aggregate result of a mining run.

    Attributes:
        slides: Per-slide results in processing order.
        tilesPerSlideCap: The cap that was applied.
    """

    slides: tuple[MinedSlide, ...]
    tilesPerSlideCap: int

    @property
    def processed(self) -> int:
        """Return how many slides were mined."""
        return sum(1 for slide in self.slides if slide.status == "ok")

    @property
    def skipped(self) -> int:
        """Return how many slides were already cached."""
        return sum(1 for slide in self.slides if slide.status == "skipped")

    @property
    def failed(self) -> int:
        """Return how many slides failed."""
        return sum(1 for slide in self.slides if slide.status == "failed")

    @property
    def totalTiles(self) -> int:
        """Return the total clean tiles accepted."""
        return sum(slide.confirmed for slide in self.slides)

    @property
    def contributingSlides(self) -> int:
        """Return how many slides contributed at least one tile.

        Reported separately from the tile count because they say different
        things: a pool of 40 000 tiles from 30 slides is a pool of 30 slides,
        and a model trained on it has seen thirty pieces of tissue.
        """
        return sum(1 for slide in self.slides if slide.confirmed > 0)

    def rejectionTotals(self) -> dict[str, int]:
        """Return how many candidates each screen rejected, most first."""
        totals: dict[str, int] = {}
        for slide in self.slides:
            for reason, count in slide.rejections.items():
                totals[reason] = totals.get(reason, 0) + count
        return dict(sorted(totals.items(), key=lambda item: -item[1]))


class MineCleanPoolUseCase:
    """Finds and records the clean tissue the synthetic engine draws on."""

    def __init__(
        self,
        reader: SlideReader,
        miner: CleanTileMiner,
        store: CleanPoolStore,
        screenMpp: float,
        fineMpp: float,
        tileSize: int,
        coarseMicrons: float,
        strideFraction: float,
        tilesPerSlide: int,
        readWorkers: int = 4,
        slideWorkers: int = 1,
    ) -> None:
        """Initialise the use case with its collaborators and geometry.

        Args:
            slideWorkers: Slides mined concurrently. Whole slides are the right
                unit to parallelise over: each is independent -- its own handle,
                its own arrays, its own output file -- so nothing is shared and
                nothing needs locking. Threads rather than processes because
                every expensive step here releases the GIL: OpenSlide's JPEG
                decode, and NumPy and OpenCV's array work.
            readWorkers: Threads decoding bands *within* one slide. The product of
                the two is what lands on the CPU, so the caller scales this down
                as it scales ``slideWorkers`` up.
        """
        self._reader = reader
        self._miner = miner
        self._store = store
        self._screenMpp = screenMpp
        self._fineMpp = fineMpp
        self._tileSize = tileSize
        self._coarseMicrons = coarseMicrons
        self._strideFraction = strideFraction
        self._tilesPerSlide = tilesPerSlide
        self._readWorkers = readWorkers
        self._slideWorkers = max(1, slideWorkers)

    def run(
        self,
        manifest: DatasetManifest,
        limit: int | None = None,
        slideFilter: str | None = None,
        force: bool = False,
        seed: int = 42,
    ) -> MiningSummary:
        """Mine the cohort.

        Args:
            manifest: The patient manifest.
            limit: Mine at most this many slides.
            slideFilter: Mine only this slide id.
            force: Re-mine slides that already have a usable record.
            seed: Seed for the candidate sub-sample.

        Returns:
            The per-slide summary.
        """
        queued = [
            (slide, patient.patientId)
            for patient in manifest.patients
            for slide in patient.slides
            if slideFilter is None or slide.slideId == slideFilter
        ]
        if limit is not None:
            queued = queued[:limit]
        if not queued:
            return MiningSummary((), self._tilesPerSlide)
        if self._slideWorkers <= 1:
            results = [
                self._mineSlide(slide, patientId, force, seed) for slide, patientId in queued
            ]
            return MiningSummary(tuple(results), self._tilesPerSlide)
        return MiningSummary(self._mineConcurrently(queued, force, seed), self._tilesPerSlide)

    def _mineConcurrently(
        self, queued: list[tuple[object, str]], force: bool, seed: int
    ) -> tuple[MinedSlide, ...]:
        """Mine the queued slides on a thread pool, reporting as each lands.

        Results are returned in the submitted order rather than the completion
        order, so the summary reads the same however the work happened to
        interleave -- a run whose report changes with thread timing is a run
        whose report cannot be compared with another.

        Progress is logged per completion because the whole point of the pool is
        that a cohort pass takes hours: a run that says nothing until it finishes
        is indistinguishable from a run that has hung.
        """
        total = len(queued)
        results: list[MinedSlide | None] = [None] * total
        completed = 0
        worked = 0
        firstWorkedAt = 0.0
        _logger.info("Mining %d slide(s) on %d worker(s).", total, self._slideWorkers)
        with ThreadPoolExecutor(max_workers=self._slideWorkers) as pool:
            futures = {
                pool.submit(self._mineSlide, slide, patientId, force, seed): index
                for index, (slide, patientId) in enumerate(queued)
            }
            for future in _asCompleted(futures):
                index = futures[future]
                outcome = future.result()
                results[index] = outcome
                completed += 1
                if outcome.status == "skipped":
                    continue
                # The rate is measured over slides that were actually mined, and
                # the clock starts at the first of them. A resumed run returns
                # hundreds of cached slides in the first second, and averaging
                # those in gives a rate near zero and an estimate of a few
                # minutes for hours of work -- which is worse than no estimate,
                # because it is believed.
                worked += 1
                if worked == 1:
                    firstWorkedAt = time.time()
                rate = (time.time() - firstWorkedAt) / worked
                _logger.info(
                    "[%d/%d] %s: %d tile(s) in %.0f s (%.1f s/slide, ~%.0f min left).",
                    completed,
                    total,
                    outcome.slideId,
                    outcome.confirmed,
                    outcome.seconds,
                    rate,
                    rate * (total - completed) / 60.0,
                )
        return tuple(result for result in results if result is not None)

    def _mineSlide(self, slide: object, patientId: str, force: bool, seed: int) -> MinedSlide:
        """Mine one slide, or report why it was skipped or failed."""
        slideId = slide.slideId
        started = time.time()
        if not force and self._store.load(slideId) is not None:
            return MinedSlide(slideId, "skipped", 0, 0, {}, time.time() - started, "cached")
        try:
            return self._readAndMine(slide, patientId, seed, started)
        except (OSError, ValueError) as error:
            _logger.warning("Failed to mine %s: %s", slideId, error)
            return MinedSlide(slideId, "failed", 0, 0, {}, time.time() - started, str(error))

    def _readAndMine(self, slide: object, patientId: str, seed: int, started: float) -> MinedSlide:
        """Screen a slide coarsely, then confirm candidates at full resolution."""
        slideId = slide.slideId
        path = slide.slidePath
        with self._reader.open(Path(path)) as handle:
            resolved = nativeMppOf(handle.metadata)
            if resolved is None:
                return MinedSlide(
                    slideId, "failed", 0, 0, {}, time.time() - started, "no resolution reported"
                )
            nativeMpp = resolved[0]
            image, scale = readSlideAtMpp(handle, self._screenMpp, self._readWorkers)
            coarseTile = max(8, int(round(self._coarseMicrons / self._screenMpp)))
            stride = max(1, int(round(coarseTile * self._strideFraction)))
            candidates, _ = self._miner.mine(image, self._screenMpp, coarseTile, stride)

            # Confirm the most promising candidates, shuffled among themselves.
            # Pure cleanest-first concentrates the pool in whichever corner of the
            # slide scored best, and the model then sees one region's tissue and
            # no other. Pure shuffling spends the budget on candidates the coarse
            # ranking already says are hopeless -- measured at a 2% yield, which
            # is five tiles a slide. Taking a shortlist and shuffling inside it
            # gets the yield without the concentration.
            budget = max(1, self._tilesPerSlide * 6)
            shortlist = list(candidates[: budget * 3])
            rng = np.random.default_rng(seed)
            rng.shuffle(shortlist)
            candidates = tuple(shortlist)
            order = np.arange(len(candidates))
            accepted: list[dict[str, float]] = []
            rejections: dict[str, int] = {}
            level0Size = int(round(self._tileSize * self._fineMpp / nativeMpp))
            for position in order[:budget]:
                if len(accepted) >= self._tilesPerSlide:
                    break
                candidate = candidates[int(position)]
                x0 = int(round(candidate.x * scale))
                y0 = int(round(candidate.y * scale))
                tile = handle.readRegion((x0, y0), 0, (level0Size, level0Size))
                if tile.shape[0] != self._tileSize:
                    import cv2

                    tile = cv2.resize(
                        tile,
                        (self._tileSize, self._tileSize),
                        interpolation=cv2.INTER_AREA
                        if tile.shape[0] > self._tileSize
                        else cv2.INTER_LINEAR,
                    )
                reason, measured = self._miner.screenTile(tile, self._fineMpp)
                if reason is not None:
                    rejections[reason] = rejections.get(reason, 0) + 1
                    continue
                accepted.append({"x": x0, "y": y0, **measured})

        self._store.write(
            slideId=slideId,
            patientId=patientId,
            mpp=self._fineMpp,
            nativeMpp=nativeMpp,
            tiles=tuple(accepted),
            rejections=rejections,
            examined=min(len(candidates), budget),
        )
        return MinedSlide(
            slideId=slideId,
            status="ok",
            coarseCandidates=len(candidates),
            confirmed=len(accepted),
            rejections=rejections,
            seconds=time.time() - started,
        )


class BuildArtifactSplitUseCase:
    """Cuts and records the patient split the artifact study is judged on."""

    def __init__(
        self,
        splitter: ArtifactSplitter,
        pool: CleanPoolStore,
        annotations: AnnotationStore,
        store: SplitStore,
    ) -> None:
        """Initialise the use case."""
        self._splitter = splitter
        self._pool = pool
        self._annotations = annotations
        self._store = store

    def run(self, manifest: DatasetManifest) -> ArtifactSplit:
        """Build the split over every patient with usable material.

        A patient counts as usable when at least one of their slides actually
        *yielded* clean tiles, or carries annotations -- not merely when a slide
        was examined. Measured on this cohort the difference is 415 patients
        against 338: mining looks at every slide and most give nothing back, so
        counting the examined ones would fill the validation and test arms with
        patients who cannot contribute a single tile to be scored on, and every
        count in the report would overstate what was measured.

        Args:
            manifest: The patient manifest.

        Returns:
            The split, already written to disk.
        """
        annotated = set(self._annotations.slideIds())
        # Slides that yielded a tile, not merely slides that were examined. Most
        # of this cohort is too vacuolated to contribute, and counting the
        # examined ones puts patients in the validation and test arms who cannot
        # supply a single tile to be scored on.
        mined = set(self._pool.slideIdsWithTiles())
        usable = {
            patient.patientId
            for patient in manifest.patients
            if any(slide.slideId in mined or slide.slideId in annotated for slide in patient.slides)
        }
        split = self._splitter.split(tuple(sorted(usable)))
        self._store.write(split)
        _logger.info(
            "Artifact split over %d usable patients: %s (external sites: %s).",
            len(usable),
            ", ".join(f"{name} {count}" for name, count in split.counts().items()),
            ", ".join(split.externalSites) or "none",
        )
        return split


@dataclass(frozen=True, slots=True)
class DatasetBundle:
    """The tile datasets for one split, plus what they are made of.

    Attributes:
        train: Training tiles.
        validation: Validation tiles.
        trainSyntheticCount: Synthetic specs in the training set.
        trainAnnotatedCount: Annotated specs in the training set.
        validationSyntheticCount: Synthetic specs in the validation set.
        validationAnnotatedCount: Annotated specs in the validation set.
        slideCounts: Slides contributing to each split.
    """

    train: ArtifactTileDataset
    validation: ArtifactTileDataset
    trainSyntheticCount: int
    trainAnnotatedCount: int
    validationSyntheticCount: int
    validationAnnotatedCount: int
    slideCounts: dict[str, int]


class BuildTileDatasetsUseCase:
    """Assembles the train and validation tile datasets from stored material."""

    def __init__(
        self,
        reader: SlideReader,
        pool: CleanPoolStore,
        annotations: AnnotationStore,
        compositor: object,
        tileSize: int,
        mpp: float,
        tilesPerSlide: int,
        seed: int,
        screen: CleanTileScreen | None = None,
        maskCacheDir: Path | None = None,
    ) -> None:
        """Initialise the use case.

        Args:
            screen: The screen the clean pool was mined with. Passed through to
                the dataset so each canvas's own freezing damage is measured and
                labelled instead of being called normal tissue.
            maskCacheDir: Where to memoise the vacuolation masks. ``None``
                recomputes them every epoch, which is correct but costs about a
                third of all dataloader time.
        """
        self._reader = reader
        self._pool = pool
        self._annotations = annotations
        self._compositor = compositor
        self._tileSize = tileSize
        self._mpp = mpp
        self._tilesPerSlide = tilesPerSlide
        self._seed = seed
        self._screen = screen
        self._maskCacheDir = maskCacheDir

    def run(self, manifest: DatasetManifest, split: ArtifactSplit) -> DatasetBundle:
        """Build the datasets.

        Raises:
            ValueError: If the training split ends up with no tiles at all, which
                means the pool was never mined or the split excluded everything
                that was.
        """
        paths: dict[str, tuple[str, Path]] = {}
        for patient in manifest.patients:
            for slide in patient.slides:
                paths[slide.slideId] = (patient.patientId, Path(slide.slidePath))

        loadedAnnotations = {
            slideId: record
            for slideId in self._annotations.slideIds()
            if (record := self._annotations.load(slideId)) is not None
        }
        poolRecords = {
            slideId: record
            for slideId in self._pool.slideIds()
            if (record := self._pool.load(slideId)) is not None
        }

        wanted = set(poolRecords) | set(loadedAnnotations)
        access = buildSlideAccess(
            self._reader,
            tuple(
                (slideId, paths[slideId][0], paths[slideId][1])
                for slideId in sorted(wanted)
                if slideId in paths
            ),
        )
        nativeMpp = {slideId: record.nativeMpp for slideId, record in access.items()}
        patientOf = {slideId: record.patientId for slideId, record in access.items()}

        bundles: dict[str, tuple] = {}
        for name in ("train", "validation"):
            members = set(split.of(name))
            pooled = {
                slideId: record
                for slideId, record in poolRecords.items()
                if patientOf.get(slideId) in members
            }
            annotated = {
                slideId: record
                for slideId, record in loadedAnnotations.items()
                if record.patientId in members
            }
            syntheticSpecs = cleanTileSpecs(pooled, patientOf, self._tilesPerSlide)
            annotatedSpecs = annotatedTileSpecs(annotated, self._tileSize, self._mpp, nativeMpp)
            bundles[name] = (syntheticSpecs, annotatedSpecs, annotated)

        if not bundles["train"][0] and not bundles["train"][1]:
            raise ValueError(
                "The artifact training split has no tiles. Mine the clean pool "
                "('frozenqc artifactseg pool') or add annotations, then rebuild the split."
            )

        datasets: dict[str, ArtifactTileDataset] = {}
        for name, (syntheticSpecs, annotatedSpecs, annotated) in bundles.items():
            pixels = SlidePixelCache(self._reader, access)
            datasets[name] = ArtifactTileDataset(
                specs=syntheticSpecs + annotatedSpecs,
                pixels=pixels,
                compositor=self._compositor,
                annotations=annotated,
                tileSize=self._tileSize,
                mpp=self._mpp,
                seed=self._seed,
                screen=self._screen,
                maskCache=self._buildMaskCache(),
            )

        slideCounts = {
            name: len({spec.slideId for spec in datasets[name].specs}) for name in datasets
        }
        return DatasetBundle(
            train=datasets["train"],
            validation=datasets["validation"],
            trainSyntheticCount=len(bundles["train"][0]),
            trainAnnotatedCount=len(bundles["train"][1]),
            validationSyntheticCount=len(bundles["validation"][0]),
            validationAnnotatedCount=len(bundles["validation"][1]),
            slideCounts=slideCounts,
        )

    def _buildMaskCache(self):
        """Return the vacuolation mask cache, or ``None`` when not configured.

        The key covers everything that changes a mask: the density thresholds,
        the opening radius and the working resolution. A threshold change
        therefore misses rather than silently reading masks measured under the
        previous one -- which would be the worst possible failure here, since the
        cache exists to keep labels identical, not merely to make them fast.
        """
        if self._maskCacheDir is None or self._screen is None:
            return None
        import hashlib

        digest = hashlib.sha256(
            "|".join(
                str(value)
                for value in (
                    self._screen.solidDensity,
                    self._screen.uncertainDensity,
                    self._screen.vacuoleOpeningMicrons,
                    self._mpp,
                    self._tileSize,
                )
            ).encode()
        ).hexdigest()[:16]
        return VacuolationMaskCache(
            self._maskCacheDir / digest, digest, (self._tileSize, self._tileSize)
        )


def siteDistribution(patientIds: tuple[str, ...]) -> dict[str, int]:
    """Return how many patients each tissue source site contributes."""
    counts: dict[str, int] = {}
    for patientId in patientIds:
        site = siteOf(patientId)
        counts[site] = counts.get(site, 0) + 1
    return dict(sorted(counts.items()))


@dataclass(frozen=True, slots=True)
class PredictedSlide:
    """What inference on one slide produced.

    Attributes:
        slideId: The slide.
        status: ``ok``, ``skipped`` (already written) or ``failed``.
        artifactBurden: Affected tissue over total tissue.
        regionCount: Detected regions.
        laddersRun: Which ladder levels contributed.
        seconds: Wall-clock time.
        message: Detail, e.g. an error.
    """

    slideId: str
    status: str
    artifactBurden: float
    regionCount: int
    laddersRun: tuple[str, ...]
    seconds: float
    message: str = ""


@dataclass(frozen=True, slots=True)
class PredictionSummary:
    """Aggregate result of an inference run.

    Attributes:
        slides: Per-slide results in processing order.
        directory: Where the outputs were written.
    """

    slides: tuple[PredictedSlide, ...]
    directory: Path

    @property
    def processed(self) -> int:
        """Return how many slides were segmented."""
        return sum(1 for slide in self.slides if slide.status == "ok")

    @property
    def skipped(self) -> int:
        """Return how many slides were already written."""
        return sum(1 for slide in self.slides if slide.status == "skipped")

    @property
    def failed(self) -> int:
        """Return how many slides failed."""
        return sum(1 for slide in self.slides if slide.status == "failed")

    @property
    def medianSeconds(self) -> float:
        """Return the median time per segmented slide."""
        times = sorted(slide.seconds for slide in self.slides if slide.status == "ok")
        return float(times[len(times) // 2]) if times else 0.0


class PredictSlidesUseCase:
    """Segments whole slides and writes every output the brief asks for."""

    def __init__(
        self,
        reader: SlideReader,
        segmenter: object,
        writer: object,
        cohortWriter: object,
        thumbnailMaxSize: int,
        minRegionMicrons2: float,
        confidenceFloor: float,
        writeImages: bool = True,
    ) -> None:
        """Initialise the use case with its collaborators."""
        self._reader = reader
        self._segmenter = segmenter
        self._writer = writer
        self._cohortWriter = cohortWriter
        self._thumbnailMaxSize = thumbnailMaxSize
        self._minRegionMicrons2 = minRegionMicrons2
        self._confidenceFloor = confidenceFloor
        self._writeImages = writeImages

    def run(
        self,
        slides: tuple[tuple[str, str, Path], ...],
        limit: int | None = None,
        force: bool = False,
    ) -> PredictionSummary:
        """Segment the given slides.

        Args:
            slides: ``(slideId, patientId, path)`` triples.
            limit: Process at most this many.
            force: Re-segment slides whose outputs already exist.

        Returns:
            The per-slide summary.
        """
        from frozenqc.artifactseg.models import SlidePrediction
        from frozenqc.artifactseg.regions import (
            computeStatistics,
            extractRegions,
            removeSmallComponents,
        )

        results: list[PredictedSlide] = []
        statistics = []
        for index, (slideId, patientId, path) in enumerate(slides):
            if limit is not None and index >= limit:
                break
            started = time.time()
            existing = self._writer.directory / slideId / "summary.json"
            if not force and existing.is_file():
                results.append(
                    PredictedSlide(slideId, "skipped", 0.0, 0, (), 0.0, "already written")
                )
                continue
            try:
                with self._reader.open(path) as handle:
                    maps = self._segmenter.predict(handle)
                    thumbnail = (
                        handle.thumbnail(self._thumbnailMaxSize) if self._writeImages else None
                    )
                minAreaPixels = int(
                    round(self._minRegionMicrons2 / (maps.outputMpp * maps.outputMpp))
                )
                cleaned, removed = removeSmallComponents(maps.classMap, minAreaPixels)
                regions = extractRegions(
                    slideId=slideId,
                    classMap=cleaned,
                    confidence=maps.confidence,
                    outputMpp=maps.outputMpp,
                    scale=maps.scale,
                    nativeMpp=maps.nativeMpp,
                )
                record = computeStatistics(
                    slideId=slideId,
                    patientId=patientId,
                    classMap=cleaned,
                    confidence=maps.confidence,
                    tissue=maps.tissue,
                    outputMpp=maps.outputMpp,
                    scale=maps.scale,
                    nativeMpp=maps.nativeMpp,
                    laddersRun=maps.laddersRun,
                    resolutionLimited=maps.resolutionLimited,
                    confidenceFloor=self._confidenceFloor,
                    seconds=maps.seconds,
                    regions=regions,
                )
                prediction = SlidePrediction(
                    statistics=record,
                    classMap=cleaned,
                    confidence=maps.confidence,
                    regions=regions,
                    outputMpp=maps.outputMpp,
                    scale=maps.scale,
                    tissue=maps.tissue,
                    probabilities=maps.probabilities,
                    # The pre-post-processing map is kept only when the rule
                    # actually changed something, so an unchanged slide does not
                    # pay to store the same array twice.
                    rawClassMap=maps.classMap if removed else None,
                )
                self._writer.write(
                    prediction,
                    thumbnail=thumbnail,
                    writeImages=self._writeImages,
                    confidenceFloor=self._confidenceFloor,
                )
                statistics.append(record)
                results.append(
                    PredictedSlide(
                        slideId=slideId,
                        status="ok",
                        artifactBurden=record.artifactBurden,
                        regionCount=len(regions),
                        laddersRun=maps.laddersRun,
                        seconds=time.time() - started,
                    )
                )
            except (OSError, ValueError, RuntimeError) as error:
                _logger.warning("Failed to segment %s: %s", slideId, error)
                results.append(
                    PredictedSlide(slideId, "failed", 0.0, 0, (), time.time() - started, str(error))
                )
        if statistics:
            self._cohortWriter.write(tuple(statistics))
        return PredictionSummary(tuple(results), self._writer.directory)


@dataclass(frozen=True, slots=True)
class AnnotationSession:
    """A built annotation session.

    Attributes:
        path: The self-contained page written.
        sessionId: Its identifier, stamped into the file it saves.
        tileCount: Tiles presented.
        slideCount: Slides they came from.
        seedCount: Candidate polygons pre-drawn for the annotator to adopt.
    """

    path: Path
    sessionId: str
    tileCount: int
    slideCount: int
    seedCount: int


class BuildAnnotationSessionUseCase:
    """Selects tiles worth annotating and writes the annotation page."""

    def __init__(
        self,
        reader: SlideReader,
        outputsDir: Path,
        screenMpp: float,
        fineMpp: float,
        tileSize: int,
        readWorkers: int = 4,
    ) -> None:
        """Initialise the use case."""
        self._reader = reader
        self._outputsDir = outputsDir
        self._screenMpp = screenMpp
        self._fineMpp = fineMpp
        self._tileSize = tileSize
        self._readWorkers = readWorkers

    def run(
        self,
        slides: tuple[tuple[str, str, Path], ...],
        tilesPerSlide: int = 6,
        sessionId: str = "session",
        seed: int = 42,
        unbiased: bool = False,
    ) -> AnnotationSession:
        """Build a session over the given slides.

        Tiles are chosen where the deterministic rules see *something*, not at
        random and not where they see nothing. An annotator's time is the scarce
        resource in this whole module, and a session full of clean tissue spends
        it confirming the obvious. Clean tiles are still included -- a file with
        no negative evidence says nothing about where artifacts are absent -- but
        as a minority.

        Args:
            slides: ``(slideId, patientId, path)`` triples.
            tilesPerSlide: Tiles to present per slide.
            sessionId: Identifier for the session and its saved file.
            seed: Seed for tile selection.
            unbiased: Draw tiles uniformly over the tissue and show no pre-drawn
                outlines. Required for a test set: tiles picked and outlined by a
                rule would favour that rule, and any model trained on it.

        Returns:
            A record of what was written.
        """
        import cv2

        from frozenqc.artifactseg.annotate import AnnotationTask, buildSession, seedCandidates

        rng = np.random.default_rng(seed)
        tasks: list[AnnotationTask] = []
        seedTotal = 0
        for slideId, patientId, path in slides:
            try:
                with self._reader.open(path) as handle:
                    resolved = nativeMppOf(handle.metadata)
                    if resolved is None:
                        continue
                    nativeMpp = resolved[0]
                    image, scale = readSlideAtMpp(handle, self._screenMpp, self._readWorkers)
                    positions = self._choosePositions(image, tilesPerSlide, rng, unbiased)
                    level0Size = int(round(self._tileSize * self._fineMpp / nativeMpp))
                    for x, y in positions:
                        x0, y0 = int(round(x * scale)), int(round(y * scale))
                        tile = handle.readRegion((x0, y0), 0, (level0Size, level0Size))
                        if tile.shape[0] != self._tileSize:
                            tile = cv2.resize(
                                tile,
                                (self._tileSize, self._tileSize),
                                interpolation=cv2.INTER_AREA
                                if tile.shape[0] > self._tileSize
                                else cv2.INTER_LINEAR,
                            )
                        seeds = () if unbiased else seedCandidates(tile, self._fineMpp)
                        seedTotal += len(seeds)
                        tasks.append(
                            AnnotationTask(
                                slideId=slideId,
                                patientId=patientId,
                                x=x0,
                                y=y0,
                                mpp=self._fineMpp,
                                nativeMpp=nativeMpp,
                                tileSize=self._tileSize,
                                image=tile,
                                seeds=seeds,
                            )
                        )
            except (OSError, ValueError) as error:
                _logger.warning("Skipping %s for annotation: %s", slideId, error)

        directory = self._outputsDir / "artifactseg" / "annotate"
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"{sessionId}.html"
        target.write_text(buildSession(tuple(tasks), sessionId), encoding="utf-8")
        return AnnotationSession(
            path=target,
            sessionId=sessionId,
            tileCount=len(tasks),
            slideCount=len({task.slideId for task in tasks}),
            seedCount=seedTotal,
        )

    def _choosePositions(
        self, image: np.ndarray, count: int, rng: np.random.Generator, unbiased: bool = False
    ) -> tuple[tuple[int, int], ...]:
        """Return tile origins in the screening image's frame.

        Two thirds are drawn from where the local tissue density is *lowest* --
        vacuolated, torn or absent, i.e. where the interesting classes live --
        and one third uniformly over tissue, so the session carries negative
        evidence as well as positive.
        """
        import cv2

        grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        density = -np.log((grey.astype(np.float32) + 1.0) / 255.0)
        tissue = density > 0.15
        side = max(3, int(round(self._tileSize * self._fineMpp / self._screenMpp)))
        local = cv2.boxFilter(tissue.astype(np.float32), -1, (side, side), normalize=True)
        # Only positions where a whole tile fits and most of it is on section.
        valid = np.zeros_like(tissue)
        valid[: max(1, image.shape[0] - side), : max(1, image.shape[1] - side)] = True
        eligible = valid & (local > 0.35)
        ys, xs = np.nonzero(eligible)
        if xs.size == 0:
            return ()
        if unbiased:
            drawn = rng.choice(xs.size, size=min(count, xs.size), replace=False)
            return tuple((int(xs[index]), int(ys[index])) for index in drawn)
        suspicious = max(1, (count * 2) // 3)
        scores = local[ys, xs]
        order = np.argsort(scores)
        picks: list[int] = list(order[: min(suspicious * 8, order.size)])
        rng.shuffle(picks)
        chosen = picks[:suspicious]
        remaining = count - len(chosen)
        if remaining > 0 and xs.size > remaining:
            chosen.extend(rng.choice(xs.size, size=remaining, replace=False).tolist())
        return tuple((int(xs[index]), int(ys[index])) for index in chosen[:count])


@dataclass(frozen=True, slots=True)
class ExportedModelSummary:
    """What an export produced.

    Attributes:
        name: Bundle name.
        directory: Where the bundle was written.
        architecture: Architecture the weights were fitted with.
        sizeMb: Size of the weights file, in megabytes.
        embeddingDim: Width of the patch embedding the bundle exposes.
        bestEpoch: Epoch the exported weights were saved at.
        bestMacroDice: Validation macro Dice at that epoch.
        supervision: Where the training labels came from.
        annotatedTiles: Tiles in the run that carried human labels.
    """

    name: str
    directory: Path
    architecture: str
    sizeMb: float
    embeddingDim: int
    bestEpoch: int
    bestMacroDice: float
    supervision: str
    annotatedTiles: int


class ExportModelUseCase:
    """Turns a finished training run into a portable, loadable model bundle."""

    def __init__(self, checkpointDir: Path, runsDir: Path) -> None:
        """Initialise the use case.

        Args:
            checkpointDir: Directory holding the run's checkpoints.
            runsDir: Directory holding the run's ``run.json``, which carries the
                dataset counts the checkpoint does not.
        """
        self._checkpointDir = checkpointDir
        self._runsDir = runsDir

    def run(
        self,
        request: ExportRequest,
        destination: Path,
        mean: tuple[float, float, float],
        std: tuple[float, float, float],
    ) -> ExportedModelSummary:
        """Export the run's best checkpoint.

        The *best* checkpoint, never the last: the last is whatever the schedule
        happened to end on, and on a run that has begun to overfit it is strictly
        worse than the epoch that was selected on validation.

        Args:
            request: The :class:`~frozenqc.artifactseg.export.ExportRequest` to write.
            destination: Bundle directory to write into.
            mean: Per-channel normalisation mean used in training.
            std: Per-channel normalisation standard deviation used in training.

        Returns:
            An :class:`ExportedModelSummary`.
        """
        from frozenqc.artifactseg.export import exportModel

        checkpoint = self._checkpointDir / "best.pt"
        bundle = exportModel(checkpoint, destination, request, mean, std, self._readRun())
        return ExportedModelSummary(
            name=bundle.name,
            directory=bundle.directory,
            architecture=bundle.architecture,
            sizeMb=bundle.weightsPath.stat().st_size / 1e6,
            embeddingDim=bundle.embeddingDim,
            bestEpoch=bundle.bestEpoch,
            bestMacroDice=bundle.bestMacroDice,
            supervision=bundle.supervision,
            annotatedTiles=bundle.annotatedTiles,
        )

    def _readRun(self) -> dict[str, object] | None:
        """Return the run record, or ``None`` when it has not been written yet.

        A run that is still training has checkpoints but no ``run.json``, and
        exporting mid-run is a legitimate thing to do -- the weights are real, only
        the dataset counts are missing. So absence is reported and tolerated,
        never raised.
        """
        import json

        path = self._runsDir / "run.json"
        if not path.is_file():
            _logger.info("No run.json at %s; exporting without the dataset counts.", path)
            return None
        try:
            record: dict[str, object] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            _logger.warning("Could not read %s: %s.", path, error)
            return None
        return record


class ScoreBenchmarkUseCase:
    """Scores a checkpoint, and the rule baseline, against graded tiles.

    The rule is scored every time and not as a courtesy. Freezing damage can be
    measured from local tissue density in a few lines of OpenCV, and a network
    that cannot beat that measurement is not earning the checkpoint it costs.
    Reporting the two side by side is the only way that stays visible.
    """

    def __init__(self, benchmark, screen: CleanTileScreen, tissue) -> None:
        """Initialise the use case.

        Args:
            benchmark: The graded set to score against.
            screen: The screen whose density thresholds define freezing damage.
                The same object the pool was mined and the labels made with, so
                the baseline being scored is the project's own definition rather
                than one invented here.
            tissue: The tissue configuration section, for the ink thresholds.
        """
        self._benchmark = benchmark
        self._screen = screen
        self._tissue = tissue

    def ruleExtents(self) -> dict[str, dict[str, float]]:
        """Return the density rule's class extents for every tile.

        Three classes only: the rule can measure freezing damage, applied
        pigment and opaque dark material, and it has nothing to say about the
        other ten. Those are reported as absent rather than guessed, which is
        also why its recall on the set is not a ceiling for the model.
        """
        import cv2

        from frozenqc.artifactseg.cleanpool import measureVacuolation
        from frozenqc.artifactseg.constants import (
            CLASS_DARK_SPOT,
            CLASS_ICE_CRYSTAL,
            CLASS_MARKING_DYE,
            CLASS_NAMES,
            CLASS_TISSUE,
        )
        from frozenqc.preprocessing.marker import detectMarker

        extents: dict[str, dict[str, float]] = {}
        for tile, path in zip(self._benchmark.tiles, self._benchmark.tilePaths, strict=True):
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                _logger.warning("Benchmark tile %s could not be read.", path)
                continue
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            marker = detectMarker(
                rgb,
                self._tissue.markerSaturation,
                self._tissue.markerBlackValue,
                self._tissue.glassValue,
            )
            grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            dense = (-np.log((grey.astype(np.float32) + 1.0) / 255.0)) > 0.15
            tissueMask = dense & ~marker
            measured = measureVacuolation(tissueMask, self._benchmark.mpp, self._screen)
            dark = (grey < 60) & ~marker
            area = float(grey.size)
            intact = measured.footprint & ~measured.damaged & ~marker & ~dark
            extents[tile.tileId] = {
                CLASS_NAMES[CLASS_ICE_CRYSTAL]: float(measured.damaged.sum()) / area,
                CLASS_NAMES[CLASS_MARKING_DYE]: float(marker.sum()) / area,
                CLASS_NAMES[CLASS_DARK_SPOT]: float(dark.sum()) / area,
                CLASS_NAMES[CLASS_TISSUE]: float(intact.sum()) / area,
            }
        return extents

    def modelExtents(self, segmenter) -> dict[str, dict[str, float]]:
        """Return a segmenter's class extents for every tile."""
        import cv2

        from frozenqc.artifactseg.benchmark import extentsOfClassMap

        extents: dict[str, dict[str, float]] = {}
        for tile, path in zip(self._benchmark.tiles, self._benchmark.tilePaths, strict=True):
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                _logger.warning("Benchmark tile %s could not be read.", path)
                continue
            classMap, _ = segmenter.segmentImage(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            extents[tile.tileId] = extentsOfClassMap(classMap)
        return extents
