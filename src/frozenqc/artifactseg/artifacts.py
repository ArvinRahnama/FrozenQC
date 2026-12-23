"""Writing what whole-slide inference produced.

Purpose:
    Persist the maps, the region records, the statistics and the pictures, in
    formats the rest of the platform and a human reader can both consume.

    **The maps are stored quantised, and that is a decision about disk rather
    than about precision.** Fifteen labels of float probability at 1 um/px over
    this cohort is roughly a terabyte, on a machine with 131 GB free. The default
    is therefore a compressed ``uint8`` class map plus a ``uint8`` winning-class
    confidence -- about 30 MB a slide -- with full per-class probabilities written
    only when explicitly asked for, per slide. The quantisation step is 1/255 of
    a probability, which is far below the run-to-run variation of the model
    itself, so nothing that matters is lost; what would be lost is the ability to
    hold the cohort at all.

    **The raw map is written before post-processing when the two differ.**
    Removing small components is a rule, and a rule has to be auditable against
    what it removed.

Responsibilities:
    Serialisation and layout. No inference, no statistics, no drawing.

Dependencies:
    Standard library, NumPy, OpenCV, and the artifactseg/core layers.
"""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from frozenqc.artifactseg.constants import (
    ARTIFACTSEG_DIRNAME,
    CLASS_NAMES,
    LEVEL_FINE,
    PREDICTION_DIRNAME,
)
from frozenqc.artifactseg.models import SlideArtifactStatistics, SlidePrediction
from frozenqc.artifactseg.regions import regionsToRows, statisticsToDict
from frozenqc.artifactseg.visualize import (
    artifactOnly,
    confidenceMap,
    legend,
    overlay,
    regionCrop,
)
from frozenqc.core.constants import TEXT_ENCODING
from frozenqc.utils.logging import getLogger

_logger = getLogger(__name__)

# Region crops written per slide, largest first. A cap rather than all of them:
# a heavily damaged slide carries thousands of regions, and a directory of
# thousands of crops is not a review aid.
_MAX_CROPS = 24


class PredictionWriter:
    """Writes one slide's prediction to the outputs tree."""

    def __init__(self, outputsDir: Path, experimentId: str, screenMpp: float = 0.0) -> None:
        """Initialise the writer.

        Args:
            outputsDir: Root outputs directory.
            experimentId: The run that produced the predictions. Predictions live
                under it so two models' outputs for the same slide cannot
                overwrite each other, which is the whole point of a comparison.
            screenMpp: The ladder's screening resolution. Given, maps from a run
                where the fine pass did not fire are stored at it rather than at
                the assembled resolution -- an exact reduction and a fourfold
                saving. Zero keeps every map at full assembled size.
        """
        self._dir = outputsDir / ARTIFACTSEG_DIRNAME / PREDICTION_DIRNAME / experimentId
        self._experimentId = experimentId
        self._screenMpp = float(screenMpp)

    @property
    def directory(self) -> Path:
        """Return the directory predictions are written to."""
        return self._dir

    def write(
        self,
        prediction: SlidePrediction,
        thumbnail: np.ndarray | None = None,
        writeImages: bool = True,
        confidenceFloor: float = 0.5,
    ) -> Path:
        """Write every output for one slide.

        Args:
            prediction: The slide's prediction.
            thumbnail: Optional RGB thumbnail to draw the overlays on. Without
                one only the machine-readable outputs are written -- an overlay
                needs something to overlay.
            writeImages: Write the pictures as well as the data.
            confidenceFloor: Probability below which a pixel is hatched as
                uncertain.

        Returns:
            The directory written to.
        """
        slideDir = self._dir / prediction.slideId
        slideDir.mkdir(parents=True, exist_ok=True)
        self._writeMaps(slideDir, prediction)
        self._writeStatistics(slideDir, prediction)
        self._writeRegions(slideDir, prediction)
        if writeImages and thumbnail is not None:
            self._writeImages(slideDir, prediction, thumbnail, confidenceFloor)
        return slideDir

    def _writeMaps(self, slideDir: Path, prediction: SlidePrediction) -> None:
        """Persist the class map, the confidence and any raw or full arrays.

        **Stored at the resolution that was actually measured, not the one the
        maps are assembled at.** When the fine pass does not run, every output
        pixel is the screen's own answer upsampled with nearest neighbour, so
        saving at ``candidateMpp`` writes four bytes where the measurement
        supports one -- interpolation, stored as if it were data. Measured on this
        cohort that is 214-291 MB a slide, about 204 GB over 815 slides on a disk
        with 125 GB free: the run could not have finished.

        The reduction is exact, not lossy. The upsample was nearest neighbour, so
        sampling it back down at the same integer factor recovers the screen's
        pixels bit for bit. ``mpp`` is written alongside so no reader has to
        infer the geometry.
        """
        factor = self._storageFactor(prediction)
        payload: dict[str, np.ndarray] = {
            "classMap": self._reduce(prediction.classMap, factor),
            "confidence": self._reduce(prediction.confidence, factor),
            "mpp": np.asarray(prediction.outputMpp * factor, dtype=np.float32),
            "scale": np.asarray(prediction.scale * factor, dtype=np.float32),
        }
        # The tissue mask travels with the maps because every number in
        # summary.json was measured inside it. Without it a later reader
        # re-deriving one from the thumbnail gets a slightly different mask and
        # cannot reproduce the figures, and any re-render of the review images
        # silently reverts to painting predictions over bare glass. It is a
        # binary mask, so it costs almost nothing once compressed.
        if prediction.tissue is not None:
            payload["tissue"] = self._reduce(
                np.asarray(prediction.tissue, dtype=np.uint8), factor
            )
        if prediction.rawClassMap is not None:
            payload["rawClassMap"] = self._reduce(prediction.rawClassMap, factor)
        if prediction.probabilities is not None:
            payload["probabilities"] = np.ascontiguousarray(
                prediction.probabilities, dtype=np.uint8
            )
        np.savez_compressed(slideDir / "maps.npz", **payload)

    def _storageFactor(self, prediction: SlidePrediction) -> int:
        """Return the integer factor the maps may be stored down by, losslessly.

        One whenever the fine pass contributed: those pixels are real
        measurements at the assembled resolution and must not be thrown away.
        """
        if self._screenMpp <= 0.0 or LEVEL_FINE in prediction.statistics.laddersRun:
            return 1
        factor = int(round(self._screenMpp / max(prediction.outputMpp, 1e-6)))
        return max(1, factor)

    @staticmethod
    def _reduce(array: np.ndarray, factor: int) -> np.ndarray:
        """Return the array sampled down by an integer factor, or unchanged at 1."""
        values = np.asarray(array, dtype=np.uint8)
        if factor <= 1:
            return np.ascontiguousarray(values)
        return np.ascontiguousarray(values[::factor, ::factor])

    def _writeStatistics(self, slideDir: Path, prediction: SlidePrediction) -> None:
        """Write the per-slide summary JSON."""
        record = statisticsToDict(prediction.statistics)
        record["experimentId"] = self._experimentId
        record["outputMpp"] = prediction.outputMpp
        record["scale"] = prediction.scale
        record["classVocabulary"] = list(CLASS_NAMES)
        record["createdAt"] = datetime.now(UTC).isoformat()
        with (slideDir / "summary.json").open("w", encoding=TEXT_ENCODING) as stream:
            json.dump(record, stream, indent=2, ensure_ascii=False)

    def _writeRegions(self, slideDir: Path, prediction: SlidePrediction) -> None:
        """Write the region records as CSV, and their masks as JSON."""
        rows = regionsToRows(prediction.regions)
        path = slideDir / "regions.csv"
        with path.open("w", newline="", encoding=TEXT_ENCODING) as stream:
            fields = (
                list(rows[0])
                if rows
                else [
                    "slideId",
                    "class",
                    "x",
                    "y",
                    "width",
                    "height",
                    "areaPixels",
                    "areaMicrons2",
                    "confidence",
                    "minConfidence",
                    "detectedAtMpp",
                    "nativeMpp",
                ]
            )
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        masks = [
            {
                "class": record.className,
                "x": record.x,
                "y": record.y,
                "width": record.width,
                "height": record.height,
                "detectedAtMpp": record.detectedAtMpp,
                "rle": list(record.maskRle),
            }
            for record in prediction.regions
            if record.maskRle
        ]
        if masks:
            with (slideDir / "region_masks.json").open("w", encoding=TEXT_ENCODING) as stream:
                json.dump({"slideId": prediction.slideId, "regions": masks}, stream)

    def _writeImages(
        self,
        slideDir: Path,
        prediction: SlidePrediction,
        thumbnail: np.ndarray,
        confidenceFloor: float,
    ) -> None:
        """Write the overlay, the artifact-only view, confidence and crops."""
        # Uncertainty is only reported over tissue. Off the section the model has
        # an opinion about bare glass, which is not a finding, and hatching it
        # covers the whole slide in a texture that hides what the overlay exists
        # to show.
        uncertain = prediction.confidence < int(round(confidenceFloor * 255))
        if prediction.tissue is not None:
            uncertain = uncertain & prediction.tissue
        _writeRgb(slideDir / "thumbnail.png", thumbnail)
        _writeRgb(
            slideDir / "overlay.png",
            overlay(
                thumbnail,
                prediction.classMap,
                uncertain=uncertain,
                tissue=prediction.tissue,
            ),
        )
        # Rendered at the thumbnail's size, like the overlay above, so all four
        # pictures align and none of them is a gigapixel file. At map resolution
        # the largest slides here compose 961-megapixel PNGs; the authoritative
        # full-resolution data is in maps.npz, and these are for looking at.
        reviewSize = (thumbnail.shape[1], thumbnail.shape[0])
        _writeRgb(
            slideDir / "artifacts.png",
            artifactOnly(
                prediction.classMap, uncertain, size=reviewSize, tissue=prediction.tissue
            ),
        )
        _writeRgb(
            slideDir / "confidence.png",
            confidenceMap(prediction.confidence, prediction.tissue, size=reviewSize),
        )
        _writeRgb(slideDir / "legend.png", legend())
        cropDir = slideDir / "crops"
        cropDir.mkdir(exist_ok=True)
        thumbScale = prediction.scale * prediction.classMap.shape[1] / max(thumbnail.shape[1], 1)
        for index, record in enumerate(prediction.regions[:_MAX_CROPS]):
            crop = regionCrop(thumbnail, record, thumbScale)
            if crop.size > 3:
                _writeRgb(
                    cropDir / f"{index:03d}_{record.className}.png",
                    crop,
                )


class CohortSummaryWriter:
    """Writes the cohort-level tables a batch run produces."""

    def __init__(self, outputsDir: Path, experimentId: str) -> None:
        """Initialise the writer."""
        self._dir = outputsDir / ARTIFACTSEG_DIRNAME / PREDICTION_DIRNAME / experimentId
        self._experimentId = experimentId

    def write(self, statistics: tuple[SlideArtifactStatistics, ...]) -> tuple[Path, Path]:
        """Write the per-slide burden table and a readable summary.

        Returns:
            The CSV and Markdown paths.
        """
        self._dir.mkdir(parents=True, exist_ok=True)
        csvPath = self._dir / "cohort.csv"
        classes = [name for name in CLASS_NAMES if name not in ("background", "tissue")]
        with csvPath.open("w", newline="", encoding=TEXT_ENCODING) as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "slideId",
                    "patientId",
                    "nativeMpp",
                    "laddersRun",
                    "tissueAreaMicrons2",
                    "artifactBurden",
                    "uncertainFraction",
                    "seconds",
                    "resolutionLimited",
                    *classes,
                ]
            )
            for record in statistics:
                burdens = {burden.className: burden.fractionOfTissue for burden in record.burdens}
                writer.writerow(
                    [
                        record.slideId,
                        record.patientId,
                        round(record.nativeMpp, 4),
                        "+".join(record.laddersRun),
                        round(record.tissueAreaMicrons2, 1),
                        round(record.artifactBurden, 6),
                        round(record.uncertainFractionOfTissue, 6),
                        round(record.processingSeconds, 2),
                        int(record.resolutionLimited),
                        *[round(burdens.get(name, 0.0), 6) for name in classes],
                    ]
                )
        markdownPath = self._dir / "cohort.md"
        markdownPath.write_text(self._markdown(statistics, classes), encoding=TEXT_ENCODING)
        return csvPath, markdownPath

    def _markdown(self, statistics: tuple[SlideArtifactStatistics, ...], classes: list[str]) -> str:
        """Return a readable cohort summary, over the slides that can carry one.

        **Resolution-limited slides are counted and then excluded.** A slide
        scanned coarser than the model was fitted at is out of distribution at
        every ladder level, and its numbers exist so the fact is visible rather
        than because they mean anything: one such slide read 95.72% burden, 47%
        bubbleEdge at confidence 0.91, which was upsampling blur being read as
        defocus. Averaging those into a cohort median publishes a figure that the
        per-slide files each declare unusable. Measured on this cohort, including
        them moves the median burden from 11.4% to 10.8%.
        """
        if not statistics:
            return f"# Artifact segmentation: {self._experimentId}\n\nNo slides processed.\n"
        limited = tuple(record for record in statistics if record.resolutionLimited)
        usable = tuple(record for record in statistics if not record.resolutionLimited)
        if not usable:
            return (
                f"# Artifact segmentation: {self._experimentId}\n\n"
                f"All {len(statistics)} slides are resolution-limited. No burden can be "
                "reported: every one is scanned coarser than the model was fitted at.\n"
            )
        statistics = usable
        burdens = np.asarray(
            [
                [
                    next(
                        (b.fractionOfTissue for b in record.burdens if b.className == name),
                        0.0,
                    )
                    for name in classes
                ]
                for record in statistics
            ]
        )
        total = np.asarray([record.artifactBurden for record in statistics])
        seconds = np.asarray([record.processingSeconds for record in statistics])
        lines = [
            f"# Artifact segmentation: {self._experimentId}",
            "",
            f"Slides: **{len(statistics)}** usable"
            + (f", **{len(limited)}** excluded as resolution-limited" if limited else "")
            + "  ",
            f"Median artifact burden: **{np.median(total):.1%}** "
            f"(p5 {np.percentile(total, 5):.1%}, p95 {np.percentile(total, 95):.1%})  ",
            f"Median time per slide: **{np.median(seconds):.1f} s**",
            "",
            "Burden is affected tissue area over total tissue area, per class. "
            "A class at zero fired nowhere; it was still looked for.",
            "",
            "| class | median | p95 | slides >1% | slides >10% |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for index, name in enumerate(classes):
            column = burdens[:, index]
            lines.append(
                f"| {name} | {np.median(column):.2%} | {np.percentile(column, 95):.2%} "
                f"| {int((column > 0.01).sum())} | {int((column > 0.10).sum())} |"
            )
        if limited:
            patients = sorted({record.patientId for record in limited})
            lines += [
                "",
                f"## Excluded: {len(limited)} resolution-limited slide(s)",
                "",
                "Scanned coarser than the model was fitted at, so out of distribution at "
                "every ladder level rather than only the fine one. Every figure above is "
                "computed without them; they carry `resolutionLimited` in `cohort.csv` and "
                "in their own `summary.json`, and their burdens are not measurements.",
                "",
                f"Patients affected: {', '.join(patients)}.",
            ]
        ladders = sorted({"+".join(record.laddersRun) for record in statistics})
        lines += [
            "",
            f"Ladder levels run: {', '.join(ladders)}.",
            "",
            "A slide whose ladder omits `fine` was screened but never examined at "
            "full resolution, either because nothing was flagged or because its "
            "native resolution is too coarse to refine.",
            "",
        ]
        return "\n".join(lines)


def _writeRgb(path: Path, image: np.ndarray) -> None:
    """Write an RGB array as a PNG."""
    array = np.asarray(image)
    if array.ndim == 2:
        array = cv2.cvtColor(array, cv2.COLOR_GRAY2RGB)
    cv2.imwrite(str(path), cv2.cvtColor(array, cv2.COLOR_RGB2BGR))
