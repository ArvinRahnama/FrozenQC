"""A standing measurement of whether this detector detects anything.

Purpose:
    Score a checkpoint against tiles that were graded independently of it, and
    against the rule baseline, so detection is a number this project produces
    routinely rather than one it produced once.

    **This exists because every metric the module had was measured against its
    own synthetic labels.** Validation macro Dice reached 0.9273 while recall on
    real damage was 6.5%, and the two never contradicted each other, because the
    labels validation scored against were painted by the same generators the
    model was fitted to. A number that cannot fall when the model stops working
    is not a measurement. The set here can.

    **The judgement is a consensus, not an expert reading, and the difference is
    load-bearing.** Each tile was graded by three independent judges working
    from a written rubric, none of them shown the model's output or each other's.
    That is enough to catch a detector that finds nothing; it is *not* a
    pathologist, and :data:`PROVENANCE_CONSENSUS` is deliberately absent from
    :data:`frozenqc.artifactseg.constants.TEST_SET_PROVENANCES` so this set can never
    be mistaken for the sealed test arm or reported as clinical accuracy. It is a
    regression harness. The sealed test set still has to be read by someone
    qualified, and until it is, no accuracy claim survives contact with it.

    **The rule baseline is scored alongside the model on purpose.** Freezing
    damage can be measured directly from local tissue density in four lines of
    OpenCV. If a trained network cannot beat that, the honest thing is to know
    it, and to say so, rather than to report the network's number alone.

Responsibilities:
    Loading a frozen benchmark, scoring per-class presence and whole-tile
    detection, and writing the report. No model loading, no slide access, no
    inference: callers supply per-tile class extents from wherever they came.

Dependencies:
    NumPy and the artifactseg layer. Deliberately no torch, so the scoring can
    be tested and run without a GPU.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Mapping, Sequence

import numpy as np

from frozenqc.artifactseg.constants import ARTIFACT_CLASSES, CLASS_NAMES

# The provenance of a multi-judge consensus reading. Named here rather than in
# the shared constants because it must never enter PROVENANCE_ORDER: doing so
# would make it selectable as training supervision or as a test arm, and it is
# neither. It is a yardstick this module holds itself to.
PROVENANCE_CONSENSUS: Final[str] = "consensus"

# Share of a tile a class must cover before it counts as present. Below a
# twentieth of the frame, judges and a segmentation map disagree about extent
# for reasons that have nothing to do with whether the artifact is there.
PRESENCE_THRESHOLD: Final[float] = 0.05

# Share of a tile that must be damaged before the tile counts as damaged. This
# is the number the whole-tile recall is quoted at.
DAMAGE_THRESHOLD: Final[float] = 0.10


@dataclass(frozen=True, slots=True)
class BenchmarkTile:
    """One graded tile.

    Attributes:
        tileId: File name of the tile within the benchmark's ``tiles``directory.
        slideId: The slide it came from, so a result can be traced back.
        patientId: The patient the slide belongs to. Carried because a
            benchmark drawn at random across a cohort overlaps whatever split
            the model was trained under, and scoring the overlap as though it
            were held out is the oldest way to publish a number that means
            nothing. Two tiles from one slide are not independent, so the
            filtering is by patient, never by tile.
        extents: Judged share of the tile per class name. Classes the judges did
            not see are absent rather than zero, which is the same thing here and
            keeps the file small.
        usable: Judged share of the tile that is readable tissue.
        judgeCount: How many independent judges contributed.
    """

    tileId: str
    slideId: str
    patientId: str
    extents: dict[str, float]
    usable: float
    judgeCount: int

    def extentOf(self, className: str) -> float:
        """Return the judged extent of one class, zero when unseen."""
        return float(self.extents.get(className, 0.0))

    @property
    def damagedFraction(self) -> float:
        """Return the judged share of the tile covered by any artifact class."""
        return float(
            sum(self.extentOf(CLASS_NAMES[index]) for index in ARTIFACT_CLASSES)
        )


@dataclass(frozen=True, slots=True)
class BenchmarkSet:
    """A frozen set of graded tiles.

    Attributes:
        name: Identifier, used in report filenames.
        provenance: Always :data:`PROVENANCE_CONSENSUS`. Present as a field so a
            future expert-read set can reuse every line of this module without
            the two being confusable in a report.
        mpp: Microns per pixel the tiles were cut at.
        tileSize: Tile side length in pixels.
        tiles: The graded tiles, in a fixed order.
        directory: Where the manifest and the ``tiles`` directory live.
        method: One paragraph on how the grading was produced, carried in the
            manifest and reprinted in every report, so a number from this set
            cannot be quoted without its provenance travelling alongside it.
    """

    name: str
    provenance: str
    mpp: float
    tileSize: int
    tiles: tuple[BenchmarkTile, ...]
    directory: Path
    method: str

    @property
    def tilePaths(self) -> tuple[Path, ...]:
        """Return the path to each tile's image."""
        return tuple(self.directory / "tiles" / tile.tileId for tile in self.tiles)


@dataclass(frozen=True, slots=True)
class ClassScore:
    """Presence agreement for one class.

    Attributes:
        className: The class scored.
        judged: Tiles the judges put above the presence threshold.
        predicted: Tiles the scored method put above it.
        hits: Tiles both did.
    """

    className: str
    judged: int
    predicted: int
    hits: int

    @property
    def recall(self) -> float:
        """Return the share of judged tiles that were found."""
        return self.hits / self.judged if self.judged else float("nan")

    @property
    def precision(self) -> float:
        """Return the share of predictions that were right."""
        return self.hits / self.predicted if self.predicted else float("nan")


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    """What one method scored on one benchmark.

    Attributes:
        label: What was scored -- a checkpoint name, or the rule baseline.
        tileCount: Tiles actually scored, which is fewer than the benchmark
            holds whenever a subset was requested.
        patientCount: Distinct patients behind those tiles. Reported because a
            recall figure over eleven patients and one over thirty-seven are not
            the same kind of claim.
        classScores: Per-class presence agreement.
        judgedDamaged: Tiles the judges called damaged.
        predictedDamaged: Tiles the method called damaged.
        damagedHits: Tiles both did.
        usableSpearman: Rank correlation between judged and predicted readable
            tissue. Reported because a detector can score respectably on
            presence while having no idea how much of a tile survives.
        usableMeanAbsolute: Mean absolute difference in readable-tissue share.
    """

    label: str
    tileCount: int
    patientCount: int
    classScores: tuple[ClassScore, ...]
    judgedDamaged: int
    predictedDamaged: int
    damagedHits: int
    usableSpearman: float
    usableMeanAbsolute: float

    @property
    def recall(self) -> float:
        """Return whole-tile recall on damage."""
        return self.damagedHits / self.judgedDamaged if self.judgedDamaged else float("nan")

    @property
    def precision(self) -> float:
        """Return whole-tile precision on damage.

        Read this next to :attr:`predictedDamaged` and never alone. A method that
        fires six times out of a hundred and twenty cannot be wrong often, and
        the 100% it scores says nothing about whether it works.
        """
        return self.damagedHits / self.predictedDamaged if self.predictedDamaged else float("nan")


def patientOfSlide(slideId: str) -> str:
    """Return the patient a TCGA slide barcode belongs to.

    The first three hyphen-separated fields of a TCGA barcode identify the
    patient. Present so a manifest written before patients were recorded still
    loads with the right grouping rather than silently treating every slide as
    its own patient, which would defeat the leakage check entirely.
    """
    parts = slideId.split("-")
    return "-".join(parts[:3]) if len(parts) >= 3 else slideId


def loadBenchmark(directory: Path) -> BenchmarkSet:
    """Load a frozen benchmark from its manifest.

    Args:
        directory: Directory holding ``manifest.json`` and ``tiles/``.

    Returns:
        The loaded set.

    Raises:
        FileNotFoundError: If there is no manifest there.
        ValueError: If the manifest claims a provenance this module will not
            score, which is every provenance but the consensus one -- an expert
            set belongs in the sealed test arm, not in a regression harness.
    """
    manifestPath = directory / "manifest.json"
    if not manifestPath.is_file():
        raise FileNotFoundError(f"No benchmark manifest at {manifestPath}.")
    record = json.loads(manifestPath.read_text(encoding="utf-8"))
    provenance = str(record["provenance"])
    if provenance != PROVENANCE_CONSENSUS:
        raise ValueError(
            f"{manifestPath} claims provenance {provenance!r}. This module scores "
            f"{PROVENANCE_CONSENSUS!r} sets only; an expert or reviewed set is test "
            "material and must not be scored repeatedly during development."
        )
    return BenchmarkSet(
        name=str(record["name"]),
        provenance=provenance,
        mpp=float(record["mpp"]),
        tileSize=int(record["tileSize"]),
        method=str(record.get("method", "")),
        directory=directory,
        tiles=tuple(
            BenchmarkTile(
                tileId=str(tile["tileId"]),
                slideId=str(tile["slideId"]),
                patientId=str(tile.get("patientId") or patientOfSlide(str(tile["slideId"]))),
                extents={str(name): float(value) for name, value in tile["extents"].items()},
                usable=float(tile["usable"]),
                judgeCount=int(tile["judgeCount"]),
            )
            for tile in record["tiles"]
        ),
    )


def writeBenchmark(benchmark: BenchmarkSet) -> Path:
    """Write a benchmark's manifest, and return its path."""
    path = benchmark.directory / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "name": benchmark.name,
                "provenance": benchmark.provenance,
                "mpp": benchmark.mpp,
                "tileSize": benchmark.tileSize,
                "method": benchmark.method,
                "tiles": [
                    {
                        "tileId": tile.tileId,
                        "slideId": tile.slideId,
                        "patientId": tile.patientId,
                        "extents": tile.extents,
                        "usable": tile.usable,
                        "judgeCount": tile.judgeCount,
                    }
                    for tile in benchmark.tiles
                ],
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    return path


def scoreExtents(
    benchmark: BenchmarkSet,
    label: str,
    predicted: Mapping[str, Mapping[str, float]],
    presenceThreshold: float = PRESENCE_THRESHOLD,
    damageThreshold: float = DAMAGE_THRESHOLD,
    patients: "frozenset[str] | None" = None,
) -> BenchmarkResult:
    """Score per-tile class extents against the judged ones.

    Pure arithmetic on two dictionaries. Whatever produced the extents -- a
    checkpoint, the density rule, a published model -- is scored the same way, so
    the comparison between them is not a comparison of two scoring scripts.

    Args:
        benchmark: The graded set.
        label: What is being scored, for the report.
        predicted: Class extents per tile id, as a share of the tile. A tile
            missing from this mapping is scored as predicting nothing, which is
            what a method that failed on a tile in fact did.
        presenceThreshold: Share a class must cover to count as present.
        damageThreshold: Share of artifact a tile must carry to count as damaged.
        patients: When given, only tiles from these patients are scored. This is
            how a held-out figure is produced from a benchmark that was drawn at
            random across the cohort and therefore overlaps the training split.

    Returns:
        The scored result.
    """
    tiles = tuple(
        tile for tile in benchmark.tiles if patients is None or tile.patientId in patients
    )
    scores: list[ClassScore] = []
    for index in ARTIFACT_CLASSES:
        className = CLASS_NAMES[index]
        judged = predictedCount = hits = 0
        for tile in tiles:
            byJudges = tile.extentOf(className) > presenceThreshold
            byMethod = float(predicted.get(tile.tileId, {}).get(className, 0.0)) > presenceThreshold
            judged += byJudges
            predictedCount += byMethod
            hits += byJudges and byMethod
        scores.append(
            ClassScore(
                className=className, judged=judged, predicted=predictedCount, hits=hits
            )
        )

    judgedDamaged = predictedDamaged = damagedHits = 0
    judgedUsable: list[float] = []
    predictedUsable: list[float] = []
    for tile in tiles:
        byTile = predicted.get(tile.tileId, {})
        methodDamage = sum(
            float(byTile.get(CLASS_NAMES[index], 0.0)) for index in ARTIFACT_CLASSES
        )
        byJudges = tile.damagedFraction > damageThreshold
        byMethod = methodDamage > damageThreshold
        judgedDamaged += byJudges
        predictedDamaged += byMethod
        damagedHits += byJudges and byMethod
        judgedUsable.append(tile.usable)
        predictedUsable.append(float(byTile.get(CLASS_NAMES[1], 0.0)))

    return BenchmarkResult(
        label=label,
        tileCount=len(tiles),
        patientCount=len({tile.patientId for tile in tiles}),
        classScores=tuple(scores),
        judgedDamaged=judgedDamaged,
        predictedDamaged=predictedDamaged,
        damagedHits=damagedHits,
        usableSpearman=_spearman(np.array(judgedUsable), np.array(predictedUsable)),
        usableMeanAbsolute=float(
            np.abs(np.array(judgedUsable) - np.array(predictedUsable)).mean()
        )
        if judgedUsable
        else float("nan"),
    )


def _spearman(left: np.ndarray, right: np.ndarray) -> float:
    """Return Spearman's rank correlation, without pulling in SciPy.

    Ties are handled by averaging ranks, which is what SciPy does; the module is
    kept free of a SciPy dependency because it is imported by the CLI on every
    invocation and this is the only statistic it needs.
    """
    if left.size < 3 or right.size < 3:
        return float("nan")
    ranked = [_rank(left), _rank(right)]
    if ranked[0].std() == 0.0 or ranked[1].std() == 0.0:
        return float("nan")
    return float(np.corrcoef(ranked[0], ranked[1])[0, 1])


def _rank(values: np.ndarray) -> np.ndarray:
    """Return average ranks, ties shared."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    ranks[order] = np.arange(values.size, dtype=np.float64)
    sortedValues = values[order]
    start = 0
    for index in range(1, values.size + 1):
        if index == values.size or sortedValues[index] != sortedValues[start]:
            if index - start > 1:
                ranks[order[start:index]] = ranks[order[start:index]].mean()
            start = index
    return ranks


def extentsOfClassMap(classMap: np.ndarray) -> dict[str, float]:
    """Return the share of a class map covered by each class."""
    total = float(classMap.size)
    counts = np.bincount(classMap.ravel(), minlength=len(CLASS_NAMES))
    return {
        CLASS_NAMES[index]: float(count) / total
        for index, count in enumerate(counts[: len(CLASS_NAMES)])
        if count
    }


def renderReport(benchmark: BenchmarkSet, results: Sequence[BenchmarkResult]) -> str:
    """Return the markdown report for one or more scored methods."""
    lines: list[str] = [
        f"# Benchmark: {benchmark.name}",
        "",
        f"{len(benchmark.tiles)} tiles at {benchmark.tileSize} px / {benchmark.mpp} um per pixel, "
        f"from {len({tile.slideId for tile in benchmark.tiles})} slides.",
        "",
        "**Provenance: consensus, not expert.** These gradings are a multi-judge "
        "reading against a written rubric. They are enough to show a detector "
        "that finds nothing, and they are not a pathologist. No number below is "
        "clinical accuracy, and this set is not the sealed test arm.",
        "",
    ]
    if benchmark.method:
        lines += ["> " + benchmark.method.replace("\n", "\n> "), ""]

    lines += [
        "## Whole-tile detection",
        "",
        "| method | tiles | patients | judged damaged | flagged | recall | precision |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for result in results:
        lines.append(
            f"| {result.label} | {result.tileCount} | {result.patientCount} | "
            f"{result.judgedDamaged} | {result.predictedDamaged} | "
            f"{_percent(result.recall)} | {_percent(result.precision)} |"
        )
    lines += [
        "",
        "Precision is meaningless without the flagged count beside it: a method "
        "that fires three times cannot be wrong often.",
        "",
        "## Readable tissue",
        "",
        "| method | rank correlation | mean absolute difference |",
        "| --- | ---: | ---: |",
    ]
    for result in results:
        lines.append(
            f"| {result.label} | {result.usableSpearman:+.3f} | {result.usableMeanAbsolute:.3f} |"
        )

    lines += [
        "",
        "## Per class",
        "",
        "Counted over the same tiles as the first row above.",
        "",
        "| class | judged |",
    ]
    header = "| --- | ---: |"
    for result in results:
        lines[-1] += f" {result.label} fired (hit) |"
        header += " ---: |"
    lines.append(header)
    for position, index in enumerate(ARTIFACT_CLASSES):
        className = CLASS_NAMES[index]
        judged = results[0].classScores[position].judged if results else 0
        row = f"| {className} | {judged} |"
        for result in results:
            score = result.classScores[position]
            row += f" {score.predicted} ({score.hits}) |"
        lines.append(row)
    return "\n".join(lines) + "\n"


def _percent(value: float) -> str:
    """Return a fraction as a percentage, or a dash when undefined."""
    return "--" if value != value else f"{value * 100:.1f}%"
