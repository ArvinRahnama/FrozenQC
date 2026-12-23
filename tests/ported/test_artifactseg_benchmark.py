"""Tests for the standing benchmark.

The benchmark exists because every other number this module produced was scored
against labels the module had painted itself, so it could not fall when the
model stopped working. These tests protect the properties that make this one
different: that it cannot be confused with an expert reading, that it scores a
method which finds nothing as finding nothing, and that a tile a method failed
on counts against it rather than vanishing.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from frozenqc.artifactseg.benchmark import (
    PROVENANCE_CONSENSUS,
    BenchmarkSet,
    BenchmarkTile,
    extentsOfClassMap,
    loadBenchmark,
    renderReport,
    scoreExtents,
    writeBenchmark,
)
from frozenqc.artifactseg.constants import (
    CLASS_ICE_CRYSTAL,
    CLASS_NAMES,
    CLASS_TISSUE,
    PROVENANCE_EXPERT,
    TEST_SET_PROVENANCES,
)


def _tile(
    tileId: str,
    ice: float = 0.0,
    usable: float = 1.0,
    patientId: str = "P1",
    **extents,
) -> BenchmarkTile:
    """Return one graded tile."""
    seen = {name: value for name, value in extents.items() if value}
    if ice:
        seen["iceCrystal"] = ice
    return BenchmarkTile(
        tileId=tileId,
        slideId=f"{patientId}-01A",
        patientId=patientId,
        extents=seen,
        usable=usable,
        judgeCount=3,
    )


def _set(tiles, directory: Path) -> BenchmarkSet:
    """Return a benchmark over the given tiles."""
    return BenchmarkSet(
        name="test",
        provenance=PROVENANCE_CONSENSUS,
        mpp=0.5,
        tileSize=512,
        tiles=tuple(tiles),
        directory=directory,
        method="fixture",
    )


def test_consensusIsNotATestSetProvenance() -> None:
    # The whole point of naming it separately. A consensus reading is enough to
    # catch a detector that finds nothing and is not a pathologist; if it ever
    # becomes selectable as test material, this module has quietly started
    # reporting agreement with itself as clinical accuracy.
    assert PROVENANCE_CONSENSUS not in TEST_SET_PROVENANCES
    assert PROVENANCE_CONSENSUS != PROVENANCE_EXPERT


def test_anExpertSetIsRefusedRatherThanScored(tmp_path: Path) -> None:
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "name": "sealed",
                "provenance": PROVENANCE_EXPERT,
                "mpp": 0.5,
                "tileSize": 512,
                "tiles": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="test material"):
        loadBenchmark(tmp_path)


def test_aMethodThatFindsNothingScoresZero(tmp_path: Path) -> None:
    benchmark = _set([_tile(f"t{index}.png", ice=0.4) for index in range(10)], tmp_path)
    result = scoreExtents(benchmark, "silent", {})
    assert result.judgedDamaged == 10
    assert result.predictedDamaged == 0
    assert result.damagedHits == 0
    assert result.recall == 0.0
    assert result.precision != result.precision, "precision should be undefined, not 100%"


def test_aTileTheMethodFailedOnCountsAgainstIt(tmp_path: Path) -> None:
    # Not skipped, not dropped from the denominator. A method that crashed on a
    # tile did not detect what was in it.
    benchmark = _set([_tile("a.png", ice=0.4), _tile("b.png", ice=0.4)], tmp_path)
    result = scoreExtents(benchmark, "partial", {"a.png": {"iceCrystal": 0.4}})
    assert result.judgedDamaged == 2
    assert result.damagedHits == 1
    assert result.recall == pytest.approx(0.5)


def test_perfectAgreementScoresPerfectly(tmp_path: Path) -> None:
    tiles = [_tile("a.png", ice=0.4), _tile("b.png", fold=0.3), _tile("c.png", usable=1.0)]
    benchmark = _set(tiles, tmp_path)
    result = scoreExtents(
        benchmark,
        "oracle",
        {
            "a.png": {"iceCrystal": 0.4, "tissue": 1.0},
            "b.png": {"fold": 0.3, "tissue": 1.0},
            "c.png": {"tissue": 1.0},
        },
    )
    assert result.recall == 1.0
    assert result.precision == 1.0
    byName = {score.className: score for score in result.classScores}
    assert byName["iceCrystal"].hits == 1
    assert byName["fold"].hits == 1


def test_firingEverywhereIsCaughtByPrecisionNotRecall(tmp_path: Path) -> None:
    # The failure mode opposite to silence, and the one the user reported by eye:
    # a model that condemns everything scores full recall. Precision, read next
    # to the flagged count, is what exposes it.
    tiles = [_tile("a.png", ice=0.4)] + [_tile(f"c{i}.png") for i in range(9)]
    benchmark = _set(tiles, tmp_path)
    result = scoreExtents(
        benchmark, "alarmist", {tile.tileId: {"iceCrystal": 0.9} for tile in tiles}
    )
    assert result.recall == 1.0
    assert result.precision == pytest.approx(0.1)
    assert result.predictedDamaged == 10


def test_theReportCarriesItsOwnProvenance(tmp_path: Path) -> None:
    # A table of percentages travels; the caveat has to travel inside it.
    benchmark = _set([_tile("a.png", ice=0.4)], tmp_path)
    report = renderReport(benchmark, [scoreExtents(benchmark, "m", {})])
    assert "not expert" in report
    assert "not the sealed test arm" in report
    assert "fixture" in report


def test_aRoundTripPreservesEveryGrading(tmp_path: Path) -> None:
    tiles = [_tile("a.png", ice=0.4, usable=0.3), _tile("b.png", fold=0.2, usable=0.9)]
    written = _set(tiles, tmp_path)
    writeBenchmark(written)
    reloaded = loadBenchmark(tmp_path)
    assert reloaded.tiles == written.tiles
    assert reloaded.method == written.method
    assert reloaded.mpp == written.mpp


def test_classMapExtentsSumToOne() -> None:
    classMap = np.zeros((10, 10), dtype=np.uint8)
    classMap[:5] = CLASS_TISSUE
    classMap[5:8] = CLASS_ICE_CRYSTAL
    extents = extentsOfClassMap(classMap)
    assert sum(extents.values()) == pytest.approx(1.0)
    assert extents[CLASS_NAMES[CLASS_ICE_CRYSTAL]] == pytest.approx(0.3)


def test_theFrozenBenchmarkOnDiskIsLoadableAndUnchanged() -> None:
    # Guards the file the project's published recall is quoted from. If a later
    # change makes it unreadable, or someone grows it after a poor result, the
    # number in the documents stops referring to anything.
    directory = Path("outputs/artifactseg/benchmark/blind-120")
    if not (directory / "manifest.json").is_file():
        pytest.skip("the blind-120 benchmark has not been frozen in this checkout")
    benchmark = loadBenchmark(directory)
    assert len(benchmark.tiles) == 120
    assert len({tile.slideId for tile in benchmark.tiles}) == 40
    assert all(tile.judgeCount == 3 for tile in benchmark.tiles)
    damaged = sum(tile.damagedFraction > 0.10 for tile in benchmark.tiles)
    assert damaged == 93, f"the graded set now says {damaged} damaged tiles, not 93"


def test_scoringCanBeRestrictedToHeldOutPatients(tmp_path: Path) -> None:
    """The check that was missing when the first encouraging number appeared.

    A benchmark drawn at random across a cohort overlaps whatever split the model
    was trained under -- on the real one, 23 of 37 patients. Scoring that overlap
    as though it were held out inflates every figure by an unknown amount, and
    nothing in the arithmetic notices.
    """
    seen = [_tile(f"seen{index}.png", ice=0.4, patientId="TRAINED") for index in range(6)]
    unseen = [_tile(f"new{index}.png", ice=0.4, patientId="HELDOUT") for index in range(4)]
    benchmark = _set(seen + unseen, tmp_path)

    # A model that memorised the slides it trained on and generalises to nothing.
    predicted = {tile.tileId: {"iceCrystal": 0.4} for tile in seen}

    everything = scoreExtents(benchmark, "all", predicted)
    assert everything.recall == pytest.approx(0.6), "fixture no longer shows the inflation"
    assert everything.tileCount == 10
    assert everything.patientCount == 2

    heldOut = scoreExtents(benchmark, "held out", predicted, patients=frozenset({"HELDOUT"}))
    assert heldOut.recall == 0.0, "training patients leaked into the held-out figure"
    assert heldOut.tileCount == 4
    assert heldOut.patientCount == 1


def test_theSubsetFiltersByPatientNotBySlide(tmp_path: Path) -> None:
    # Two tiles from one slide are not independent observations, and neither are
    # two slides from one patient. Filtering by slide would leave a patient's
    # other section in the "held-out" arm.
    tiles = [
        BenchmarkTile(
            tileId=f"{section}.png",
            slideId=f"TCGA-02-0001-01A-01-{section}",
            patientId="TCGA-02-0001",
            extents={"iceCrystal": 0.4},
            usable=0.5,
            judgeCount=3,
        )
        for section in ("BS1", "TS1")
    ]
    benchmark = _set(tiles, tmp_path)
    result = scoreExtents(benchmark, "x", {}, patients=frozenset({"TCGA-02-0001"}))
    assert result.tileCount == 2, "sections of one patient were split apart"
    assert result.patientCount == 1


def test_theReportStatesHowMuchWasScored(tmp_path: Path) -> None:
    # A recall over eleven patients and one over thirty-seven are different
    # claims, and a table that omits the denominator invites the confusion.
    benchmark = _set([_tile("a.png", ice=0.4), _tile("b.png", ice=0.4)], tmp_path)
    report = renderReport(benchmark, [scoreExtents(benchmark, "m", {})])
    assert "tiles" in report and "patients" in report


def test_patientIsDerivedWhenAManifestPredatesTheField(tmp_path: Path) -> None:
    # The first manifest was written before leakage was checked for. It must keep
    # loading, and must group by patient rather than treating each slide as one.
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "name": "old",
                "provenance": PROVENANCE_CONSENSUS,
                "mpp": 0.5,
                "tileSize": 512,
                "tiles": [
                    {
                        "tileId": "a.png",
                        "slideId": "TCGA-02-0001-01A-01-BS1",
                        "extents": {},
                        "usable": 1.0,
                        "judgeCount": 3,
                    },
                    {
                        "tileId": "b.png",
                        "slideId": "TCGA-02-0001-01A-01-TS1",
                        "extents": {},
                        "usable": 1.0,
                        "judgeCount": 3,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    benchmark = loadBenchmark(tmp_path)
    assert {tile.patientId for tile in benchmark.tiles} == {"TCGA-02-0001"}
