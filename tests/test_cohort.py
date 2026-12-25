"""Slides, splits, annotations, downloads and configuration."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from frozenqc.artifactseg.constants import CLASS_NAMES
from frozenqc.artifactseg.models import AnnotationRegion, AnnotationShape
from frozenqc.config.service import loadConfig
from frozenqc.core.exceptions import ConfigurationError, DataIntegrityError, DatasetError
from frozenqc.data import gdc
from frozenqc.data.slides import SlideRoot, indexSlides
from frozenqc.data.splits import ARMS, CohortSplit, extendSplit, loadSplit, newestSplit, writeSplit
from frozenqc.multilabel.dataset import EpochSampler
from frozenqc.multilabel.evaluate import _blocks, humanOnly, rasteriseMultiLabel
from frozenqc.multilabel.taxonomy import bitsOf

DEFAULT = Path("configs/default.yaml")


def touch(root: Path, *names: str) -> None:
    for name in names:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(b"x")


def test_indexKeepsFrozenSectionsFromSeveralRoots(tmp_path: Path) -> None:
    touch(tmp_path / "a", "u1/TCGA-02-0001-01A-01-TS1.aa.svs", "u2/TCGA-02-0001-01Z-00-DX1.bb.svs", "notes.svs")
    touch(tmp_path / "b", "u3/TCGA-A3-0002-01A-01-BS1.cc.svs")
    manifest = indexSlides([SlideRoot(tmp_path / "a", "TCGA-GBM"), SlideRoot(tmp_path / "b")])
    assert {(s.slideId, s.project, s.siteCode) for s in manifest.slides} == {
        ("TCGA-02-0001-01A-01-TS1", "TCGA-GBM", "02"), ("TCGA-A3-0002-01A-01-BS1", "TCGA-KIRC", "A3")}


def test_duplicateSlidesAndMissingRootsAreErrors(tmp_path: Path) -> None:
    touch(tmp_path, "a/TCGA-02-0001-01A-01-TS1.aa.svs", "b/TCGA-02-0001-01A-01-TS1.bb.svs")
    with pytest.raises(DataIntegrityError):
        indexSlides([SlideRoot(tmp_path)])
    with pytest.raises(DataIntegrityError):
        indexSlides([SlideRoot(tmp_path / "gone")])


def test_theCommittedSplitIsDisjointAndItsTestArmIsLocked() -> None:
    split = loadSplit()
    everyone = [patient for patients in split.arms.values() for patient in patients]
    assert len(everyone) == len(set(everyone))
    with pytest.raises(DataIntegrityError):
        split.patients("lockedTest")
    sites = {patient.split("-")[1] for patient in split.patients("testExternal")}
    assert not sites & {p.split("-")[1] for p in split.patients("train") | split.patients("validation")}


def test_aPatientInTwoArmsIsRefused() -> None:
    arms = {arm: () for arm in ARMS}
    with pytest.raises(DataIntegrityError):
        CohortSplit({**arms, "train": ("P1",), "validation": ("P1",)})


def test_anEditedSplitFileIsRefused(tmp_path: Path) -> None:
    path = tmp_path / "split.json"
    writeSplit(CohortSplit({**{arm: () for arm in ARMS}, "train": ("P1", "P2")}), "test", path)
    record = json.loads(path.read_text())
    record["arms"]["train"].remove("P2")
    path.write_text(json.dumps(record))
    with pytest.raises(DataIntegrityError):
        loadSplit(path)


def region(name: str, box: tuple[int, int, int, int], provenance: str = "expert") -> AnnotationRegion:
    left, top, right, bottom = box
    corners = np.array([[left, top], [right, top], [right, bottom], [left, bottom]], dtype=np.int32)
    return AnnotationRegion("S", CLASS_NAMES.index(name), provenance, AnnotationShape.POLYGON, corners, 0.5, "x")


def test_handDrawnOverlapsKeepBothClassesAndSilenceStaysUnknown() -> None:
    regions = [region("fold", (0, 0, 60, 99)), region("iceCrystal", (40, 0, 80, 99))]
    targets = rasteriseMultiLabel(regions, (0, 0), (100, 100), 1.0)
    assert targets[50, 50, 0] == bitsOf("fold", "iceCrystal")
    assert targets[50, 20, 0] == bitsOf("fold") and targets[50, 20, 1] & bitsOf("iceCrystal")
    assert targets[50, 95, 0] == 0 and targets[50, 95, 1] & bitsOf("fold")
    clean = rasteriseMultiLabel([region("tissue", (0, 0, 99, 99))], (0, 0), (100, 100), 1.0)
    assert clean[50, 50, 0] == 0 and not clean[50, 50, 1] & bitsOf("fold", "iceCrystal")


def test_onlyPeopleSupplyTestLabels() -> None:
    kept = humanOnly([region("fold", (0, 0, 9, 9), p) for p in ("expert", "reviewed", "assisted", "rule")])
    assert [item.provenance for item in kept] == ["expert", "reviewed"]


def test_everyEpochDrawsAFreshSubsetWithoutRepeats() -> None:
    from frozenqc.artifactseg.dataset import TileSpec

    specs = tuple(TileSpec(f"S{i // 10}", f"P{i // 10}", i, 0, "synthetic") for i in range(200))
    sampler = EpochSampler(specs, 60, seed=1)
    first = list(sampler)
    sampler.epoch = 1
    second = list(sampler)
    assert len(first) == len({index for _, index in first}) == 60
    assert {epoch for epoch, _ in second} == {1} and {i for _, i in first} != {i for _, i in second}


def remote(project: str, site: str, patient: int, size: int = 10**9) -> gdc.RemoteSlide:
    name = f"TCGA-{site}-{patient:04d}-01A-01-TS1.x.svs"
    return gdc.RemoteSlide(f"{project}{site}{patient}", name, "0", size, project, name[:12], site)


def test_downloadsAreBalancedOverProjectsAndSites() -> None:
    slides = [remote("TCGA-A", "S1", i) for i in range(50)] + [remote("TCGA-A", "S2", i) for i in range(3)]
    slides += [remote("TCGA-B", "S3", i) for i in range(50)]
    chosen = gdc.chooseSlides(slides, 6, 1000)
    assert [s.project for s in chosen].count("TCGA-A") == 6
    assert sum(s.siteCode == "S2" for s in chosen) == 3
    small = gdc.chooseSlides(slides, 6, 4)
    assert sorted(s.project for s in small) == ["TCGA-A", "TCGA-A", "TCGA-B", "TCGA-B"]
    known = [slide for slide in slides if slide.siteCode == "S1"][:40]
    more = gdc.chooseSlides(slides, 5, 1000, taken=known)
    assert not {s.patientId for s in more} & {s.patientId for s in known}
    assert [s.siteCode for s in more if s.project == "TCGA-A"][0] == "S2"


def test_portalAnswersAreFilteredToFrozenSlides() -> None:
    hit = {"file_id": "1", "md5sum": "0", "file_size": 5}
    payload = {"data": {"hits": [{**hit, "file_name": "TCGA-A3-0002-01A-01-BS1.c.svs"},
                                 {**hit, "file_name": "TCGA-A3-0002-01Z-00-DX1.c.svs"}]}}
    assert [s.patientId for s in gdc.parseHits(payload, "TCGA-KIRC")] == ["TCGA-A3-0002"]


def test_slidesOutsideTcgaCountAsFrozenOnlyIfThePortalSaysSo() -> None:
    def hit(name: str, *methods: str) -> dict:
        samples = [{"preservation_method": method} for method in methods]
        return {"file_id": "1", "md5sum": "0", "file_size": 5, "file_name": name, "cases": [{"samples": samples}]}

    hits = [hit("HCM-BROD-0041-C64-01A-01-S1-HE.x.svs", "Frozen"), hit("HCM-BROD-0042-C64-01B-01-S1-HE.x.svs", "FFPE"),
            hit("HCM-BROD-0043-C64-01A-01-S1-HE.x.svs"), hit("TCGA-A3-0002-01A-01-BS1.x.svs", "FFPE"),
            hit("TCGA-A3-0003-01A-01-BS1.x.svs", "Unknown")]
    kept = gdc.parseHits({"data": {"hits": hits}}, "X")
    assert [s.patientId for s in kept] == ["HCM-BROD-0041-C64", "TCGA-A3-0003"]


def test_onlyCompleteAndIntactSlidesReachTheDataset(tmp_path: Path) -> None:
    content = b"slide" * 100
    good = gdc.RemoteSlide("1", "a.svs", hashlib.md5(content).hexdigest(), len(content), "TCGA-X", "P", "S")
    bad = gdc.RemoteSlide("2", "b.svs", "0" * 32, len(content), "TCGA-X", "P", "S")
    incoming, root = tmp_path / "incoming", tmp_path / "root"
    touch(incoming, "1/a.svs.partial")
    assert not gdc.collect(good, incoming, root) and (incoming / "1" / "a.svs.partial").is_file()
    for slide in (good, bad):
        (incoming / slide.fileId).mkdir(exist_ok=True)
        (incoming / slide.fileId / slide.fileName).write_bytes(content)
    (incoming / "1" / "a.svs.partial").unlink()
    assert gdc.collect(good, incoming, root) and gdc.isComplete(good, root) and not (incoming / "1").exists()
    assert (root / "1" / "a.svs").read_bytes() == content
    assert not gdc.collect(bad, incoming, root) and not gdc.isComplete(bad, root) and not (incoming / "2").exists()


def test_unknownSettingsAreErrorsAndOverridesApply(tmp_path: Path) -> None:
    assert loadConfig(DEFAULT, None, ["multilabel.epochs=3"]).multilabel.epochs == 3
    for bad in ("multilabel.epoch=3", "multilabel.epochs=three", "multilabel.tileSize=500"):
        with pytest.raises(ConfigurationError):
            loadConfig(DEFAULT, None, [bad])


def test_testTilesAreDrawnBlindToTheRuleAndAssistedOnesAreNot() -> None:
    from frozenqc.application.artifactseg_use_cases import BuildAnnotationSessionUseCase

    image = np.full((400, 800, 3), 120, dtype=np.uint8)
    image[::2, 400:] = 250
    builder = BuildAnnotationSessionUseCase(None, Path("."), 4.0, 0.5, 512, 1)
    blind = builder._choosePositions(image, 60, np.random.default_rng(0), True)
    assisted = builder._choosePositions(image, 60, np.random.default_rng(0), False)
    assert 0.35 < np.mean([x > 370 for x, _ in blind]) < 0.65
    assert np.mean([x > 370 for x, _ in assisted]) > 0.75


def test_touchingRegionsAreScoredAsOneBlock() -> None:
    regions = [region("fold", (0, 0, 60, 60)), region("tear", (50, 50, 90, 90)), region("fold", (500, 0, 520, 9))]
    assert sorted(_blocks(regions)) == [(0, 0, 90, 90), (500, 0, 520, 9)]


def test_downloadsKeepToTheirHours(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess
    import sys
    from datetime import datetime

    window = gdc.DailyWindow.parse("04:00-09:00")
    hours = [h for h in range(24) if window.isOpen(datetime(2026, 1, 1, h))]
    assert hours == [4, 5, 6, 7, 8]
    night = gdc.DailyWindow.parse("22:00-06:00")
    assert night.isOpen(datetime(2026, 1, 1, 23)) and not night.isOpen(datetime(2026, 1, 1, 12))
    with pytest.raises(DatasetError):
        gdc.DailyWindow.parse("4am")

    tool = tmp_path / "gdc-client"
    started, folders = [], []
    real = subprocess.Popen
    incoming = tmp_path / "incoming"
    broken = "3f90256b-1386-4e10-a5a2-c372e45f2538"
    touch(incoming, f"{broken}/b.svs.partial")
    touch(incoming, "1/a.svs.partial")

    def popen(command, **options):
        if command[0] == str(tool.resolve()):
            folders.append(Path(options["env"]["TEMP"]))
            (incoming / "gdc-client.log").write_text(f"2026-01-01 04:00:00,0: ERROR: {broken}: File checksum is invalid\n")
            started.append(real([sys.executable, "-c", "import time; time.sleep(60)"], **options))
            return started[-1]
        return real(command, **options)

    monkeypatch.setattr(subprocess, "Popen", popen)
    answers = iter([True, False])
    slide = gdc.RemoteSlide("1", "a.svs", "0", 10**6, "TCGA-X", "P", "S")
    damaged = gdc.RemoteSlide(broken, "b.svs", "0", 10**6, "TCGA-X", "P", "S")
    gdc.runClient([slide, damaged], incoming, tool, 2, lambda: next(answers))
    assert started[0].poll() is not None
    # Its temporary files stay on the disk of the slides, and only the damaged slide is dropped.
    assert folders == [(incoming / "tmp").resolve()]
    assert (incoming / "1" / "a.svs.partial").is_file() and not (incoming / broken).exists()
    assert (tmp_path / "incoming" / "manifest.txt").read_text().splitlines()[1] == "1\ta.svs\t0\t1000000\treleased"
    # A connection that has died is given up although there is time left.
    gdc.runClient([slide], incoming, tool, 2, lambda: True, patience=0.5)
    assert started[1].poll() is not None and (incoming / "1" / "a.svs.partial").is_file()


def test_newOrgansJoinWithoutMovingAnyone(tmp_path: Path) -> None:
    old = CohortSplit({**{arm: () for arm in ARMS if arm != "testOrgans"}, "train": ("A", "B"), "lockedTest": ("L",)})
    slides = [("A", "GBM"), ("L", "GBM")] + [(f"K{i}", "KIRC") for i in range(8)] + [(f"S{i}", "STAD") for i in range(5)]
    new = extendSplit(old, slides, ["STAD"])
    assert set(new.arms["testOrgans"]) == {f"S{i}" for i in range(5)}
    assert len(new.arms["validation"]) == 2 and len(new.arms["train"]) == 8
    assert {"A", "B"} <= set(new.arms["train"]) and new.arms["lockedTest"] == ("L",)
    assert extendSplit(new, slides, ["STAD"]).fingerprint == new.fingerprint
    with pytest.raises(DataIntegrityError):
        extendSplit(new, slides, ["KIRC"])
    writeSplit(old, "one", tmp_path / "cohort_v1.json")
    writeSplit(new, "two", tmp_path / "cohort_v2.json")
    assert newestSplit(tmp_path)[0] == 2


class Squares:
    """A picklable dataset whose items take different times."""

    def __len__(self) -> int:
        return 23

    def __getitem__(self, key: object) -> object:
        import time

        if key == "broken":
            raise ValueError("broken item")
        time.sleep(0.002 * (hash(key) % 5))
        return key


def test_threadsKeepTheOrderAndPassOnErrors() -> None:
    from frozenqc.multilabel.dataset import ThreadedLoader

    batches = list(ThreadedLoader(Squares(), 4, 6, join=list))
    assert [item for batch in batches for item in batch] == list(range(23)) and len(batches[-1]) == 3
    sampled = ThreadedLoader(Squares(), 4, 6, sampler=list(range(10, 20)), join=list)
    assert list(sampled) == [[10, 11, 12, 13], [14, 15, 16, 17]] and len(sampled) == 2
    with pytest.raises(ValueError, match="broken item"):
        list(ThreadedLoader(Squares(), 1, 2, sampler=[1, "broken", 2], join=list))


class Canvases:
    """Tissue with one small spot in a corner, and wide ice in half of it."""

    def __len__(self) -> int:
        return 100

    def __getitem__(self, key: tuple[int, int]) -> object:
        from frozenqc.multilabel.dataset import CanvasSample

        targets = np.zeros((128, 128, 2), dtype=np.uint16)
        targets[:, :64, 0] = bitsOf("iceCrystal")
        targets[100:103, 120:123, 0] = bitsOf("darkSpot")
        # Marked, but unknown at the same time: nothing to aim at.
        targets[0, 0] = bitsOf("tear")
        picture = np.zeros((64, 64, 3), dtype=np.uint8)
        return CanvasSample(
            np.zeros((128, 128, 3), dtype=np.uint8), targets, picture, 1.0, 0,
            np.zeros((5, 3), dtype=np.uint8), str(key[1]),
        )


def test_everyStepSeesManyPiecesOfTissueAndSmallArtifactsAreShown() -> None:
    from collections import Counter

    from frozenqc.multilabel.dataset import ThreadedLoader, ViewFeed

    class Order(list):
        epoch = 0

    def steps(aimed: float) -> list:
        order = Order((0, index) for index in range(30))
        canvases = ThreadedLoader(Canvases(), 1, 3, order, join=lambda items: items[0])
        feed = ViewFeed(canvases, order, 8, 4, 12, aimed, 64, seed=3)
        found = [(batch.patients, corners) for batch, corners in feed]
        assert len(found) == len(feed) == 15
        return found

    aimed, blind = steps(1.0), steps(0.0)
    assert aimed == steps(1.0)
    for found in (aimed, blind):
        assert all(len(set(patients)) == 8 for patients, _ in found)
        assert set(Counter(name for patients, _ in found for name in patients).values()) == {4}
        assert all(0 <= edge <= 64 and edge % 4 == 0 for _, corners in found for _, *place in corners for edge in place)

    def shown(found: list) -> float:
        return np.mean([y <= 100 < y + 64 and x <= 120 < x + 64 for _, corners in found for _, y, x in corners])

    assert shown(aimed) > 0.45 > 0.3 > shown(blind)
