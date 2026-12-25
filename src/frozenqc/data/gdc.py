"""Finding and downloading more frozen sections from the NCI Genomic Data Commons.

Purpose:
    Build a balanced download list of open-access frozen slides, so the cohort can grow
    beyond one organ without fetching all 18,000 of them, and fetch complete slides with
    gdc-client, the download tool the NIH provides.

    On the GDC portal frozen sections are the slides whose experimental strategy is
    "Tissue Slide"; "Diagnostic Slide" is FFPE and is not requested.

Responsibilities:
    Query, selection, manifest and download. Opens no slide.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from datetime import datetime, time
from pathlib import Path
from time import monotonic, sleep

from frozenqc.core.constants import TEXT_ENCODING
from frozenqc.core.exceptions import DatasetError
from frozenqc.data.slides import FROZEN_SECTION_CODES, parseSlideName
from frozenqc.utils.logging import getLogger

_logger = getLogger(__name__)

FILES_URL = "https://api.gdc.cancer.gov/files"
_CHUNK = 1 << 20
# Outside TCGA a file name does not tell how the tissue was kept; the portal does.
_FROZEN_METHODS = frozenset({"Frozen", "Snap Frozen", "OCT"})
# What gdc-client reports when all of a slide is there but some of it is wrong.
_DAMAGED = re.compile(r"ERROR: ([0-9a-f-]+): File checksum is invalid")


@dataclass(frozen=True, slots=True)
class RemoteSlide:
    """One downloadable slide."""

    fileId: str
    fileName: str
    md5: str
    sizeBytes: int
    project: str
    patientId: str
    siteCode: str


def queryFrozenSlides(projects: Iterable[str], timeout: float = 60.0) -> list[RemoteSlide]:
    """Return every open-access frozen slide of the given projects.

    Raises:
        DatasetError: If the portal cannot be reached or answers unexpectedly.
    """
    found: list[RemoteSlide] = []
    for project in projects:
        terms = {
            "data_type": ["Slide Image"],
            "experimental_strategy": ["Tissue Slide"],
            "access": ["open"],
            "cases.project.project_id": [project],
        }
        body = {
            "filters": {
                "op": "and",
                "content": [
                    {"op": "in", "content": {"field": key, "value": value}}
                    for key, value in terms.items()
                ],
            },
            "fields": "file_id,file_name,md5sum,file_size,cases.samples.preservation_method",
            "size": "10000",
        }
        request = urllib.request.Request(
            FILES_URL, json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.load(response)
            found += parseHits(payload, project)
        except (OSError, ValueError, KeyError) as error:
            raise DatasetError(
                f"Could not query the GDC portal for {project}: {error}. If this network "
                "blocks it, run the command where the portal is reachable."
            ) from error
    return found


def parseHits(payload: dict, project: str) -> list[RemoteSlide]:
    """Turn a portal answer into slides, dropping anything that is not frozen tissue."""
    slides = []
    for hit in payload["data"]["hits"]:
        parsed = parseSlideName(hit["file_name"])
        if parsed is None or parsed[3] not in FROZEN_SECTION_CODES:
            continue
        samples = [sample for case in hit.get("cases", ()) for sample in case.get("samples", ())]
        kept = {sample.get("preservation_method") for sample in samples}
        if "FFPE" in kept or (not hit["file_name"].startswith("TCGA-") and not (kept and kept <= _FROZEN_METHODS)):
            continue
        slides.append(
            RemoteSlide(
                hit["file_id"], hit["file_name"], hit["md5sum"], int(hit["file_size"]),
                project, parsed[1], parsed[2],
            )
        )
    return slides


def chooseSlides(
    slides: Iterable[RemoteSlide],
    patientsPerProject: int,
    maxGigabytes: float,
    seed: int = 42,
    taken: Iterable[RemoteSlide] = (),
) -> list[RemoteSlide]:
    """Pick one slide per patient, spread over source sites, within a size budget.

    Sites are visited in turn, so a project is not represented by its largest
    contributor. Projects are visited in turn too, so a budget that runs out
    shortens every project instead of dropping the last ones.

    Patients on earlier lists (``taken``) are left out, and sites that are not on
    them come first.
    """
    generator = random.Random(seed)
    taken = list(taken)
    knownPatients = {slide.patientId for slide in taken}
    knownSites = {(slide.project, slide.siteCode) for slide in taken}
    queues: dict[str, list[RemoteSlide]] = {}
    byProject: dict[str, dict[str, dict[str, list[RemoteSlide]]]] = {}
    for slide in sorted(slides, key=lambda item: item.fileName):
        if slide.patientId in knownPatients:
            continue
        byProject.setdefault(slide.project, {}).setdefault(slide.siteCode, {}).setdefault(
            slide.patientId, []
        ).append(slide)
    for project, sites in sorted(byProject.items()):
        columns = []
        for site in sorted(sites):
            patients = sorted(sites[site])
            generator.shuffle(patients)
            columns.append([generator.choice(sites[site][patient]) for patient in patients])
        generator.shuffle(columns)
        columns.sort(key=lambda column: (project, column[0].siteCode) in knownSites)
        order = [
            column[row]
            for row in range(max(map(len, columns)))
            for column in columns
            if row < len(column)
        ]
        queues[project] = order[:patientsPerProject]
    chosen: list[RemoteSlide] = []
    remaining = maxGigabytes * 1e9
    for row in range(patientsPerProject):
        for project in sorted(queues):
            if row < len(queues[project]) and queues[project][row].sizeBytes <= remaining:
                chosen.append(queues[project][row])
                remaining -= queues[project][row].sizeBytes
    return chosen


def writeManifest(slides: list[RemoteSlide], directory: Path) -> Path:
    """Write ``slides.csv`` for this project and ``gdc_manifest.txt`` for gdc-client."""
    directory.mkdir(parents=True, exist_ok=True)
    table = directory / "slides.csv"
    with table.open("w", encoding=TEXT_ENCODING, newline="") as stream:
        writer = csv.DictWriter(stream, list(RemoteSlide.__dataclass_fields__))
        writer.writeheader()
        writer.writerows(asdict(slide) for slide in slides)
    _writeClientManifest(slides, directory / "gdc_manifest.txt")
    return table


def readManifest(table: Path) -> list[RemoteSlide]:
    """Read a ``slides.csv`` written by :func:`writeManifest`."""
    with table.open(encoding=TEXT_ENCODING, newline="") as stream:
        return [
            RemoteSlide(**{**row, "sizeBytes": int(row["sizeBytes"])})
            for row in csv.DictReader(stream)
        ]


@dataclass(frozen=True, slots=True)
class DailyWindow:
    """Hours of the day in which downloading is allowed, in local time.

    A window such as 22:00-06:00 runs over midnight.
    """

    start: time
    end: time

    @classmethod
    def parse(cls, text: str) -> DailyWindow:
        """Read ``HH:MM-HH:MM``.

        Raises:
            DatasetError: If the text has another form.
        """
        try:
            start, end = (datetime.strptime(part.strip(), "%H:%M").time() for part in text.split("-"))
        except ValueError as error:
            raise DatasetError(f"A window looks like 04:00-09:00, not {text!r}.") from error
        return cls(start, end)

    def isOpen(self, now: datetime | None = None) -> bool:
        """Return whether downloading is allowed at this moment."""
        clock = (now or datetime.now()).time()
        if self.start <= self.end:
            return self.start <= clock < self.end
        return clock >= self.start or clock < self.end


def slidePath(slide: RemoteSlide, root: Path) -> Path:
    """Return where a slide belongs: ``<root>/<file id>/<file>``, as gdc-client does it."""
    return root / slide.fileId / slide.fileName


def isComplete(slide: RemoteSlide, root: Path) -> bool:
    """Return whether a slide has been downloaded in full."""
    target = slidePath(slide, root)
    return target.is_file() and target.stat().st_size == slide.sizeBytes


def collect(slide: RemoteSlide, incoming: Path, root: Path) -> bool:
    """Check a slide gdc-client has finished and move its folder into the dataset.

    gdc-client writes to ``<incoming>/<file id>/`` and gives a file its real name only
    when all of it is there.

    Returns:
        Whether the slide is now in place.
    """
    folder = incoming / slide.fileId
    finished = folder / slide.fileName
    if not finished.is_file():
        return False
    digest = hashlib.md5(usedforsecurity=False)
    with finished.open("rb") as stream:
        while block := stream.read(_CHUNK):
            digest.update(block)
    if digest.hexdigest() != slide.md5:
        _logger.warning("%s failed its checksum and is fetched again.", slide.fileName)
        shutil.rmtree(folder)
        return False
    target = slidePath(slide, root).parent
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        if target.exists():
            finished.replace(target / slide.fileName)
            shutil.rmtree(folder, ignore_errors=True)
        else:
            # The whole folder in one step, so that no half-moved slide is ever seen.
            folder.replace(target)
    except OSError as error:
        # A virus scanner may hold a new file for a moment. It is moved in the next round.
        _logger.warning("%s could not be moved yet: %s", slide.fileName, error)
        return False
    return True


def runClient(
    slides: list[RemoteSlide], incoming: Path, tool: Path, connections: int, allowed: Callable[[], bool],
    patience: float = 900.0,
) -> None:
    """Let gdc-client fetch some slides in full; stop it when time is up.

    What it has fetched of an unfinished slide stays and is continued next time. A slide
    that arrived damaged is dropped, because continuing it would never repair it. After
    ``patience`` seconds without a single byte written the tool is stopped as well: it can
    wait for a dead connection for hours, and a fresh start gets a new one.
    """
    incoming.mkdir(parents=True, exist_ok=True)
    # The tool swaps its records of progress through the temporary folder. On Windows that
    # fails if the folder is on another drive, and a broken connection then ruins the slide.
    scratch = incoming / "tmp"
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(exist_ok=True)
    log = incoming / "gdc-client.log"
    alreadySaid = log.stat().st_size if log.is_file() else 0
    manifest = incoming / "manifest.txt"
    _writeClientManifest(slides, manifest)
    command = [
        str(tool.resolve()), "download", "-m", str(manifest.resolve()), "-d", str(incoming.resolve()),
        "-n", str(connections), "--retry-amount", "3", "--wait-time", "10", "--color_off",
        "--log-file", str(log.resolve()),
    ]
    windows = sys.platform == "win32"
    process = subprocess.Popen(
        command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW if windows else 0,
        env={**os.environ, **dict.fromkeys(("TEMP", "TMP", "TMPDIR"), str(scratch.resolve()))},
    )
    newest, since = _lastWrite(slides, incoming), monotonic()
    try:
        while process.poll() is None:
            if not allowed():
                return
            latest = _lastWrite(slides, incoming)
            if latest != newest:
                newest, since = latest, monotonic()
            elif monotonic() - since > patience:
                _logger.warning("Nothing arrived for %.0f minutes; the connection is made afresh.", patience / 60)
                return
            sleep(1)
    finally:
        if process.poll() is None:
            if windows:
                # The tool starts a second process of itself, which has to end too.
                subprocess.run(
                    ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                    capture_output=True, check=False, creationflags=subprocess.CREATE_NO_WINDOW,
                )
            else:
                process.terminate()
            process.wait(30)
        _dropDamaged(slides, incoming, log, alreadySaid)


def _lastWrite(slides: list[RemoteSlide], incoming: Path) -> int:
    """Return when any file of these slides was last written, 0 if there is none."""
    latest = 0
    for slide in slides:
        for path in (incoming / slide.fileId).rglob("*"):
            try:
                latest = max(latest, path.stat().st_mtime_ns)
            except OSError:
                # The tool replaces its records of progress while this looks at them.
                continue
    return latest


def _dropDamaged(slides: list[RemoteSlide], incoming: Path, log: Path, start: int) -> None:
    """Remove slides whose checksum the tool found wrong, so that they are fetched afresh."""
    if not log.is_file():
        return
    with log.open("rb") as stream:
        stream.seek(start)
        damaged = set(_DAMAGED.findall(stream.read().decode(TEXT_ENCODING, "replace")))
    for slide in slides:
        if slide.fileId in damaged and not (incoming / slide.fileId / slide.fileName).is_file():
            _logger.warning("%s arrived damaged and is fetched again.", slide.fileName)
            shutil.rmtree(incoming / slide.fileId, ignore_errors=True)


def _writeClientManifest(slides: list[RemoteSlide], path: Path) -> None:
    with path.open("w", encoding=TEXT_ENCODING, newline="\n") as stream:
        stream.write("id\tfilename\tmd5\tsize\tstate\n")
        for slide in slides:
            stream.write(f"{slide.fileId}\t{slide.fileName}\t{slide.md5}\t{slide.sizeBytes}\treleased\n")
