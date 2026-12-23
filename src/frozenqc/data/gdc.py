"""Finding and downloading more frozen sections from the NCI Genomic Data Commons.

Purpose:
    Build a balanced download list of open-access TCGA frozen slides, so the cohort
    can grow beyond one organ without fetching all 18,000 of them, and download it
    with checksums and resume.

    On the GDC portal frozen sections are the slides whose experimental strategy is
    "Tissue Slide"; "Diagnostic Slide" is FFPE and is not requested.

Responsibilities:
    Query, selection, manifest and download. Opens no slide.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from datetime import datetime, time
from pathlib import Path

from frozenqc.core.constants import TEXT_ENCODING
from frozenqc.core.exceptions import DatasetError
from frozenqc.data.slides import FROZEN_SECTION_CODES, parseSlideName
from frozenqc.utils.logging import getLogger

_logger = getLogger(__name__)

FILES_URL = "https://api.gdc.cancer.gov/files"
DATA_URL = "https://api.gdc.cancer.gov/data"
_CHUNK = 1 << 20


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
            "fields": "file_id,file_name,md5sum,file_size",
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
        slides.append(
            RemoteSlide(
                hit["file_id"], hit["file_name"], hit["md5sum"], int(hit["file_size"]),
                project, parsed[1], parsed[2],
            )
        )
    return slides


def chooseSlides(
    slides: Iterable[RemoteSlide], patientsPerProject: int, maxGigabytes: float, seed: int = 42
) -> list[RemoteSlide]:
    """Pick one slide per patient, spread over source sites, within a size budget.

    Sites are visited in turn, so a project is not represented by its largest
    contributor. Projects are visited in turn too, so a budget that runs out
    shortens every project instead of dropping the last ones.
    """
    generator = random.Random(seed)
    queues: dict[str, list[RemoteSlide]] = {}
    byProject: dict[str, dict[str, dict[str, list[RemoteSlide]]]] = {}
    for slide in sorted(slides, key=lambda item: item.fileName):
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
    with (directory / "gdc_manifest.txt").open("w", encoding=TEXT_ENCODING, newline="\n") as stream:
        stream.write("id\tfilename\tmd5\tsize\tstate\n")
        for slide in slides:
            stream.write(f"{slide.fileId}\t{slide.fileName}\t{slide.md5}\t{slide.sizeBytes}\treleased\n")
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


def isComplete(slide: RemoteSlide, root: Path) -> bool:
    """Return whether a slide has been downloaded in full."""
    target = root / slide.project / slide.fileName
    return target.is_file() and target.stat().st_size == slide.sizeBytes


def download(
    slide: RemoteSlide, root: Path, timeout: float = 120.0, allowed: Callable[[], bool] = lambda: True
) -> Path | None:
    """Download one slide to ``<root>/<project>/<file>`` and verify its checksum.

    A finished file is not fetched again and a partial one is continued.

    Args:
        slide: What to download.
        root: Where to put it.
        timeout: Seconds without data before giving up.
        allowed: Asked again and again; once it says no, the download pauses and
            keeps what it has.

    Returns:
        The file, or ``None`` if the download was paused.

    Raises:
        DatasetError: If the checksum does not match.
    """
    target = root / slide.project / slide.fileName
    if isComplete(slide, root):
        return target
    if not allowed():
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    have = partial.stat().st_size if partial.is_file() else 0
    if have < slide.sizeBytes:
        request = urllib.request.Request(
            f"{DATA_URL}/{slide.fileId}", headers={"Range": f"bytes={have}-"} if have else {}
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            # A server that ignores the range sends the whole file again.
            mode = "ab" if have and response.status == 206 else "wb"
            with partial.open(mode) as stream:
                while block := response.read(_CHUNK):
                    stream.write(block)
                    if not allowed():
                        return None
    digest = hashlib.md5(usedforsecurity=False)
    with partial.open("rb") as stream:
        while block := stream.read(_CHUNK):
            digest.update(block)
    if digest.hexdigest() != slide.md5:
        partial.unlink()
        raise DatasetError(f"{slide.fileName} failed its checksum and was removed; run again.")
    partial.replace(target)
    return target
