"""Slide index over one or more dataset roots.

Purpose:
    Slides are referenced by address. A root is a directory searched to any depth, so
    a cohort can span several drives. The project of a slide follows from its name.

Responsibilities:
    Finding slides and parsing TCGA barcodes. Opens no slide.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from frozenqc.core.constants import TEXT_ENCODING
from frozenqc.core.exceptions import DataIntegrityError
from frozenqc.utils.logging import getLogger

_logger = getLogger(__name__)

# Barcode section codes of frozen tissue: top, bottom and middle section. The
# FFPE diagnostic slides are "DX" and are outside the scope of this project.
FROZEN_SECTION_CODES: frozenset[str] = frozenset({"TS", "BS", "MS"})

SITE_PROJECTS = Path("configs/site_projects.json")


@dataclass(frozen=True, slots=True)
class SlideRoot:
    """A directory of slides and the project they belong to.

    Attributes:
        path: Directory searched recursively.
        project: Project identifier, e.g. ``TCGA-GBM``. When empty, the site code
            in each slide's name tells the project, see :func:`projectOf`.
    """

    path: Path
    project: str = ""


@dataclass(frozen=True, slots=True)
class SlideRecord:
    """One frozen-section slide.

    Attributes:
        slideId: Barcode up to the first dot of the file name.
        patientId: First three barcode fields. The unit every split is made on.
        siteCode: Tissue source site. A proxy for the contributing institution,
            not a verified scanner or preparation laboratory.
        sectionCode: ``TS``, ``BS`` or ``MS``.
        project: TCGA project, the available proxy for organ.
        slidePath: Where the slide is.
    """

    slideId: str
    patientId: str
    siteCode: str
    sectionCode: str
    project: str
    slidePath: Path


@dataclass(frozen=True, slots=True)
class PatientRecord:
    """A patient and every indexed slide of theirs."""

    patientId: str
    slides: tuple[SlideRecord, ...]


@dataclass(frozen=True, slots=True)
class DatasetManifest:
    """The indexed cohort, ordered by patient and slide identifier."""

    patients: tuple[PatientRecord, ...]

    @property
    def slides(self) -> tuple[SlideRecord, ...]:
        """Return every slide in a deterministic order."""
        return tuple(slide for patient in self.patients for slide in patient.slides)

    def bySlideId(self) -> dict[str, SlideRecord]:
        """Return the slides keyed by identifier."""
        return {slide.slideId: slide for slide in self.slides}


def parseSlideName(name: str) -> tuple[str, str, str, str] | None:
    """Return ``(slideId, patientId, siteCode, sectionCode)`` from a file name.

    TCGA writes the kind of section into the name. The slides of the Human Cancer Models
    Initiative do not say; ``gdc-select`` lists only those the portal calls frozen.

    Returns:
        ``None`` when the name is neither kind of barcode.
    """
    slideId = name.split(".", 1)[0]
    fields = slideId.split("-")
    if fields[0] == "HCM" and len(fields) >= 6:
        return slideId, "-".join(fields[:4]), fields[1], "TS"
    if len(fields) != 6 or fields[0] != "TCGA":
        return None
    return slideId, "-".join(fields[:3]), fields[1], fields[5][:2].upper()


@lru_cache(maxsize=1)
def _siteProjects() -> dict[str, str]:
    """Return the TCGA project of every source site code."""
    table = json.loads(SITE_PROJECTS.read_text(encoding=TEXT_ENCODING))
    return {code: project for project, codes in table.items() for code in codes.split()}


def projectOf(slideId: str) -> str:
    """Return the project a slide belongs to, read from its name.

    TCGA gave every source site a code for each study, so the code tells the study. The
    table lists the codes of all frozen slides on the GDC portal.
    """
    fields = slideId.split("-")
    if fields[0] == "HCM":
        return "HCMI-CMDC"
    return _siteProjects().get(fields[1], "unknown")


def indexSlides(roots: Iterable[SlideRoot], extension: str = ".svs") -> DatasetManifest:
    """Index every frozen slide under the given roots.

    Args:
        roots: Dataset roots. A missing root is an error, because a cohort that
            silently lost a drive is a different cohort.
        extension: Slide file extension.

    Raises:
        DataIntegrityError: If a root is missing or one identifier has two files.
    """
    found: dict[str, SlideRecord] = {}
    skipped = 0
    for root in roots:
        if not root.path.is_dir():
            raise DataIntegrityError(f"Slide root does not exist: {root.path}")
        for path in _walk(root.path, extension.lower()):
            parsed = parseSlideName(path.name)
            if parsed is None or parsed[3] not in FROZEN_SECTION_CODES:
                skipped += 1
                continue
            slideId, patientId, siteCode, sectionCode = parsed
            if slideId in found:
                raise DataIntegrityError(
                    f"Slide {slideId} exists twice: {found[slideId].slidePath} and {path}."
                )
            project = root.project or projectOf(slideId)
            found[slideId] = SlideRecord(
                slideId, patientId, siteCode, sectionCode, project, path
            )
    if skipped:
        _logger.warning("Ignored %d file(s) that are not frozen TCGA slides.", skipped)
    grouped: dict[str, list[SlideRecord]] = {}
    for slideId in sorted(found):
        grouped.setdefault(found[slideId].patientId, []).append(found[slideId])
    return DatasetManifest(
        tuple(PatientRecord(patient, tuple(grouped[patient])) for patient in sorted(grouped))
    )


def _walk(directory: Path, extension: str) -> Iterator[Path]:
    """Yield slide files below a directory, following the GDC folder layout."""
    for parent, _, names in os.walk(directory):
        for name in names:
            if name.lower().endswith(extension):
                yield Path(parent) / name
