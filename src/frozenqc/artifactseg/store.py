"""Persistence for the artifact model's clean pool, annotations and splits.

Purpose:
    Read and write the three things this module accumulates, each validated on
    load rather than trusted.

    All three are small JSON, deliberately. The clean pool is coordinates, not
    pixels: a mined tile is 786 kB as an array and 120 bytes as four integers and
    six measurements, and the pixels can always be re-read from the slide. Storing
    them would have cost tens of gigabytes on a disk with 131 GB free, and would
    have frozen the working resolution into the pool -- so the same pool could not
    then serve the 1.0 and 2.0 um/px ladder levels.

    Annotations are JSON for a different reason: they are the only irreplaceable
    thing here. A clean pool can be re-mined and a split re-drawn from a seed, but
    a region someone drew cannot be recovered if the format rots. So the schema is
    explicit, versioned, human-readable, and every record carries its provenance
    and its author.

Responsibilities:
    Serialisation, validation and layout. No mining, no compositing, no
    splitting logic.

Dependencies:
    Standard library, NumPy, and the artifactseg/core layers.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from frozenqc.artifactseg.constants import (
    ANNOTATION_DIRNAME,
    ARTIFACTSEG_DIRNAME,
    CLASS_NAMES,
    CLEAN_POOL_DIRNAME,
    PROVENANCE_ORDER,
    classIndex,
)
from frozenqc.artifactseg.models import AnnotationRegion, AnnotationShape, SlideAnnotations
from frozenqc.artifactseg.split import ArtifactSplit
from frozenqc.core.constants import TEXT_ENCODING
from frozenqc.core.exceptions import ResearchPlatformError
from frozenqc.utils.logging import getLogger

_logger = getLogger(__name__)

# Bumped whenever the on-disk shape changes incompatibly. An entry written under
# a different version is refused rather than guessed at.
SCHEMA_VERSION = 1


class ArtifactSegStoreError(ResearchPlatformError):
    """Raised when a stored record cannot be read or is not valid."""


class CleanPoolStore:
    """Reads and writes the mined clean-tile coordinates for each slide."""

    def __init__(self, cacheDir: Path, fingerprint: str) -> None:
        """Initialise the store.

        Args:
            cacheDir: Root cache directory.
            fingerprint: Fingerprint of the mining configuration. Entries written
                under a different one are ignored, so tightening the screen
                cannot silently mix two pools in one training set.
        """
        self._dir = cacheDir / ARTIFACTSEG_DIRNAME / CLEAN_POOL_DIRNAME
        self._fingerprint = fingerprint

    @property
    def directory(self) -> Path:
        """Return the directory this store reads and writes."""
        return self._dir

    def write(
        self,
        slideId: str,
        patientId: str,
        mpp: float,
        nativeMpp: float,
        tiles: tuple[dict[str, float], ...],
        rejections: dict[str, int],
        examined: int,
    ) -> Path:
        """Persist one slide's clean tiles.

        Args:
            slideId: The slide.
            patientId: Owning patient.
            mpp: Resolution the tiles were confirmed at.
            nativeMpp: The slide's own resolution.
            tiles: One record per accepted tile: level-0 ``x`` and ``y`` plus the
                measurements that accepted it.
            rejections: Count per screen that rejected first.
            examined: Positions tested.

        Returns:
            The path written.
        """
        self._dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "schemaVersion": SCHEMA_VERSION,
            "slideId": slideId,
            "patientId": patientId,
            "fingerprint": self._fingerprint,
            "mpp": float(mpp),
            "nativeMpp": float(nativeMpp),
            "examined": int(examined),
            "accepted": len(tiles),
            "rejections": {str(key): int(value) for key, value in rejections.items()},
            "tiles": [
                {
                    key: (int(value) if key in ("x", "y") else float(value))
                    for key, value in tile.items()
                }
                for tile in tiles
            ],
            "createdAt": datetime.now(UTC).isoformat(),
        }
        path = self._path(slideId)
        with path.open("w", encoding=TEXT_ENCODING) as stream:
            json.dump(payload, stream, indent=1, ensure_ascii=False)
        return path

    def load(self, slideId: str) -> dict[str, Any] | None:
        """Return one slide's clean-tile record, or ``None`` on a miss.

        A miss is not an error: it means the slide has not been mined under this
        configuration. An entry that exists but carries a different fingerprint
        or schema is also a miss, deliberately -- reusing it would blend two
        definitions of "clean" in one pool.
        """
        path = self._path(slideId)
        if not path.is_file():
            return None
        try:
            with path.open("r", encoding=TEXT_ENCODING) as stream:
                payload: dict[str, Any] = json.load(stream)
        except (json.JSONDecodeError, OSError) as error:
            _logger.warning("Ignoring unreadable clean-pool entry for %s (%s).", slideId, error)
            return None
        if payload.get("schemaVersion") != SCHEMA_VERSION:
            return None
        if payload.get("fingerprint") != self._fingerprint:
            return None
        return payload

    def slideIds(self) -> tuple[str, ...]:
        """Return every slide with a usable entry, in sorted order.

        Includes slides whose entry accepted nothing. A record with zero tiles is
        a genuine result -- that slide was examined and had no clean tissue to
        offer -- so it is not a miss; but it is also not a contribution, which is
        why :meth:`slideIdsWithTiles` exists and is what a split should use.
        """
        if not self._dir.is_dir():
            return ()
        found = []
        for path in sorted(self._dir.glob("*.json")):
            if self.load(path.stem) is not None:
                found.append(path.stem)
        return tuple(found)

    def slideIdsWithTiles(self) -> tuple[str, ...]:
        """Return only the slides that actually yielded at least one clean tile.

        The distinction is not pedantic. Measured on this cohort, 815 slides have
        a record and 369 have a tile: mining examines every slide, and most are
        too vacuolated to give anything back. A split built over the slides with
        *records* therefore counts 415 patients where only 338 can contribute a
        single training tile, and every number in the report overstates the
        cohort by a fifth.
        """
        if not self._dir.is_dir():
            return ()
        found = []
        for path in sorted(self._dir.glob("*.json")):
            payload = self.load(path.stem)
            if payload is not None and int(payload.get("accepted", 0)) > 0:
                found.append(path.stem)
        return tuple(found)

    def _path(self, slideId: str) -> Path:
        """Return the record path for a slide."""
        return self._dir / f"{slideId}.json"


class AnnotationStore:
    """Reads and writes human and machine-proposed artifact annotations."""

    def __init__(self, cacheDir: Path) -> None:
        """Initialise the store.

        Args:
            cacheDir: Root cache directory. Annotations are *not* fingerprinted:
                they are observations, not derived values, and remain valid
                however the rest of the configuration changes.
        """
        self._dir = cacheDir / ARTIFACTSEG_DIRNAME / ANNOTATION_DIRNAME

    @property
    def directory(self) -> Path:
        """Return the directory this store reads and writes."""
        return self._dir

    def write(self, annotations: SlideAnnotations) -> Path:
        """Persist one slide's annotations, replacing any previous file."""
        self._dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "schemaVersion": SCHEMA_VERSION,
            "slideId": annotations.slideId,
            "patientId": annotations.patientId,
            "nativeMpp": float(annotations.nativeMpp),
            "regions": [self._encodeRegion(region) for region in annotations.regions],
            "updatedAt": datetime.now(UTC).isoformat(),
        }
        path = self._path(annotations.slideId)
        with path.open("w", encoding=TEXT_ENCODING) as stream:
            json.dump(payload, stream, indent=1, ensure_ascii=False)
        _logger.info(
            "Wrote %d annotated region(s) for %s.", annotations.regionCount, annotations.slideId
        )
        return path

    def load(self, slideId: str) -> SlideAnnotations | None:
        """Return one slide's annotations, or ``None`` if none exist.

        Raises:
            ArtifactSegStoreError: If the file exists but cannot be parsed. An
                unreadable annotation file is an error, not a miss: these are the
                only records here that cannot be regenerated, so failing loudly
                is the only way the loss is noticed.
        """
        path = self._path(slideId)
        if not path.is_file():
            return None
        try:
            with path.open("r", encoding=TEXT_ENCODING) as stream:
                payload = json.load(stream)
        except (json.JSONDecodeError, OSError) as error:
            raise ArtifactSegStoreError(
                f"Cannot read annotations for {slideId} at {path}: {error}."
            ) from error
        if payload.get("schemaVersion") != SCHEMA_VERSION:
            raise ArtifactSegStoreError(
                f"Annotations for {slideId} were written under schema version "
                f"{payload.get('schemaVersion')}, this build reads {SCHEMA_VERSION}."
            )
        regions = tuple(
            self._decodeRegion(payload["slideId"], record) for record in payload.get("regions", [])
        )
        return SlideAnnotations(
            slideId=str(payload["slideId"]),
            patientId=str(payload["patientId"]),
            regions=regions,
            nativeMpp=float(payload.get("nativeMpp", 0.0)),
        )

    def slideIds(self) -> tuple[str, ...]:
        """Return every slide carrying annotations, in sorted order."""
        if not self._dir.is_dir():
            return ()
        return tuple(sorted(path.stem for path in self._dir.glob("*.json")))

    def append(self, annotations: SlideAnnotations) -> Path:
        """Add regions to a slide, keeping anything already recorded.

        Regions accumulate rather than replace, matching how the manual
        tumour-region directory already behaves in this project, so a second
        annotation session cannot silently discard the first.
        """
        existing = self.load(annotations.slideId)
        if existing is None:
            return self.write(annotations)
        merged = SlideAnnotations(
            slideId=annotations.slideId,
            patientId=annotations.patientId or existing.patientId,
            regions=existing.regions + annotations.regions,
            nativeMpp=annotations.nativeMpp or existing.nativeMpp,
        )
        return self.write(merged)

    @staticmethod
    def _encodeRegion(region: AnnotationRegion) -> dict[str, Any]:
        """Return one region as a JSON-safe record."""
        return {
            "class": region.className,
            "provenance": region.provenance,
            "shape": region.shape.value,
            "geometry": np.asarray(region.geometry, dtype=np.int64).reshape(-1, 2).tolist(),
            "drawnAtMpp": float(region.drawnAtMpp),
            "annotator": region.annotator,
            "note": region.note,
        }

    @staticmethod
    def _decodeRegion(slideId: str, record: dict[str, Any]) -> AnnotationRegion:
        """Return one region from a JSON record, validating it.

        Raises:
            ArtifactSegStoreError: On an unknown class, an unknown provenance or
                a degenerate geometry. All three are refused rather than
                defaulted: a region silently reassigned to class zero would
                relabel an artifact as bare glass, and a region with an unknown
                provenance could end up in a test set it has no right to be in.
        """
        try:
            index = classIndex(str(record["class"]))
        except KeyError as error:
            raise ArtifactSegStoreError(f"{slideId}: {error}") from error
        provenance = str(record.get("provenance", ""))
        if provenance not in PROVENANCE_ORDER:
            raise ArtifactSegStoreError(
                f"{slideId}: region of class {record['class']} carries provenance "
                f"{provenance!r}, which is not one of {', '.join(PROVENANCE_ORDER)}."
            )
        geometry = np.asarray(record.get("geometry", []), dtype=np.int32).reshape(-1, 2)
        if geometry.shape[0] < 2:
            raise ArtifactSegStoreError(
                f"{slideId}: region of class {record['class']} has {geometry.shape[0]} "
                "vertices; at least two are needed to bound an area."
            )
        return AnnotationRegion(
            slideId=slideId,
            classIndex=index,
            provenance=provenance,
            shape=AnnotationShape(str(record.get("shape", "polygon"))),
            geometry=geometry,
            drawnAtMpp=float(record.get("drawnAtMpp", 0.0)),
            annotator=str(record.get("annotator", "unknown")),
            note=str(record.get("note", "")),
        )

    def _path(self, slideId: str) -> Path:
        """Return the annotation path for a slide."""
        return self._dir / f"{slideId}.json"


class SplitStore:
    """Reads and writes the artifact study's patient split."""

    def __init__(self, outputsDir: Path) -> None:
        """Initialise the store.

        Args:
            outputsDir: Root outputs directory. The split lives under outputs
                rather than cache because it is a *commitment*, not a derived
                value: it is meant to be committed to version control before the
                test is opened.
        """
        self._dir = outputsDir / ARTIFACTSEG_DIRNAME
        self._path = self._dir / "split.json"

    @property
    def path(self) -> Path:
        """Return the path the split is written to."""
        return self._path

    def write(self, split: ArtifactSplit) -> Path:
        """Persist the split, including its per-site composition."""
        self._dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "schemaVersion": SCHEMA_VERSION,
            "seed": split.seed,
            "externalSites": list(split.externalSites),
            "counts": split.counts(),
            "siteCounts": split.siteCounts(),
            "train": list(split.train),
            "validation": list(split.validation),
            "testInternal": list(split.testInternal),
            "testExternal": list(split.testExternal),
            "createdAt": datetime.now(UTC).isoformat(),
        }
        with self._path.open("w", encoding=TEXT_ENCODING) as stream:
            json.dump(payload, stream, indent=1, ensure_ascii=False)
        return self._path

    def load(self) -> ArtifactSplit | None:
        """Return the recorded split, or ``None`` if none has been written."""
        if not self._path.is_file():
            return None
        with self._path.open("r", encoding=TEXT_ENCODING) as stream:
            payload = json.load(stream)
        split = ArtifactSplit(
            train=tuple(payload["train"]),
            validation=tuple(payload["validation"]),
            testInternal=tuple(payload["testInternal"]),
            testExternal=tuple(payload["testExternal"]),
            externalSites=tuple(payload.get("externalSites", ())),
            seed=int(payload.get("seed", 0)),
        )
        split.assertDisjoint()
        return split


def classNameOf(index: int) -> str:
    """Return the class name for an index, for callers writing reports."""
    return CLASS_NAMES[index]
