"""The cohort split, fixed in a committed file.

Purpose:
    Assign every patient to exactly one arm and keep the locked test arm out of
    reach. The arms are:

    ``train`` / ``validation``
        Fitting, and every choice made along the way.
    ``testInternal`` / ``testExternal``
        Development tests: held-out patients of known sites, and whole sites kept
        out of training.
    ``lockedTest``
        Patients no earlier experiment, rule or model has seen. Reading this arm
        needs an explicit unlock, once the protocol is frozen.
    ``testOrgans``
        Whole organs kept out of training, to see whether the model carries over to
        tissue it has never met. Present from version 2 on.
    ``unused``
        Examined before, but without a usable tile.

    Each version is a file of its own, and the newest one is used. A patient never
    changes arm between versions.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from frozenqc.core.constants import TEXT_ENCODING
from frozenqc.core.exceptions import DataIntegrityError

SPLIT_DIRECTORY = Path("configs/splits")
LOCKED_ARM = "lockedTest"
ORGAN_ARM = "testOrgans"
REQUIRED_ARMS = ("train", "validation", "testInternal", "testExternal", LOCKED_ARM, "unused")
ARMS = (*REQUIRED_ARMS, ORGAN_ARM)


@dataclass(frozen=True, slots=True)
class CohortSplit:
    """Patients by arm."""

    arms: dict[str, tuple[str, ...]]

    def __post_init__(self) -> None:
        if not set(REQUIRED_ARMS) <= set(self.arms) <= set(ARMS):
            raise DataIntegrityError(f"A cohort split needs the arms {', '.join(REQUIRED_ARMS)}.")
        seen: dict[str, str] = {}
        for arm, patients in self.arms.items():
            for patient in patients:
                if patient in seen:
                    raise DataIntegrityError(
                        f"Patient {patient} is in both {seen[patient]} and {arm}."
                    )
                seen[patient] = arm

    def patients(self, arm: str, unlock: bool = False) -> frozenset[str]:
        """Return the patients of one arm.

        Raises:
            DataIntegrityError: If the locked arm is asked for without ``unlock``.
        """
        if arm not in self.arms:
            raise DataIntegrityError(f"Unknown split arm {arm!r}.")
        if arm == LOCKED_ARM and not unlock:
            raise DataIntegrityError(
                "The locked test arm was requested. It is read once, after the model, "
                "thresholds and protocol are frozen."
            )
        return frozenset(self.arms[arm])

    @property
    def fingerprint(self) -> str:
        """Return a digest that changes whenever any assignment does."""
        text = json.dumps({arm: sorted(self.arms[arm]) for arm in ARMS if arm in self.arms}, sort_keys=True)
        return hashlib.sha256(text.encode(TEXT_ENCODING)).hexdigest()[:16]


def newestSplit(directory: Path = SPLIT_DIRECTORY) -> tuple[int, Path]:
    """Return the highest version number and its file.

    Raises:
        DataIntegrityError: If there is no split.
    """
    versions = [
        (int(match.group(1)), path)
        for path in directory.glob("cohort_v*.json")
        if (match := re.fullmatch(r"cohort_v(\d+)\.json", path.name))
    ]
    if not versions:
        raise DataIntegrityError(f"No cohort split in {directory}.")
    return max(versions)


def loadSplit(path: Path | None = None) -> CohortSplit:
    """Read a split, the newest by default, and check its recorded fingerprint."""
    path = path or newestSplit()[1]
    record = json.loads(path.read_text(encoding=TEXT_ENCODING))
    split = CohortSplit({arm: tuple(patients) for arm, patients in record["arms"].items()})
    if split.fingerprint != record["fingerprint"]:
        raise DataIntegrityError(f"{path} was edited: its fingerprint no longer matches.")
    return split


def extendSplit(
    split: CohortSplit,
    newcomers: Iterable[tuple[str, str]],
    heldOut: Iterable[str],
    validationShare: float = 0.25,
    seed: int = 42,
) -> CohortSplit:
    """Assign patients who are in no arm yet, leaving everyone else where they are.

    Args:
        split: The current split.
        newcomers: ``(patientId, project)`` pairs; those already placed are skipped.
        heldOut: Projects that go to ``testOrgans`` as a whole.
        validationShare: Share of the other projects' patients used for validation.
        seed: Seed of the assignment.

    Raises:
        DataIntegrityError: If a project to hold out already has patients elsewhere.
    """
    placed = {patient for patients in split.arms.values() for patient in patients}
    heldOut = set(heldOut)
    byProject: dict[str, list[str]] = {}
    for patient, project in sorted(set(newcomers)):
        if patient not in placed:
            byProject.setdefault(project, []).append(patient)
        elif project in heldOut and patient not in split.arms.get(ORGAN_ARM, ()):
            raise DataIntegrityError(f"{project} cannot be held out: {patient} was already used.")
    arms = {arm: list(split.arms.get(arm, ())) for arm in ARMS}
    generator = random.Random(seed)
    for project, patients in sorted(byProject.items()):
        if project in heldOut:
            arms[ORGAN_ARM] += patients
            continue
        generator.shuffle(patients)
        count = max(1, round(len(patients) * validationShare)) if len(patients) > 1 else 0
        arms["validation"] += patients[:count]
        arms["train"] += patients[count:]
    return CohortSplit({arm: tuple(sorted(patients)) for arm, patients in arms.items()})


def writeSplit(split: CohortSplit, note: str, path: Path) -> None:
    """Write a new split; an existing file is never replaced."""
    if path.exists():
        raise DataIntegrityError(f"{path} exists. A split is versioned, not overwritten.")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "fingerprint": split.fingerprint,
        "note": note,
        "counts": {arm: len(split.arms[arm]) for arm in ARMS if arm in split.arms},
        "arms": {arm: sorted(split.arms[arm]) for arm in ARMS if arm in split.arms},
    }
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding=TEXT_ENCODING, newline="\n")
