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
    ``unused``
        Examined before, but without a usable tile.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from frozenqc.core.constants import TEXT_ENCODING
from frozenqc.core.exceptions import DataIntegrityError

SPLIT_PATH = Path("configs/splits/cohort_v1.json")
LOCKED_ARM = "lockedTest"
ARMS = ("train", "validation", "testInternal", "testExternal", LOCKED_ARM, "unused")


@dataclass(frozen=True, slots=True)
class CohortSplit:
    """Patients by arm."""

    arms: dict[str, tuple[str, ...]]

    def __post_init__(self) -> None:
        if set(self.arms) != set(ARMS):
            raise DataIntegrityError(f"A cohort split needs exactly the arms {', '.join(ARMS)}.")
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
        text = json.dumps({arm: sorted(self.arms[arm]) for arm in ARMS}, sort_keys=True)
        return hashlib.sha256(text.encode(TEXT_ENCODING)).hexdigest()[:16]


def loadSplit(path: Path = SPLIT_PATH) -> CohortSplit:
    """Read the split and check it against its recorded fingerprint."""
    record = json.loads(path.read_text(encoding=TEXT_ENCODING))
    split = CohortSplit({arm: tuple(patients) for arm, patients in record["arms"].items()})
    if split.fingerprint != record["fingerprint"]:
        raise DataIntegrityError(f"{path} was edited: its fingerprint no longer matches.")
    return split


def writeSplit(split: CohortSplit, note: str, path: Path = SPLIT_PATH) -> None:
    """Write a new split; an existing file is never replaced."""
    if path.exists():
        raise DataIntegrityError(f"{path} exists. A split is versioned, not overwritten.")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "fingerprint": split.fingerprint,
        "note": note,
        "counts": {arm: len(split.arms[arm]) for arm in ARMS},
        "arms": {arm: sorted(split.arms[arm]) for arm in ARMS},
    }
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding=TEXT_ENCODING, newline="\n")
