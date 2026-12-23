"""Patient- and site-level splitting for the artifact model.

Purpose:
    Partition slides into train, validation and test so that neither a patient
    nor -- for the external arm -- a laboratory can leak across the boundary.

    **Patient-level is necessary and not sufficient here.** A downstream pipeline's
    splitter already prevents patient leakage, and this module reuses that idea,
    but artifact prevalence in this cohort is not distributed like a disease. It
    is distributed like a laboratory protocol. Measured over 815 slides: teal
    marking dye covers more than 5% of tissue on 48% of TCGA-02 slides, 21% of
    TCGA-06, and 0% of TCGA-28, TCGA-32 and TCGA-76; red ink is 30% of TCGA-12
    and 27% of TCGA-16 and absent from TCGA-02 and TCGA-19. A model can score
    well on a random patient split by learning which laboratory a slide came
    from, and that number would mean nothing on the next cohort.

    So the split has two test arms and they answer different questions.

    *Internal* holds out patients from laboratories the model has also trained
    on. It measures performance in the deployment case this study actually
    faces: more slides from the same archive.

    *External* holds out whole tissue source sites. It measures whether anything
    was learned about artifacts as opposed to about laboratories. The gap between
    the two is the interesting number, and it should be reported as such rather
    than only the more flattering of the pair.

Responsibilities:
    Pure assignment and its invariants. No I/O and no slide access.

Dependencies:
    Standard library, and the artifactseg/core layers.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass

from frozenqc.core.exceptions import DataIntegrityError

SPLIT_TRAIN = "train"
SPLIT_VALIDATION = "validation"
SPLIT_TEST_INTERNAL = "testInternal"
SPLIT_TEST_EXTERNAL = "testExternal"

SPLIT_NAMES: tuple[str, ...] = (
    SPLIT_TRAIN,
    SPLIT_VALIDATION,
    SPLIT_TEST_INTERNAL,
    SPLIT_TEST_EXTERNAL,
)

# Splits whose contents must not be read until the final model is locked.
HELD_OUT_SPLITS: tuple[str, ...] = (SPLIT_TEST_INTERNAL, SPLIT_TEST_EXTERNAL)


def siteOf(patientId: str) -> str:
    """Return the tissue source site code of a TCGA patient barcode.

    Args:
        patientId: A barcode such as ``TCGA-02-0001``.

    Returns:
        The two-character site code, e.g. ``"02"``.

    Raises:
        DataIntegrityError: If the barcode has no site field. Raised rather than
            defaulted, because a patient silently assigned to a phantom site
            would break the very stratification this module exists for.
    """
    parts = patientId.split("-")
    if len(parts) < 2 or not parts[1]:
        raise DataIntegrityError(
            f"Cannot read a tissue source site from patient id {patientId!r}; "
            "expected a TCGA barcode of the form TCGA-XX-YYYY."
        )
    return parts[1]


@dataclass(frozen=True, slots=True)
class ArtifactSplit:
    """Patients assigned to each split, with the sites held out externally.

    Attributes:
        train: Patient ids used for fitting.
        validation: Patient ids used for model selection and thresholds.
        testInternal: Held-out patients from sites also seen in training.
        testExternal: Every patient from the wholly held-out sites.
        externalSites: The site codes reserved for the external arm.
        seed: Seed for the deterministic shuffle.
    """

    train: tuple[str, ...]
    validation: tuple[str, ...]
    testInternal: tuple[str, ...]
    testExternal: tuple[str, ...]
    externalSites: tuple[str, ...]
    seed: int

    def counts(self) -> dict[str, int]:
        """Return the number of patients per split."""
        return {
            SPLIT_TRAIN: len(self.train),
            SPLIT_VALIDATION: len(self.validation),
            SPLIT_TEST_INTERNAL: len(self.testInternal),
            SPLIT_TEST_EXTERNAL: len(self.testExternal),
        }

    def of(self, name: str) -> tuple[str, ...]:
        """Return the patient ids of one split by name.

        Raises:
            KeyError: If ``name`` is not a split.
        """
        mapping = {
            SPLIT_TRAIN: self.train,
            SPLIT_VALIDATION: self.validation,
            SPLIT_TEST_INTERNAL: self.testInternal,
            SPLIT_TEST_EXTERNAL: self.testExternal,
        }
        if name not in mapping:
            raise KeyError(f"Unknown split {name!r}; expected one of {', '.join(SPLIT_NAMES)}.")
        return mapping[name]

    def splitOfPatient(self, patientId: str) -> str | None:
        """Return which split a patient belongs to, or ``None`` if unassigned."""
        for name in SPLIT_NAMES:
            if patientId in self.of(name):
                return name
        return None

    def assertDisjoint(self) -> None:
        """Verify no patient appears in more than one split.

        Raises:
            DataIntegrityError: If any patient is shared. Checked rather than
                assumed: this is the invariant every downstream number depends
                on, and it costs microseconds to confirm.
        """
        seen: dict[str, str] = {}
        for name in SPLIT_NAMES:
            for patientId in self.of(name):
                previous = seen.get(patientId)
                if previous is not None:
                    raise DataIntegrityError(
                        f"Patient {patientId} appears in both {previous} and {name}; "
                        "the artifact split must be disjoint."
                    )
                seen[patientId] = name

    def assertSitesHeldOut(self) -> None:
        """Verify no externally held-out site leaks into train or validation.

        Raises:
            DataIntegrityError: If a reserved site appears in a fitted split.
        """
        reserved = set(self.externalSites)
        for name in (SPLIT_TRAIN, SPLIT_VALIDATION, SPLIT_TEST_INTERNAL):
            for patientId in self.of(name):
                site = siteOf(patientId)
                if site in reserved:
                    raise DataIntegrityError(
                        f"Patient {patientId} is from externally held-out site {site} "
                        f"but was assigned to {name}."
                    )

    def siteCounts(self) -> dict[str, dict[str, int]]:
        """Return the per-split patient count of every site, for the report."""
        counts: dict[str, dict[str, int]] = {}
        for name in SPLIT_NAMES:
            perSite: dict[str, int] = defaultdict(int)
            for patientId in self.of(name):
                perSite[siteOf(patientId)] += 1
            counts[name] = dict(sorted(perSite.items()))
        return counts


class ArtifactSplitter:
    """Builds a site-aware, patient-level split."""

    def __init__(
        self,
        seed: int,
        validationFraction: float,
        internalTestFraction: float,
        externalSites: tuple[str, ...],
    ) -> None:
        """Initialise the splitter.

        Args:
            seed: Seed for the deterministic shuffle.
            validationFraction: Share of the internal patients used for model
                selection.
            internalTestFraction: Share of the internal patients held out.
            externalSites: Site codes reserved wholly for the external test arm.
                Empty disables the external arm, which is permitted but must then
                be stated in the report -- an absent external number and a bad one
                are very different results.
        """
        self._seed = seed
        self._validationFraction = validationFraction
        self._internalTestFraction = internalTestFraction
        self._externalSites = tuple(sorted(set(externalSites)))

    def split(self, patientIds: tuple[str, ...]) -> ArtifactSplit:
        """Assign patients to splits.

        Stratifies by site within the internal pool, so a site with forty
        patients and a site with eight both appear in all three internal splits
        in proportion. Without this the smaller sites land wholly in one split by
        chance, and the internal test set silently becomes a partial external
        one.

        Args:
            patientIds: Every patient available for the artifact study.

        Returns:
            The assignment, verified disjoint and site-clean before it is
            returned.

        Raises:
            DataIntegrityError: If the fractions leave no training patients, or
                if the invariants fail.
        """
        if self._validationFraction + self._internalTestFraction >= 1.0:
            raise DataIntegrityError(
                f"validationFraction ({self._validationFraction}) + internalTestFraction "
                f"({self._internalTestFraction}) must leave patients for training."
            )
        reserved = set(self._externalSites)
        bySite: dict[str, list[str]] = defaultdict(list)
        external: list[str] = []
        for patientId in sorted(set(patientIds)):
            site = siteOf(patientId)
            if site in reserved:
                external.append(patientId)
            else:
                bySite[site].append(patientId)

        rng = random.Random(self._seed)
        train: list[str] = []
        validation: list[str] = []
        testInternal: list[str] = []
        for site in sorted(bySite):
            members = sorted(bySite[site])
            rng.shuffle(members)
            total = len(members)
            # Rounded rather than floored so a site of four does not contribute
            # zero validation patients and silently vanish from the metric.
            validationCount = int(round(total * self._validationFraction))
            testCount = int(round(total * self._internalTestFraction))
            if total >= 3:
                validationCount = max(1, validationCount)
                testCount = max(1, testCount)
            validationCount = min(validationCount, max(0, total - 1))
            testCount = min(testCount, max(0, total - validationCount - 1))
            validation.extend(members[:validationCount])
            testInternal.extend(members[validationCount : validationCount + testCount])
            train.extend(members[validationCount + testCount :])

        assignment = ArtifactSplit(
            train=tuple(sorted(train)),
            validation=tuple(sorted(validation)),
            testInternal=tuple(sorted(testInternal)),
            testExternal=tuple(sorted(external)),
            externalSites=self._externalSites,
            seed=self._seed,
        )
        if not assignment.train:
            raise DataIntegrityError(
                "The artifact split left no training patients; loosen the fractions "
                "or reserve fewer sites."
            )
        assignment.assertDisjoint()
        assignment.assertSitesHeldOut()
        return assignment
