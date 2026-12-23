"""Artifact-rejection domain data contracts.

Purpose:
    Represent, per patch, how much of it each artifact class covers, plus the
    per-slide and aggregate results of a scoring run. Fractions rather than a
    single verdict are stored so thresholds can be swept later without
    re-segmenting a single slide -- the same reasoning that keeps ``roi.*`` out
    of the embedding-cache key.

Responsibilities:
    Hold data and expose small, pure derived accessors. No detection maths, no
    slide access and no serialisation.

Dependencies:
    Standard library, NumPy, and the artifact constants.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from frozenqc.artifact.constants import CLASS_NAMES, CLASS_TISSUE


class ArtifactScoringStatus(Enum):
    """Outcome of scoring a single slide's patches."""

    OK = "ok"
    SKIPPED = "skipped"
    FAILED = "failed"


@dataclass(frozen=True, slots=True, eq=False)
class SlidePatchArtifacts:
    """Per-patch artifact-class coverage for one slide.

    Equality is disabled because the payload holds NumPy arrays; instances are
    compared by identity, never by value.

    Attributes:
        slideId: Owning slide identifier.
        patientId: Owning patient identifier.
        method: Canonical name of the detector that produced the fractions.
        coords: ``(N, 2)`` ``int32`` array of level-0 ``(x, y)`` patch origins.
        fractions: ``(N, C)`` ``float32`` array, row-aligned with ``coords``,
            giving the fraction of each patch covered by each class. Rows sum to
            one.
        fingerprint: Configuration fingerprint identifying this scoring run.
        nativeMpp: The slide's own resolution in microns per pixel. Recorded
            because coverage is only interpretable alongside the scale it was
            measured at, and this cohort is scanned at three different ones.
        detectorMpp: Resolution the detector segmented at.
        scale: Level-0 pixels per detector pixel actually achieved, which is
            ``detectorMpp / nativeMpp`` up to the slide's pyramid geometry.
    """

    slideId: str
    patientId: str
    method: str
    coords: np.ndarray
    fractions: np.ndarray
    fingerprint: str
    nativeMpp: float
    detectorMpp: float
    scale: float

    @property
    def patchCount(self) -> int:
        """Return the number of scored patches (``N``)."""
        return int(self.fractions.shape[0])

    @property
    def tissueFractions(self) -> np.ndarray:
        """Return the ``(N,)`` clean-tissue fraction of each patch."""
        return self.fractions[:, CLASS_TISSUE]

    def meanCoverage(self) -> dict[str, float]:
        """Return the mean coverage of each class across this slide's patches."""
        if self.patchCount == 0:
            return dict.fromkeys(CLASS_NAMES, 0.0)
        means = self.fractions.mean(axis=0)
        return {name: float(means[index]) for index, name in enumerate(CLASS_NAMES)}


@dataclass(frozen=True, slots=True)
class ArtifactScoredSlide:
    """The result of scoring one slide's patches.

    Attributes:
        slideId: Slide identifier.
        patientId: Owning patient identifier.
        status: Whether the slide was scored, skipped (cached) or failed.
        patchCount: Number of patches scored (0 for failed slides).
        keptCount: Number of patches the current thresholds would retain.
        rejectionReasons: Count of rejected patches per reason, so a run can
            report *why* tiles were dropped and not merely how many.
        message: Human-readable detail (e.g. an error message).
        nativeMpp: The slide's own resolution, or 0.0 when it could not be read.
        detectorMpp: Resolution the detector segmented at, or 0.0 when the slide
            was never reached.
    """

    slideId: str
    patientId: str
    status: ArtifactScoringStatus
    patchCount: int
    keptCount: int
    rejectionReasons: dict[str, int]
    message: str
    nativeMpp: float = 0.0
    detectorMpp: float = 0.0

    @property
    def rejectedCount(self) -> int:
        """Return the number of patches the current thresholds would drop."""
        return self.patchCount - self.keptCount


@dataclass(frozen=True, slots=True)
class ArtifactRejectionPolicy:
    """The rule a scoring run judged tiles against.

    Recorded alongside the run because a per-tile rejection record is only
    interpretable next to the thresholds that produced it. Coverage is cached,
    verdicts are not, so the same slides re-read under different ceilings give
    different verdicts and the record has to say which ceilings were in force.

    Attributes:
        classCeilings: Maximum tolerated coverage per *watched* artifact class,
            keyed by class name rather than index so the record survives any
            future renumbering of the vocabulary. A class switched off is absent
            here and named in ``ignoredClasses`` instead.
        ignoredClasses: Artifact classes the run was not looking for. Recorded
            explicitly because "absent from the ceilings" and "we chose not to
            look" are the same thing in the data and very different things to a
            reader: coverage for these classes is still measured and still in
            the per-tile record, it simply could not condemn a tile.
        minTissueFraction: Usable-tissue coverage a tile had to retain, counting
            the ignored classes as tissue.
        minPatches: Floor below which a slide's tile count was never reduced.
        tissueLikeClasses: Watched classes whose coverage counted as usable
            tissue for the floor, so they could reject a tile only through
            their own ceiling.
    """

    classCeilings: dict[str, float]
    ignoredClasses: tuple[str, ...]
    minTissueFraction: float
    minPatches: int
    tissueLikeClasses: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ArtifactScoringSummary:
    """Aggregate result of an artifact scoring run over many slides.

    Attributes:
        method: Canonical name of the detector used for the run.
        detectorMpp: Resolution the detector segmented every slide at.
        policy: The thresholds the run judged tiles against.
        slides: Per-slide results in processing order.
    """

    method: str
    detectorMpp: float
    policy: ArtifactRejectionPolicy
    slides: tuple[ArtifactScoredSlide, ...]

    def _countStatus(self, status: ArtifactScoringStatus) -> int:
        """Return the number of slides with the given status."""
        return sum(1 for slide in self.slides if slide.status is status)

    @property
    def processed(self) -> int:
        """Return the number of successfully scored slides."""
        return self._countStatus(ArtifactScoringStatus.OK)

    @property
    def skipped(self) -> int:
        """Return the number of skipped (already-cached) slides."""
        return self._countStatus(ArtifactScoringStatus.SKIPPED)

    @property
    def failed(self) -> int:
        """Return the number of failed slides."""
        return self._countStatus(ArtifactScoringStatus.FAILED)

    @property
    def totalPatches(self) -> int:
        """Return the total number of patches scored across all slides."""
        return sum(slide.patchCount for slide in self.slides)

    @property
    def totalKept(self) -> int:
        """Return the total number of patches retained across all slides."""
        return sum(slide.keptCount for slide in self.slides)

    @property
    def totalRejected(self) -> int:
        """Return the total number of patches dropped across all slides."""
        return self.totalPatches - self.totalKept

    def reasonTotals(self) -> dict[str, int]:
        """Return how many patches each rejection reason accounted for."""
        totals: dict[str, int] = {}
        for slide in self.slides:
            for reason, count in slide.rejectionReasons.items():
                totals[reason] = totals.get(reason, 0) + count
        return dict(sorted(totals.items(), key=lambda item: -item[1]))
