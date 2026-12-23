"""Resolution normalisation and pyramid-level geometry.

Purpose:
    Map every slide onto one common physical resolution so that a patch means the
    same amount of tissue on every slide in the cohort, whatever the scanner did.
    Magnification is the wrong invariant for this: a 256 px patch covers 64 um at
    40x, 128 um at 20x and 512 um at 5x, so a fixed pixel size at native
    magnification feeds the encoder eight different physical scales. Microns per
    pixel is the right invariant, and resampling every slide to a target MPP is
    standard practice (STAMP, TRIDENT, Slideflow all do it).

    This cohort spans 0.25 um/px (40x, 134 slides), 0.50 um/px (20x, 536 slides)
    and 2.00 um/px (5x, 20 slides). Normalising to ``patching.targetMpp`` makes
    the first group a plain downsample, leaves the second untouched and applies a
    bounded digital zoom to the third. Without the zoom those 20 slides -- ten
    labelled patients with no other slide -- are dropped outright, which is what
    happened before this module allowed upsampling at all.

Responsibilities:
    Pure functions and one immutable geometry record. No slide access, no I/O.

Dependencies:
    Standard library and the core layer.

Example:
    >>> bestLevelForDownsample((1.0, 4.0), 2.0)
    0
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from frozenqc.core.exceptions import InvalidSlideError

if TYPE_CHECKING:
    from frozenqc.wsi.models import SlideMetadata

# The conventional correspondence used to report a resolution as a magnification
# and to infer a resolution from a scanner that reports only objective power.
REFERENCE_MAGNIFICATION = 20.0
REFERENCE_MPP = 0.5

_SCALE_TOLERANCE = 1e-6
# Scanners report MPP to four decimals, so a slide nominally at the target lands
# a hair off it (0.5001 against 0.5000, a scale of 0.9998). Treating that as a
# digital zoom would flag most of the cohort as interpolated. Real magnification
# steps are factors of two, so 1% is far below anything meaningful and far above
# tag rounding.
_NATIVE_TOLERANCE = 0.01

RESOLUTION_SOURCE_MPP = "mpp"
RESOLUTION_SOURCE_OBJECTIVE = "objectivePower"


@dataclass(frozen=True, slots=True)
class ResampleGeometry:
    """How one slide is resampled onto the cohort's common resolution.

    Attributes:
        nativeMpp: The slide's own level-0 microns per pixel.
        targetMpp: The common resolution every slide is resampled to.
        scaleFactor: Level-0 pixels per output pixel. Greater than 1 is a
            downsample, exactly 1 is native, less than 1 is a digital zoom.
        readLevel: The pyramid level a reader should read from.
        source: Whether ``nativeMpp`` came from the scanner's MPP tags
            (``"mpp"``) or was inferred from objective power
            (``"objectivePower"``).
    """

    nativeMpp: float
    targetMpp: float
    scaleFactor: float
    readLevel: int
    source: str

    @property
    def isUpsampled(self) -> bool:
        """Return whether reaching ``targetMpp`` required a real digital zoom.

        Scanner tag rounding (a slide at 0.5001 um/px against a 0.5 target) is
        not a zoom and must not be reported as one.
        """
        return isDigitalZoom(self.scaleFactor)

    @property
    def upsampleFactor(self) -> float:
        """Return the digital-zoom factor (``1.0`` when not upsampled)."""
        return 1.0 / self.scaleFactor if self.isUpsampled else 1.0

    @property
    def magnification(self) -> float:
        """Return ``targetMpp`` expressed as a conventional magnification."""
        return mppToMagnification(self.targetMpp)


def isDigitalZoom(scaleFactor: float) -> bool:
    """Return whether a scale factor represents a real digital zoom.

    The single definition of "was this patch interpolated up rather than read",
    shared by the geometry resolver and everything that reports on a slide, so
    the flag cannot drift between the two.

    Args:
        scaleFactor: Level-0 pixels per output pixel.

    Returns:
        True when the factor is meaningfully below 1, ignoring scanner tag
        rounding.
    """
    return scaleFactor < 1.0 - _NATIVE_TOLERANCE


def mppToMagnification(mpp: float) -> float:
    """Express a resolution as a conventional magnification.

    Args:
        mpp: Microns per pixel.

    Returns:
        The magnification under the ``20x == 0.5 um/px`` convention.

    Raises:
        InvalidSlideError: If ``mpp`` is not positive.
    """
    if mpp <= 0:
        raise InvalidSlideError(f"MPP must be positive, got {mpp}.")
    return REFERENCE_MAGNIFICATION * REFERENCE_MPP / mpp


def nativeMppOf(metadata: SlideMetadata) -> tuple[float, str] | None:
    """Return a slide's level-0 microns per pixel and where the value came from.

    Prefers the scanner's MPP tags, which every slide in this cohort reports and
    which are exact. Falls back to inferring a resolution from objective power
    under the conventional ``20x == 0.5 um/px`` correspondence, so a slide that
    reports only a magnification is still usable.

    Args:
        metadata: The slide metadata to read.

    Returns:
        A ``(mpp, source)`` pair, or ``None`` when the scanner reported neither
        MPP nor objective power.
    """
    values = [value for value in (metadata.mppX, metadata.mppY) if value and value > 0]
    if values:
        return sum(values) / len(values), RESOLUTION_SOURCE_MPP
    if metadata.objectivePower and metadata.objectivePower > 0:
        inferred = REFERENCE_MPP * REFERENCE_MAGNIFICATION / metadata.objectivePower
        return inferred, RESOLUTION_SOURCE_OBJECTIVE
    return None


def resolveResampling(
    metadata: SlideMetadata, targetMpp: float, maxUpsampleFactor: float
) -> ResampleGeometry:
    """Resolve how a slide is resampled onto the common target resolution.

    Args:
        metadata: The slide's pyramid and scanner metadata.
        targetMpp: The microns per pixel every patch is resampled to.
        maxUpsampleFactor: Largest digital zoom permitted for a slide coarser
            than ``targetMpp``. ``1.0`` forbids upsampling entirely.

    Returns:
        The resolved :class:`ResampleGeometry`.

    Raises:
        InvalidSlideError: If ``targetMpp`` is not positive, the scanner reported
            neither MPP nor objective power, or the slide is so much coarser than
            ``targetMpp`` that it would exceed ``maxUpsampleFactor``.
    """
    if targetMpp <= 0:
        raise InvalidSlideError(f"Target MPP must be positive, got {targetMpp}.")
    resolved = nativeMppOf(metadata)
    if resolved is None:
        raise InvalidSlideError(
            "Slide reports neither microns-per-pixel nor objective power, so it "
            "cannot be resampled onto the cohort's common resolution."
        )
    nativeMpp, source = resolved
    scaleFactor = targetMpp / nativeMpp
    if scaleFactor < 1.0 - _NATIVE_TOLERANCE:
        required = 1.0 / scaleFactor
        if required > maxUpsampleFactor + _SCALE_TOLERANCE:
            raise InvalidSlideError(
                f"Slide is {nativeMpp:.4f} um/px and reaching the target "
                f"{targetMpp:.4f} um/px needs a {required:.2f}x digital zoom, above the "
                f"permitted {maxUpsampleFactor:.2f}x "
                f"(patching.maxUpsampleFactor). Raise the limit to include this slide."
            )
    return ResampleGeometry(
        nativeMpp=nativeMpp,
        targetMpp=targetMpp,
        scaleFactor=scaleFactor,
        readLevel=bestLevelForDownsample(metadata.levelDownsamples, scaleFactor),
        source=source,
    )


def bestLevelForDownsample(levelDownsamples: Sequence[float], desiredDownsample: float) -> int:
    """Return the native level best suited to reach ``desiredDownsample``.

    Chooses the highest-index (coarsest) level whose native downsample does not
    exceed the desired value, so any remaining scaling is a downsample (never an
    upsample), preserving detail. When the desired downsample is below 1 -- a
    digital zoom -- no level qualifies and level 0 is returned, so the zoom is
    applied to the finest pixels the slide actually has.

    The comparison is relative, not exact, and that is not a nicety. A level's
    downsample is a ratio of stored dimensions, so a 20x slide's level 1 reports
    4.00018 rather than 4; asking for 3.9992 (2.0 um/px against a native 0.5001)
    with an exact comparison rejects that level and falls back to level 0. For
    QC reads that is the difference between decoding 115 megapixels and 1.8
    gigapixels -- measured at 12.6 seconds against 107 on one slide -- for the
    same picture.

    Args:
        levelDownsamples: Native downsample factor per pyramid level.
        desiredDownsample: The target downsample relative to level 0.

    Returns:
        The index of the chosen level.

    Raises:
        InvalidSlideError: If ``levelDownsamples`` is empty.
    """
    if not levelDownsamples:
        raise InvalidSlideError("Slide has no pyramid levels.")
    permitted = desiredDownsample * (1.0 + _NATIVE_TOLERANCE) + _SCALE_TOLERANCE
    best = 0
    for level, downsample in enumerate(levelDownsamples):
        if downsample <= permitted:
            best = level
    return best
