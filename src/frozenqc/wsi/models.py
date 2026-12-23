"""WSI domain data contracts.

Purpose:
    Represent the metadata of a whole slide image as an immutable, explicit
    schema. Magnification and MPP must never be assumed; when a scanner does not
    report them they are recorded as ``None`` and callers decide how to proceed.

Responsibilities:
    Hold slide metadata and expose small, pure derived accessors. No slide I/O.

Dependencies:
    Standard library and the core layer.

Example:
    >>> metadata.width, metadata.height  # doctest: +SKIP
    (13982, 14261)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from frozenqc.core.exceptions import InvalidSlideError


@dataclass(frozen=True, slots=True)
class SlideMetadata:
    """Immutable description of a slide's pyramid and scanner metadata.

    Attributes:
        vendor: Scanner vendor string (e.g. ``"aperio"``) or ``None``.
        objectivePower: Objective power at level 0 (e.g. ``20.0``) or ``None``.
        mppX: Microns per pixel in X at level 0, or ``None`` if unknown.
        mppY: Microns per pixel in Y at level 0, or ``None`` if unknown.
        levelCount: Number of pyramid levels.
        levelDimensions: ``(width, height)`` per level, level 0 first.
        levelDownsamples: Native downsample factor per level.
    """

    vendor: str | None
    objectivePower: float | None
    mppX: float | None
    mppY: float | None
    levelCount: int
    levelDimensions: tuple[tuple[int, int], ...]
    levelDownsamples: tuple[float, ...]

    @property
    def width(self) -> int:
        """Return the level-0 width in pixels."""
        return self.levelDimensions[0][0]

    @property
    def height(self) -> int:
        """Return the level-0 height in pixels."""
        return self.levelDimensions[0][1]

    def objectivePowerOrRaise(self) -> float:
        """Return the objective power or raise if the scanner did not report it.

        Raises:
            InvalidSlideError: If ``objectivePower`` is ``None``.
        """
        if self.objectivePower is None:
            raise InvalidSlideError(
                "Slide does not report objective power; a target magnification "
                "cannot be resolved. Set it explicitly in configuration."
            )
        return self.objectivePower

    def toDict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dictionary of the metadata."""
        return {
            "vendor": self.vendor,
            "objectivePower": self.objectivePower,
            "mppX": self.mppX,
            "mppY": self.mppY,
            "levelCount": self.levelCount,
            "levelDimensions": [list(dimension) for dimension in self.levelDimensions],
            "levelDownsamples": list(self.levelDownsamples),
        }
