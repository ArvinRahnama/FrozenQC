"""Per-slide segmentation cache.

Purpose:
    Keep the artifact class map itself, not just its projection onto one patch
    grid, so that re-tiling a cohort costs an array read instead of a fresh pass
    over every slide.

    The scoring stage has two halves with very different costs and very
    different dependencies. Reading the slide at 1.5 um/px and running the
    segmentation network over it takes minutes -- 1.5 um/px falls between
    pyramid levels, so level 0 must be decoded and downsampled -- and depends
    only on the slide and the detector. Projecting the resulting class map onto
    a patch grid takes milliseconds and depends on the patch size and stride.

    Only the projection was ever kept. The coverage cache stores one row per
    patch, so it answers exactly one geometry and nothing else: ask for 512 px
    tiles after caching 256 px ones and the whole slide is read and segmented
    again. At roughly six minutes a slide that is about eighty hours per patch
    size over this cohort, which is what made a spatial-scale comparison
    impossible to run rather than merely slow.

    Caching the class map moves the expensive half behind a key that no patch
    grid changes. The first pass over a cohort still pays for it; every geometry
    after that reprojects.

Responsibilities:
    Serialise and validate class maps. No segmentation, no projection and no
    thresholding.

Dependencies:
    Standard library, NumPy, and the core/artifact layers.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from frozenqc.artifact.constants import ARTIFACT_DIRNAME
from frozenqc.core.constants import TEXT_ENCODING
from frozenqc.utils.logging import getLogger

_logger = getLogger(__name__)

# Suffix distinguishing the class-map directory from the coverage directory of
# the same detector: cache/artifact/grandqc/ holds projections,
# cache/artifact/grandqc-segmentation/ holds the maps they are projected from.
SEGMENTATION_DIR_SUFFIX = "-segmentation"


class SegmentationCache:
    """Reads and writes validated per-slide class maps for one detector."""

    def __init__(self, cacheDir: Path, method: str) -> None:
        """Initialise the cache for a specific detector.

        Args:
            cacheDir: Root cache directory.
            method: Canonical detector name; its maps live in an isolated
                sub-directory so two detectors never collide.
        """
        self._dir = cacheDir / ARTIFACT_DIRNAME / f"{method}{SEGMENTATION_DIR_SUFFIX}"
        self._method = method

    @property
    def directory(self) -> Path:
        """Return the directory this cache reads and writes."""
        return self._dir

    def load(self, slideId: str, fingerprint: str) -> tuple[np.ndarray, float] | None:
        """Return a slide's cached class map and read scale, or ``None``.

        A miss is not an error: it means the slide has not been segmented under
        this detector yet, and the caller should segment it.

        Args:
            slideId: The slide to load.
            fingerprint: The detector fingerprint the entry must carry. An entry
                stamped with anything else was produced by a different detector
                or a different segmentation resolution and is not reusable.

        Returns:
            ``(classMap, scale)`` where ``scale`` is the level-0-pixels-per-
            class-map-pixel factor the map was read at, or ``None`` on a miss or
            an unusable entry.
        """
        metaPath = self._metaPath(slideId)
        arrayPath = self._arrayPath(slideId)
        if not metaPath.is_file() or not arrayPath.is_file():
            return None
        try:
            with metaPath.open("r", encoding=TEXT_ENCODING) as stream:
                metadata = json.load(stream)
            if metadata.get("fingerprint") != fingerprint:
                return None
            with np.load(arrayPath) as payload:
                classMap = np.asarray(payload["classMap"], dtype=np.uint8)
        except (json.JSONDecodeError, OSError, KeyError, ValueError) as error:
            _logger.warning("Ignoring unusable cached segmentation for %s (%s).", slideId, error)
            return None
        if _checksum(classMap) != metadata.get("checksum"):
            _logger.warning("Ignoring corrupt cached segmentation for %s.", slideId)
            return None
        return classMap, float(metadata["scale"])

    def write(self, slideId: str, classMap: np.ndarray, scale: float, fingerprint: str) -> Path:
        """Persist a slide's class map.

        Stored compressed: a class map is mostly large flat regions, so the
        entropy coder does the work that would otherwise be paid in disk.

        Args:
            slideId: The slide the map belongs to.
            classMap: ``(H, W)`` per-pixel class indices.
            scale: Level-0 pixels per class-map pixel.
            fingerprint: The detector fingerprint to stamp on the entry.

        Returns:
            The path the array was written to.
        """
        self._dir.mkdir(parents=True, exist_ok=True)
        labels = np.ascontiguousarray(classMap, dtype=np.uint8)
        arrayPath = self._arrayPath(slideId)
        np.savez_compressed(arrayPath, classMap=labels)
        metadata: dict[str, Any] = {
            "slideId": slideId,
            "method": self._method,
            "fingerprint": fingerprint,
            "scale": float(scale),
            "height": int(labels.shape[0]),
            "width": int(labels.shape[1]),
            "checksum": _checksum(labels),
            "createdAt": datetime.now(UTC).isoformat(),
        }
        with self._metaPath(slideId).open("w", encoding=TEXT_ENCODING) as stream:
            json.dump(metadata, stream, indent=2, ensure_ascii=False)
        return arrayPath

    def _arrayPath(self, slideId: str) -> Path:
        """Return the array path for a slide."""
        return self._dir / f"{slideId}.npz"

    def _metaPath(self, slideId: str) -> Path:
        """Return the metadata sidecar path for a slide."""
        return self._dir / f"{slideId}.json"


def _checksum(labels: np.ndarray) -> str:
    """Return the SHA-256 digest of a class map's bytes."""
    return hashlib.sha256(labels.tobytes()).hexdigest()
