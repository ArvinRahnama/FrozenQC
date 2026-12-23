"""Disk cache for the per-tile vacuolation masks.

Purpose:
    Compute each canvas's freezing-damage masks once instead of once per epoch.

    The masks are a pure function of the tile's pixels and the screen's
    thresholds, and a training tile is read from a fixed pool position, so the
    same two masks were being recomputed forty times over a run. Measured by
    sampling the dataloader workers' stacks, ``sectionFootprint`` and
    ``measureVacuolation`` together accounted for **30% of all worker time** --
    the largest single item after the synthetic generators themselves, and the
    difference between 41 and 29 minutes an epoch on this machine.

    **The cache is exact, not an approximation.** It stores the masks the
    measurement produced, so a cached epoch and an uncached one train on
    identical labels. That is the whole reason to cache rather than to make the
    morphology cheaper: a faster approximation of the section footprint would
    move the labels, and the thresholds those labels rest on were fitted against
    360 blind gradings that assume this measurement.

Responsibilities:
    Keying, reading, and atomically writing packed mask pairs. No measurement of
    its own -- it takes a callable and memoises it -- and no policy about when
    caching is worthwhile.

Dependencies:
    NumPy only.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from frozenqc.utils.logging import getLogger

_logger = getLogger(__name__)

# Bumped when the on-disk layout changes, so a stale cache is ignored rather
# than misread. The screen's thresholds are in the key, not here: changing one
# produces different masks and must miss, not invalidate everything.
_LAYOUT = 1


@dataclass(frozen=True, slots=True)
class MaskPair:
    """The two masks a canvas needs, as boolean arrays.

    Attributes:
        damaged: Footprint pixels the rule calls ice-crystal damage.
        uncertain: Footprint pixels it cannot decide, which become ignore.
    """

    damaged: np.ndarray
    uncertain: np.ndarray


class VacuolationMaskCache:
    """Memoises vacuolation masks for fixed tile positions, on disk.

    Safe for the several dataloader worker processes that share it. Writes go to
    a temporary file in the same directory and are moved into place, so a reader
    sees either the previous complete file or the new one, never a half-written
    array. Two workers computing the same tile is wasted work, not corruption:
    they write byte-identical content.
    """

    def __init__(self, directory: Path, fingerprint: str, shape: tuple[int, int]) -> None:
        """Initialise the cache.

        Args:
            directory: Where to keep the entries.
            fingerprint: Digest of everything that changes the masks -- the
                screen's thresholds and the working resolution. Part of every
                key, so a threshold change misses rather than reading masks made
                under the old one.
            shape: Expected mask shape. An entry of any other shape is treated
                as a miss, which is what makes a tile-size change safe.
        """
        self._directory = directory
        self._fingerprint = fingerprint
        self._shape = shape
        self._hits = 0
        self._misses = 0

    @property
    def statistics(self) -> tuple[int, int]:
        """Return hits and misses so far in this process."""
        return self._hits, self._misses

    def get(
        self, slideId: str, x: int, y: int, compute: Callable[[], MaskPair]
    ) -> MaskPair:
        """Return the masks for one tile, computing and storing them on a miss.

        A failure to read or write is logged once and swallowed: the cache is an
        optimisation, and a full disk or a permissions problem must slow the run
        down rather than stop it or, worse, change what it trains on.
        """
        path = self._path(slideId, x, y)
        cached = self._read(path)
        if cached is not None:
            self._hits += 1
            return cached
        self._misses += 1
        computed = compute()
        self._write(path, computed)
        return computed

    def _path(self, slideId: str, x: int, y: int) -> Path:
        """Return the entry path for one tile position.

        Sharded by the first two characters of the digest. A cohort of 815
        slides at forty tiles each is 32,600 files, and a single flat directory
        of those is slow to enumerate on Windows.
        """
        digest = hashlib.sha256(
            f"{_LAYOUT}|{self._fingerprint}|{slideId}|{x}|{y}".encode()
        ).hexdigest()
        return self._directory / digest[:2] / f"{digest}.npz"

    def _read(self, path: Path) -> MaskPair | None:
        """Return a stored pair, or ``None`` when absent or unusable.

        The stored shape is checked rather than assumed. ``np.unpackbits`` pads
        with zeros when ``count`` exceeds the bits actually present, so reading a
        64x64 entry as 128x128 succeeds and returns a mostly-blank mask -- a
        silent wrong answer, which for a cache whose only job is exactness is the
        worst possible failure. Recording the shape turns that into a miss.
        """
        if not path.is_file():
            return None
        try:
            with np.load(path) as stored:
                shape = tuple(int(value) for value in stored["shape"])
                if shape != self._shape:
                    _logger.debug(
                        "Mask cache entry %s holds %s, wanted %s; recomputing.",
                        path,
                        shape,
                        self._shape,
                    )
                    return None
                count = self._shape[0] * self._shape[1]
                damaged = np.unpackbits(stored["damaged"], count=count).astype(bool)
                uncertain = np.unpackbits(stored["uncertain"], count=count).astype(bool)
        except (OSError, ValueError, KeyError) as error:
            _logger.debug("Ignoring unreadable mask cache entry %s (%s).", path, error)
            return None
        return MaskPair(
            damaged=damaged.reshape(self._shape), uncertain=uncertain.reshape(self._shape)
        )

    def _write(self, path: Path, pair: MaskPair) -> None:
        """Store a pair, atomically."""
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            handle, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
            try:
                with os.fdopen(handle, "wb") as stream:
                    np.savez_compressed(
                        stream,
                        shape=np.asarray(pair.damaged.shape, dtype=np.int64),
                        damaged=np.packbits(pair.damaged),
                        uncertain=np.packbits(pair.uncertain),
                    )
                os.replace(temporary, path)
            except BaseException:
                Path(temporary).unlink(missing_ok=True)
                raise
        except OSError as error:
            _logger.debug("Could not store mask cache entry %s (%s).", path, error)
