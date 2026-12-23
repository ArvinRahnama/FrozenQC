"""Tests for the vacuolation mask cache.

The cache exists for speed, but the only property that matters is that it is
*exact*: a cached epoch and an uncached one must train on identical labels. A
cache that returned subtly different masks would be far worse than no cache,
because the thresholds those masks encode were fitted against 360 blind
gradings, and nothing downstream would notice the drift.
"""

from __future__ import annotations

import numpy as np
import pytest

from frozenqc.artifactseg.maskcache import MaskPair, VacuolationMaskCache

_SHAPE = (64, 64)


def _pair(seed: int) -> MaskPair:
    """Return a deterministic, non-trivial mask pair."""
    rng = np.random.default_rng(seed)
    damaged = rng.random(_SHAPE) < 0.3
    uncertain = (rng.random(_SHAPE) < 0.2) & ~damaged
    return MaskPair(damaged=damaged, uncertain=uncertain)


def _counting(pair: MaskPair):
    """Return a compute callable and a mutable call counter."""
    calls: list[int] = []

    def compute() -> MaskPair:
        calls.append(1)
        return pair

    return compute, calls


def test_aHitReturnsTheIdenticalMasks(tmp_path) -> None:
    cache = VacuolationMaskCache(tmp_path, "fp", _SHAPE)
    original = _pair(0)
    compute, calls = _counting(original)

    first = cache.get("S1", 10, 20, compute)
    second = cache.get("S1", 10, 20, compute)

    assert len(calls) == 1, "the second call recomputed instead of hitting the cache"
    assert np.array_equal(second.damaged, original.damaged)
    assert np.array_equal(second.uncertain, original.uncertain)
    assert np.array_equal(first.damaged, second.damaged)
    assert cache.statistics == (1, 1)


def test_positionsAndSlidesDoNotCollide(tmp_path) -> None:
    cache = VacuolationMaskCache(tmp_path, "fp", _SHAPE)
    stored = {}
    for index, (slideId, x, y) in enumerate(
        [("S1", 0, 0), ("S1", 0, 512), ("S1", 512, 0), ("S2", 0, 0)]
    ):
        pair = _pair(index)
        stored[(slideId, x, y)] = pair
        cache.get(slideId, x, y, lambda pair=pair: pair)

    for (slideId, x, y), pair in stored.items():
        got = cache.get(slideId, x, y, lambda: pytest.fail("recomputed a stored entry"))
        assert np.array_equal(got.damaged, pair.damaged), f"{slideId} {x},{y} collided"


def test_aDifferentFingerprintMissesRatherThanReadingStaleMasks(tmp_path) -> None:
    # The failure this prevents is the dangerous one: changing a density
    # threshold and silently training on masks measured under the old one.
    first = VacuolationMaskCache(tmp_path, "thresholds-v1", _SHAPE)
    first.get("S1", 0, 0, lambda: _pair(1))

    second = VacuolationMaskCache(tmp_path, "thresholds-v2", _SHAPE)
    compute, calls = _counting(_pair(2))
    second.get("S1", 0, 0, compute)
    assert len(calls) == 1, "a threshold change read masks made under the old one"


def test_aDifferentShapeMissesRatherThanReturningTheWrongSize(tmp_path) -> None:
    small = VacuolationMaskCache(tmp_path, "fp", _SHAPE)
    small.get("S1", 0, 0, lambda: _pair(3))

    large = VacuolationMaskCache(tmp_path, "fp", (128, 128))
    rng = np.random.default_rng(4)
    expected = MaskPair(
        damaged=rng.random((128, 128)) < 0.3, uncertain=rng.random((128, 128)) < 0.1
    )
    got = large.get("S1", 0, 0, lambda: expected)
    assert got.damaged.shape == (128, 128)
    assert np.array_equal(got.damaged, expected.damaged)


def test_acorruptEntryFallsBackToComputingRatherThanFailing(tmp_path) -> None:
    # The cache is an optimisation. A damaged file must slow the run down, never
    # stop it and never change what it trains on.
    cache = VacuolationMaskCache(tmp_path, "fp", _SHAPE)
    original = _pair(5)
    cache.get("S1", 7, 7, lambda: original)

    for path in tmp_path.rglob("*.npz"):
        path.write_bytes(b"not an npz file at all")

    compute, calls = _counting(original)
    got = cache.get("S1", 7, 7, compute)
    assert len(calls) == 1
    assert np.array_equal(got.damaged, original.damaged)


def test_anUnwritableDirectoryDegradesInsteadOfRaising(tmp_path) -> None:
    blocked = tmp_path / "file-not-a-directory"
    blocked.write_text("occupied", encoding="utf-8")
    cache = VacuolationMaskCache(blocked, "fp", _SHAPE)
    original = _pair(6)
    got = cache.get("S1", 0, 0, lambda: original)
    assert np.array_equal(got.damaged, original.damaged)
    assert cache.statistics == (0, 1)


def test_noTemporaryFilesAreLeftBehind(tmp_path) -> None:
    cache = VacuolationMaskCache(tmp_path, "fp", _SHAPE)
    for index in range(5):
        cache.get("S1", index, 0, lambda index=index: _pair(index))
    assert not list(tmp_path.rglob("*.tmp")), "an interrupted write would be readable"


def test_theCacheRoundTripsEveryBitOfBothMasks(tmp_path) -> None:
    # packbits/unpackbits pads to a byte boundary; a shape whose area is not a
    # multiple of eight is where an off-by-one would show.
    shape = (13, 11)
    rng = np.random.default_rng(7)
    original = MaskPair(damaged=rng.random(shape) < 0.5, uncertain=rng.random(shape) < 0.5)
    cache = VacuolationMaskCache(tmp_path, "fp", shape)
    cache.get("S1", 0, 0, lambda: original)
    got = cache.get("S1", 0, 0, lambda: pytest.fail("recomputed"))
    assert np.array_equal(got.damaged, original.damaged)
    assert np.array_equal(got.uncertain, original.uncertain)


def test_theCachedMasksMatchTheMeasurementExactly(tmp_path) -> None:
    """End to end: what comes back is what measureVacuolation produced."""
    from frozenqc.artifactseg.cleanpool import CleanTileScreen, measureVacuolation

    tissue = np.ones((256, 256), dtype=bool)
    yy, xx = np.mgrid[0:256, 0:256]
    for centreY in range(12, 256, 24):
        for centreX in range(140, 256, 24):
            tissue &= ((yy - centreY) ** 2 + (xx - centreX) ** 2) > 100

    screen = CleanTileScreen()
    measured = measureVacuolation(tissue, 0.5, screen)
    cache = VacuolationMaskCache(tmp_path, "fp", (256, 256))
    cache.get(
        "S1", 0, 0, lambda: MaskPair(damaged=measured.damaged, uncertain=measured.uncertain)
    )
    got = cache.get("S1", 0, 0, lambda: pytest.fail("recomputed"))
    assert np.array_equal(got.damaged, measured.damaged)
    assert np.array_equal(got.uncertain, measured.uncertain)
    assert got.damaged.any(), "the fixture produced no damage, so this proved nothing"
