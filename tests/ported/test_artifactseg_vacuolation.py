"""Tests for the labelling of real freezing damage in training canvases.

These exist because of a measured failure, not a hypothetical one. The detector
scored zero on ``iceCrystal`` across 120 blindly judged tiles, and the cause was
not the architecture, the loss or the generator: a mean 9.9% of every training
canvas was real ice-crystal vacuolation labelled ``tissue``, while the synthetic
generator's vacuolation in the same tile was labelled ``iceCrystal``. The
training set asked the model to separate two identical things by their renderer,
and the model answered correctly by calling all of it normal.

Every test here fails against that earlier design. That is the point of them:
this is the one bug in this module that cost a whole class, and it was invisible
to every metric the project computed, because those metrics were all measured
against the same synthetic labels that carried the contradiction.
"""

from __future__ import annotations

import numpy as np
import pytest

from frozenqc.artifactseg.cleanpool import (
    CleanTileCandidate,
    CleanTileScreen,
    measureVacuolation,
    stratifyByVacuolation,
)
from frozenqc.artifactseg.constants import (
    CLASS_BACKGROUND,
    CLASS_ICE_CRYSTAL,
    CLASS_MARKING_DYE,
    CLASS_TISSUE,
    IGNORE_INDEX,
)
from frozenqc.artifactseg.synthetic.compositor import ArtifactCompositor, CompositionPolicy

_MPP = 0.5


def _punch(tissue, fromColumn: int, toColumn: int, spacing: int, radius: int):
    """Punch a lattice of round vacuoles into a column range, in place."""
    yy, xx = np.mgrid[0 : tissue.shape[0], 0 : tissue.shape[1]]
    for centreY in range(spacing // 2, tissue.shape[0], spacing):
        for centreX in range(fromColumn + spacing // 2, toColumn, spacing):
            tissue &= ((yy - centreY) ** 2 + (xx - centreX) ** 2) > radius**2
    return tissue


def _tissueWithVacuoles(size: int = 384, spacing: int = 24, radius: int = 10):
    """Return a solid tissue block whose right half is punched with vacuoles.

    The defaults put 55% of the damaged half into clear space, which is squarely
    inside the range the cohort actually shows -- its measured vacuolated
    fraction runs from 0.08 at the fifth percentile to 0.98 at the ninety-fifth.
    """
    return _punch(np.ones((size, size), dtype=bool), size // 2, size, spacing, radius)


def _canvas(tissue):
    """Return an image whose tissue is grey and whose vacuoles are glass."""
    return np.where(tissue[..., None], 160, 240).astype(np.uint8).repeat(3, axis=2)


def test_measuredDamageIsThreeBandsNotTwo() -> None:
    # The boundary between normal frozen intercellular space and freezing damage
    # is a clinical judgement nobody on this project has made. Forcing every
    # pixel into "damaged" or "normal" invents that judgement; the middle band
    # exists so the trainer can be told the truth, which is that it is unknown.
    tissue = _tissueWithVacuoles()
    screen = CleanTileScreen(solidDensity=0.65, uncertainDensity=0.75)
    measured = measureVacuolation(tissue, _MPP, screen)

    assert not (measured.damaged & measured.uncertain).any(), "the bands overlap"
    assert (measured.damaged & ~measured.footprint).sum() == 0
    assert (measured.uncertain & ~measured.footprint).sum() == 0
    assert measured.uncertain.any(), "no equivocal band was produced at all"


def test_damageIsFoundOnTheVacuolatedSideAndNotTheSolidSide() -> None:
    tissue = _tissueWithVacuoles()
    measured = measureVacuolation(tissue, _MPP, CleanTileScreen())
    half = tissue.shape[1] // 2
    assert measured.damaged[:, half:].mean() > 0.3, "punched tissue was called intact"
    assert measured.damaged[:, :half].mean() < 0.02, "solid tissue was called damaged"


def test_theOpeningRemovesSpeckleButKeepsAField() -> None:
    # Ice crystal is a field. An isolated clear space narrower than a few cells
    # is ordinary histology, and labelling it damage is how a detector ends up
    # condemning normal tissue -- which is what the user reported by eye.
    narrow = _punch(np.ones((384, 384), dtype=bool), 192, 252, 24, 10)
    raw = measureVacuolation(narrow, _MPP, CleanTileScreen(vacuoleOpeningMicrons=0.0))
    opened = measureVacuolation(narrow, _MPP, CleanTileScreen(vacuoleOpeningMicrons=20.0))
    assert raw.fraction > 0.05, "the fixture produced no damage to open away"
    assert opened.fraction == 0.0, "a 30 um streak of damage survived a 20 um opening"

    field = _tissueWithVacuoles()
    kept = measureVacuolation(field, _MPP, CleanTileScreen(vacuoleOpeningMicrons=20.0))
    assert kept.fraction > 0.4, "the opening erased a genuine field of damage"


def test_aVacuolatedCanvasIsNotLabelledTissue() -> None:
    """The regression test for the bug that cost the class.

    Composite nothing at all into a vacuolated canvas and the label map must
    still say ``iceCrystal`` where the tissue is moth-eaten. Under the earlier
    design every one of those pixels came back ``tissue``.
    """
    tissue = _tissueWithVacuoles()
    measured = measureVacuolation(tissue, _MPP, CleanTileScreen())
    compositor = ArtifactCompositor({}, CompositionPolicy(weights={}, cleanFraction=1.0))
    result = compositor.compose(
        _canvas(tissue), np.random.default_rng(0), tissue, measured.damaged, measured.uncertain
    )

    onDamage = result.labels[measured.damaged]
    assert onDamage.size, "the fixture produced no damage to check"
    assert (onDamage == CLASS_ICE_CRYSTAL).all(), (
        "measured freezing damage was labelled something other than iceCrystal"
    )
    # Including the clear spaces themselves. The synthetic generator labels the
    # affected field rather than the holes it punched, because that is what a
    # reader outlines; if the real label stopped at the surviving tissue walls
    # the model would once again have a cue that separates drawn damage from
    # real damage, which is the whole failure being repaired here.
    holes = measured.damaged & ~tissue
    assert holes.any(), "the fixture has no clear space inside the damaged field"
    assert (result.labels[holes] == CLASS_ICE_CRYSTAL).all()

    assert (result.labels[measured.uncertain] == IGNORE_INDEX).all()
    solid = tissue & ~measured.damaged & ~measured.uncertain
    assert (result.labels[solid] == CLASS_TISSUE).all()
    offSection = ~tissue & ~measured.damaged & ~measured.uncertain
    assert (result.labels[offSection] == CLASS_BACKGROUND).all()


def test_omittingTheMeasurementReproducesTheOldBehaviourExactly() -> None:
    # Kept deliberately: old experiments must remain replayable, and the failure
    # has to stay reachable so it can be pointed at rather than described.
    tissue = _tissueWithVacuoles()
    compositor = ArtifactCompositor({}, CompositionPolicy(weights={}, cleanFraction=1.0))
    result = compositor.compose(_canvas(tissue), np.random.default_rng(0), tissue)
    assert (result.labels[tissue] == CLASS_TISSUE).all()
    assert not (result.labels == CLASS_ICE_CRYSTAL).any()


class _Flood:
    """A generator that floods a fixed region, for priority tests."""

    name = "test.flood"
    classIndex = CLASS_MARKING_DYE

    def __init__(self, fromColumn: float) -> None:
        self._fromColumn = fromColumn

    def draw(self, image, tissue, rng):
        """Return the image untouched and a mask over the right-hand share."""
        mask = np.zeros(image.shape[:2], dtype=bool)
        mask[:, int(image.shape[1] * self._fromColumn) :] = True
        return image, mask, {}


def _flooding(fromColumn: float) -> ArtifactCompositor:
    """Return a compositor that always draws one flood."""
    return ArtifactCompositor(
        {"markingDye": _Flood(fromColumn)},
        CompositionPolicy(
            weights={"markingDye": 1.0}, cleanFraction=0.0, minArtifacts=1, maxArtifacts=1
        ),
    )


def test_anArtifactDrawnOverDamagedTissueStillWins() -> None:
    # Ink on top of an ice-crystal field is ink. Seeding the label map before
    # the generators run must not make the canvas outrank what covers it.
    tissue = _tissueWithVacuoles()
    measured = measureVacuolation(tissue, _MPP, CleanTileScreen())
    result = _flooding(0.5).compose(
        _canvas(tissue), np.random.default_rng(0), tissue, measured.damaged, measured.uncertain
    )
    covered = measured.damaged.copy()
    covered[:, : tissue.shape[1] // 2] = False
    assert covered.any(), "the fixture put no damage under the flood"
    assert (result.labels[covered] == CLASS_MARKING_DYE).all(), (
        "canvas damage outranked an artifact composited on top of it"
    )


def test_theEquivocalBandStaysOverwritable() -> None:
    # Ignore is a weaker claim than tissue, not a stronger one. If it outranked
    # a generator, an artifact drawn over mildly vacuolated tissue would vanish
    # from the labels entirely.
    tissue = _tissueWithVacuoles()
    measured = measureVacuolation(tissue, _MPP, CleanTileScreen())
    result = _flooding(0.0).compose(
        _canvas(tissue), np.random.default_rng(0), tissue, measured.damaged, measured.uncertain
    )
    assert not (result.labels == IGNORE_INDEX).any(), "ignore blocked a drawn artifact"


def test_thePoolSpreadsAcrossTheVacuolationRange() -> None:
    # Ranking by cleanliness and keeping the best N drew every canvas from the
    # least-vacuolated 7.6% of the cohort, which is how the training set stopped
    # resembling the slides it was deployed on.
    candidates = [
        CleanTileCandidate(
            x=index,
            y=0,
            coverage=1.0,
            focusScore=1.0,
            vacuoleFraction=index / 1000.0,
            cleanliness=1.0 - index / 1000.0,
        )
        for index in range(1000)
    ]
    chosen = stratifyByVacuolation(candidates, 20)
    assert len(chosen) == 20
    fractions = [candidate.vacuoleFraction for candidate in chosen]
    assert max(fractions) > 0.75, "the pool never reached the damaged end of the cohort"
    assert min(fractions) < 0.05, "the pool never reached the intact end"

    assert max(candidate.vacuoleFraction for candidate in candidates[:20]) < 0.05, (
        "fixture no longer demonstrates the bias the stratification removes"
    )


def test_stratificationKeepsEverythingWhenItCanAndNeverDuplicates() -> None:
    candidates = [
        CleanTileCandidate(
            x=index,
            y=0,
            coverage=1.0,
            focusScore=1.0,
            vacuoleFraction=index / 10.0,
            cleanliness=1.0,
        )
        for index in range(10)
    ]
    assert len(stratifyByVacuolation(candidates, 50)) == 10
    chosen = stratifyByVacuolation(candidates, 7)
    assert len({candidate.x for candidate in chosen}) == 7


@pytest.mark.parametrize("mpp", [0.25, 0.5, 1.0])
def test_theMeasurementIsPhysicalNotPixelBased(mpp: float) -> None:
    # The same section measured at three resolutions must give the same answer,
    # or the label the model trains on depends on which ladder rung produced it.
    # Sizes here are in microns and converted, exactly as the module's own
    # windows are, so this fails the moment a pixel constant creeps back in.
    scale = 0.5 / mpp
    tissue = _tissueWithVacuoles(
        size=int(round(192 / mpp)),
        spacing=max(4, int(round(24 * scale))),
        radius=max(2, int(round(10 * scale))),
    )
    measured = measureVacuolation(tissue, mpp, CleanTileScreen())
    damagedSide = measured.damaged[:, tissue.shape[1] // 2 :].mean()
    assert 0.5 < damagedSide, f"at {mpp} um/px the damaged half measured {damagedSide:.3f}"
    assert measured.damaged[:, : tissue.shape[1] // 2].mean() < 0.05
