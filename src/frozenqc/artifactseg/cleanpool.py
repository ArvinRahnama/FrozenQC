"""Finding clean tissue to composite synthetic artifacts into.

Purpose:
    Select tiles from this cohort's own slides that are as close to defect-free
    as a frozen section gets, so the synthetic engine has something honest to
    draw on.

    This module is the weakest link in synthetic training and is written to be
    obviously so. Every pixel of a mined tile that no generator later covers is
    labelled ``tissue``, so a defect the miner fails to notice becomes a positive
    example of *normal*. Generator realism cannot fix that; only the miner can.
    It is therefore deliberately conservative: it rejects on any doubt, accepts
    that it will discard a great deal of usable tissue, and reports what it
    rejected on so the bias it introduces is visible rather than assumed.

    **It does not use any model.** The screens are direct physical measurements
    -- tissue coverage, local density, high-frequency energy, colour geometry --
    for two reasons. A learned screen would make the training set a function of
    another model's opinion, which is the circularity this whole module exists to
    avoid. And a rule can be read, argued with and swept; a checkpoint cannot.

    **Vacuolation used to be a reason to reject a tile, and that was the mistake
    that broke the model.** This cohort's defining defect is freezing damage.
    Rejecting on it kept the worst out of the pool but not the rest: measured
    over the 13,432 tiles actually mined, a mean 9.9% of every accepted canvas
    was vacuolated anyway, and the compositor labelled all of it ``tissue``. The
    training set therefore asserted that real vacuolation is normal while
    synthetic vacuolation is ``iceCrystal``, the two being separable only by the
    generator's rendering signature. The model learned exactly that, and
    detected ice crystal on none of 120 blindly judged tiles.

    So vacuolation is labelled now rather than screened out --
    :func:`measureVacuolation` is the one definition, used both here and by the
    dataset that builds canvases -- and this screen's remaining job is only to
    leave enough intact tissue to composite into. The density threshold that
    decides what counts as damaged is no longer a quantile of the cohort: it is
    fitted to 360 blind judgements, in
    the prior project (see ``docs/REPOSITORY_AUDIT.md``).

Responsibilities:
    Scoring and selecting tile positions. No slide opening of its own, no
    compositing, no caching policy.

Dependencies:
    NumPy, OpenCV, and the artifactseg/artifact/preprocessing/wsi layers.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from frozenqc.preprocessing.marker import detectMarker

# Local-density window, in microns, that vacuolation is measured over. Matches
# the physical window the project's frozen-section rule uses, so "vacuolated"
# means the same thing to the miner and to that rule.
_DENSITY_WINDOW_MICRONS = 22.5

# Tissue-density floor, and the band above it in which the answer is honestly
# unknown. Both are defaults for :class:`CleanTileScreen`; nothing reads them
# directly, so an experiment can move the boundary without editing this module.
#
# 0.65 is not a quantile. Sweeping this threshold against the 120 tiles graded
# by three blind judges each gave, at a 20 um opening: recall 0.808, precision
# 0.716, and a mean extent bias of +0.068 of a tile. Raising it to the previous
# 0.80 buys recall 0.936 at an extent bias of +0.281 -- the model would call a
# third of every clean tile damaged, which is the failure the user reported by
# eye before any of this was measured.
_SOLID_DENSITY = 0.65

# Above this local density the tissue is intact. Between the two the section is
# neither convincingly damaged nor convincingly normal, and the pixels are
# labelled ``IGNORE_INDEX`` rather than guessed at. The boundary between normal
# frozen intercellular space and freezing damage is a clinical judgement that
# nobody on this project has made; this band is where that judgement would go.
_UNCERTAIN_DENSITY = 0.75

# Opening radius, in microns, applied to the thresholded mask. Ice crystal is a
# field, not speckle: isolated sub-cellular low-density spots are ordinary
# intercellular space. Measured, the opening cuts extent bias from +0.122 to
# +0.068 while costing 0.064 of recall.
_VACUOLE_OPENING_MICRONS = 20.0

# Optical density above which a pixel counts as tissue rather than glass.
_TISSUE_OD = 0.15

# Kernel, in microns, closing the tissue mask into the section footprint. Must
# exceed the ordinary gap between cells so the interior fills, while staying
# below the gap between separate fragments so they do not bridge into one.
_FOOTPRINT_CLOSING_MICRONS = 30.0


@dataclass(frozen=True, slots=True)
class CleanTileScreen:
    """The thresholds a tile must pass to enter the clean pool.

    **Every default here was measured, not chosen.** The first version of this
    screen was written from intuition and rejected 99% of the cohort, because
    intuition about "clean tissue" comes from FFPE. Sampling 240 tiles at
    0.5 um/px across four slides spanning the cohort gave the real distributions,
    and the defaults are quantiles of those:

    ======================  ======  ======  ======  ======
    measurement             p5      p25     median  p95
    ======================  ======  ======  ======  ======
    footprint coverage      0.596   0.947   1.000   1.000
    raw tissue fraction     0.288   0.505   0.639   0.878
    vacuolated fraction     0.082   0.450   0.703   0.984
    focus score             0.692   1.022   1.507   2.828
    ======================  ======  ======  ======  ======

    Two of those rows changed the design.

    Raw tissue fraction has a *median of 0.64*, so the original 0.85 floor was
    unreachable -- frozen brain at 0.5 um/px is full of intercellular space that
    is not damage. Coverage is therefore measured against the closed section
    footprint, which asks the question that was actually meant: is this tile on
    the section, or hanging off its edge.

    Vacuolated fraction has a *median of 0.70* at the old 0.80 density floor.
    There is no pristine tissue in this cohort to mine, and the first version of
    this screen responded by taking the least-vacuolated 7.6% -- which made the
    canvas pool a poor likeness of the slides the model is deployed on, and
    still left a mean 9.9% of each canvas vacuolated and labelled ``tissue``.

    ``maxVacuoleFraction`` no longer carries that decision. Vacuolation is
    labelled by :func:`measureVacuolation`, so admitting a vacuolated tile now
    teaches the model what freezing damage looks like instead of teaching it
    that freezing damage is normal. What is left for this threshold is the
    modest question of whether enough intact tissue remains to composite other
    artifacts into, which is why the default is permissive.

    Attributes:
        minCoverage: Share of the tile that must lie inside the section
            footprint -- the tissue mask closed across its own intercellular
            gaps. Rejects tiles hanging off the section edge.
        maxVacuoleFraction: Share of the footprint allowed to fall below
            ``solidDensity``. No longer the ice-crystal decision boundary; a
            floor on how much intact tissue a canvas must retain.
        maxInkFraction: Share of the tile allowed to be marker or dye.
        minFocusScore: Floor on high-frequency energy normalised by local
            contrast, so a pale tile is not judged soft for being pale.
        maxDarkFraction: Share allowed to be very dark, catching stain blobs,
            deep folds and burnt edges without naming which.
        maxSaturationOutliers: Share whose hue lies outside the H&E band,
            catching dye the marker rule alone misses.
        solidDensity: Local tissue density below which the section counts as
            freezing-damaged. Calibrated against blind judgement, not chosen.
        uncertainDensity: Density above which the section counts as intact.
            Between the two, pixels are ignored rather than guessed at.
        vacuoleOpeningMicrons: Opening radius applied to the damaged mask, so
            a field is labelled and speckle is not.
    """

    minCoverage: float = 0.95
    maxVacuoleFraction: float = 0.85
    maxInkFraction: float = 0.002
    minFocusScore: float = 0.85
    maxDarkFraction: float = 0.03
    maxSaturationOutliers: float = 0.01
    solidDensity: float = _SOLID_DENSITY
    uncertainDensity: float = _UNCERTAIN_DENSITY
    vacuoleOpeningMicrons: float = _VACUOLE_OPENING_MICRONS


@dataclass(frozen=True, slots=True)
class CleanTileCandidate:
    """One position that passed every screen.

    Attributes:
        x: Level-0 x of the tile's top-left corner.
        y: Level-0 y of the tile's top-left corner.
        coverage: Measured section-footprint coverage.
        focusScore: Measured normalised high-frequency energy.
        vacuoleFraction: Measured share below the density floor.
        cleanliness: Combined score, higher is cleaner, used only for ranking.
    """

    x: int
    y: int
    coverage: float
    focusScore: float
    vacuoleFraction: float
    cleanliness: float


@dataclass(frozen=True, slots=True)
class CleanPoolReport:
    """What a mining pass found and, more usefully, what it threw away.

    Attributes:
        slideId: The slide mined.
        examined: Positions tested.
        accepted: Positions that passed every screen.
        rejections: Count per screen that rejected first, so a slide contributing
            nothing can be explained rather than merely noticed.
    """

    slideId: str
    examined: int
    accepted: int
    rejections: dict[str, int]

    @property
    def acceptanceRate(self) -> float:
        """Return the share of examined positions that were accepted."""
        return self.accepted / self.examined if self.examined else 0.0


@dataclass(frozen=True, slots=True)
class VacuolationMasks:
    """Where the density rule says a section is freezing-damaged.

    Attributes:
        footprint: The section footprint -- the tissue mask closed across its
            own intercellular gaps. Everything else is measured inside this.
        damaged: Footprint pixels the rule calls ice-crystal damage.
        uncertain: Footprint pixels that are neither convincingly damaged nor
            convincingly intact. Labelled ``IGNORE_INDEX``, never guessed at.
        fraction: ``damaged`` as a share of ``footprint``.
    """

    footprint: np.ndarray
    damaged: np.ndarray
    uncertain: np.ndarray
    fraction: float


def sectionFootprint(tissue: np.ndarray, mpp: float) -> np.ndarray:
    """Return the tissue mask closed across its own intercellular gaps.

    Coverage is judged against this rather than against raw tissue because raw
    tissue has a median of 0.64 on this cohort: the gaps between cells are not
    holes in the section.
    """
    side = int(max(3, round(_FOOTPRINT_CLOSING_MICRONS / max(mpp, 1e-3))) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))
    return cv2.morphologyEx(tissue.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)


def measureVacuolation(
    tissue: np.ndarray, mpp: float, screen: CleanTileScreen
) -> VacuolationMasks:
    """Return where freezing damage is, by direct measurement of the pixels.

    **This is the one definition of "vacuolated" in the project.** The miner
    calls it to decide whether a tile is minable and the dataset calls it to
    label the tile it mined, so a pixel cannot be damage to one and normal to
    the other -- which is precisely the contradiction that produced a model
    scoring zero on this class.

    The measurement is deliberately not a model. Local tissue density in a
    22.5 um window is a physical property of the section; a checkpoint's opinion
    of it would make the training labels a function of another model's error,
    and there would be no way to argue with the result.

    Three bands come out, not two. Below ``solidDensity`` the section is
    moth-eaten; above ``uncertainDensity`` it is intact; between them nobody on
    this project has the standing to say, so those pixels are returned as
    ``uncertain`` and the trainer ignores them. The alternative -- pushing the
    band into ``tissue`` because it is the majority class -- is what the
    previous design did implicitly, and it taught the model that mild freezing
    damage is normal.

    Args:
        tissue: Boolean tissue mask, marker already excluded.
        mpp: Microns per pixel of the mask.
        screen: Supplies the two density thresholds and the opening radius.

    Returns:
        The footprint, the two masks, and the damaged share of the footprint.
    """
    footprint = sectionFootprint(tissue, mpp)
    window = int(max(3, round(_DENSITY_WINDOW_MICRONS / max(mpp, 1e-3))) | 1)
    localDensity = cv2.boxFilter(
        tissue.astype(np.float32), -1, (window, window), normalize=True
    )

    damaged = footprint & (localDensity < screen.solidDensity)
    # Ice crystal is a field, not speckle. An isolated clear space narrower than
    # a few cells is ordinary intercellular space, and labelling it damage is
    # how a detector ends up condemning normal histology.
    radius = screen.vacuoleOpeningMicrons
    if radius > 0.0:
        side = int(max(3, round(radius / max(mpp, 1e-3))) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))
        damaged = cv2.morphologyEx(
            damaged.astype(np.uint8), cv2.MORPH_OPEN, kernel
        ).astype(bool)

    uncertain = footprint & ~damaged & (localDensity < screen.uncertainDensity)
    return VacuolationMasks(
        footprint=footprint,
        damaged=damaged,
        uncertain=uncertain,
        fraction=float(damaged.sum()) / max(float(footprint.sum()), 1.0),
    )


# Buckets the mined pool is spread across, by vacuolated fraction. Five is
# enough to span a cohort whose vacuolation runs from 0.08 to 0.98 without
# leaving buckets so narrow that most slides cannot fill them.
_VACUOLE_STRATA = 5


def stratifyByVacuolation(
    candidates: "list[CleanTileCandidate]", limit: int
) -> "list[CleanTileCandidate]":
    """Return ``limit`` candidates spread across the vacuolation range.

    Taking the top ``limit`` by cleanliness is what made the canvas pool a
    likeness of the cleanest corner of the cohort rather than of the cohort.
    Bucketing by vacuolated fraction and drawing round-robin keeps the
    within-bucket ranking -- the cleanest of each severity is still preferred --
    while guaranteeing the pool spans the range the model is deployed on.

    A slide with no heavily vacuolated tiles simply contributes none; the
    round-robin skips empty buckets rather than back-filling from the clean end,
    so a slide cannot quietly reintroduce the old bias by being uniform.

    Args:
        candidates: Candidates already sorted best-first.
        limit: How many to keep.

    Returns:
        At most ``limit`` candidates, in the order they were drawn.
    """
    if limit >= len(candidates):
        return list(candidates)
    buckets: list[list[CleanTileCandidate]] = [[] for _ in range(_VACUOLE_STRATA)]
    for candidate in candidates:
        rank = min(_VACUOLE_STRATA - 1, int(candidate.vacuoleFraction * _VACUOLE_STRATA))
        buckets[rank].append(candidate)
    chosen: list[CleanTileCandidate] = []
    depth = 0
    while True:
        taken = 0
        for bucket in buckets:
            if depth < len(bucket):
                chosen.append(bucket[depth])
                taken += 1
                if len(chosen) == limit:
                    return chosen
        if taken == 0:
            return chosen
        depth += 1


class CleanTileMiner:
    """Scores tile positions on a slide and keeps only the demonstrably clean."""

    def __init__(
        self,
        screen: CleanTileScreen,
        markerSaturation: float,
        markerBlackValue: float,
        glassValue: float,
    ) -> None:
        """Initialise the miner.

        Args:
            screen: The thresholds to apply.
            markerSaturation: Ink saturation floor, taken from the tissue stage
                so that a pixel this miner calls ink and a pixel tissue detection
                excludes as marker are the same pixel.
            markerBlackValue: Ink value ceiling for an opaque dark flood.
            glassValue: Value ceiling above which a pixel is bare glass.
        """
        self._screen = screen
        self._markerSaturation = markerSaturation
        self._markerBlackValue = markerBlackValue
        self._glassValue = glassValue

    def screenTile(self, tile, mpp):
        """Judge one already-extracted tile, and return why it failed if it did.

        The whole-slide :meth:`mine` pass runs at the coarse screening resolution
        because reading a cohort at 0.5 um/px would cost a level-0 decode per
        slide. But focus cannot be judged at 2 um/px -- the frequencies that
        separate sharp from soft are not in the image -- and neither can
        vacuolation, whose crystals are a few pixels across there. So a candidate
        found coarsely is *confirmed here*, on the pixels the model will see, and
        the coarse pass is only ever a way to avoid reading the whole slide at
        full resolution.

        Args:
            tile: An ``(H, W, 3)`` ``uint8`` RGB tile at ``mpp``.
            mpp: Microns per pixel of ``tile``.

        Returns:
            The first screen the tile fails and the measurements taken, or
            ``(None, measurements)`` when it passes.
        """
        measured = self.measure(tile, mpp)
        return self.reject(measured), measured

    def measure(self, tile, mpp):
        """Return every screen's measurement for one tile.

        Public because the calibration that set the defaults has to be
        reproducible: sweeping these thresholds means measuring a sample of the
        cohort and reading the quantiles off, which needs the measurements
        without the verdict attached.
        """
        marker = detectMarker(
            tile, self._markerSaturation, self._markerBlackValue, self._glassValue
        )
        grey = cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY)
        density = -np.log((grey.astype(np.float32) + 1.0) / 255.0)
        tissue = (density > _TISSUE_OD) & ~marker
        vacuolation = measureVacuolation(tissue, mpp, self._screen)

        laplacian = cv2.Laplacian(grey.astype(np.float32), cv2.CV_32F, ksize=3)
        contrast = cv2.GaussianBlur(np.abs(grey.astype(np.float32) - 128.0), (0, 0), 8.0)
        focus = np.abs(laplacian) / np.maximum(contrast, 8.0)

        hsv = cv2.cvtColor(tile, cv2.COLOR_RGB2HSV)
        hue = hsv[:, :, 0].astype(np.float32) * 2.0
        saturation = hsv[:, :, 1].astype(np.float32) / 255.0
        outlier = (hue >= 60.0) & (hue < 250.0) & (saturation > 0.25) & tissue

        return {
            "coverage": float(vacuolation.footprint.mean()),
            "tissueFraction": float(tissue.mean()),
            "vacuoleFraction": vacuolation.fraction,
            "inkFraction": float(marker.mean()),
            "focusScore": float(focus[tissue].mean()) if tissue.any() else 0.0,
            "darkFraction": float((grey < 60).mean()),
            "outlierFraction": float(outlier.mean()),
        }

    def reject(self, measured):
        """Return the name of the first screen a tile fails, or ``None``.

        First-failure rather than all-failures on purpose: the report exists to
        say why a slide contributed nothing, and a tile hanging off the section
        edge will also fail focus and density without those being the reason.

        Ink and darkness are tested *before* coverage, and the order matters for
        the diagnosis rather than the verdict. Both exclude their pixels from the
        tissue mask, so they lower coverage; tested after it, a tile a third
        covered in dye was rejected as "offSection", which is true and useless.
        A positive finding outranks a residual one.
        """
        screen = self._screen
        if measured["inkFraction"] > screen.maxInkFraction:
            return "ink"
        if measured["darkFraction"] > screen.maxDarkFraction:
            return "dark"
        if measured["coverage"] < screen.minCoverage:
            return "offSection"
        if measured["vacuoleFraction"] > screen.maxVacuoleFraction:
            return "vacuolated"
        if measured["focusScore"] < screen.minFocusScore:
            return "soft"
        if measured["outlierFraction"] > screen.maxSaturationOutliers:
            return "colourOutlier"
        return None

    def mine(self, image, mpp, tileSize, stride, limit=None):
        """Return candidate tile positions in one whole-slide image.

        A coarse pass whose job is to avoid reading a whole cohort at 0.5 um/px.
        Positions it accepts must still be confirmed by :meth:`screenTile` at the
        working resolution.

        **Every measurement is taken once for the whole image and summed per
        window with integral images.** The first version called the full
        per-tile pipeline -- distance transform, morphology, Laplacian, Gaussian
        blur, colour conversion -- at each of several thousand positions, and
        cost about two minutes a slide, which is thirty-four hours over this
        cohort. The masks do not depend on the window, so computing them once and
        reading each window's sum in constant time gives the same answer for a
        fraction of the cost.

        **Vacuolation is measured here to spread the pool across it, not to
        rank it away.** The earlier version scored candidates by
        ``coverage - 2 * vacuoleFraction`` and kept the best few per slide,
        which is a machine for building a canvas pool that looks nothing like
        the cohort: measured afterwards, it drew from the least-vacuolated 7.6%
        of tiles. Since freezing damage is now labelled rather than avoided,
        the pool should look like the slides, so candidates are bucketed by
        vacuolated fraction and taken round-robin across the buckets.

        At 2 um/px a 6-34 um vacuole is 3-17 pixels across -- coarse enough
        that the fine pass still makes every decision, fine enough to bucket by.

        Args:
            image: An ``(H, W, 3)`` ``uint8`` image of the whole slide at ``mpp``.
                Positions are returned in this image's frame.
            mpp: Microns per pixel of ``image``.
            tileSize: Tile side length in pixels of ``image``.
            stride: Step between candidate positions.
            limit: Keep at most this many, cleanest first.

        Returns:
            The accepted candidates and a report of what was rejected.
        """
        height, width = image.shape[:2]
        marker = detectMarker(
            image, self._markerSaturation, self._markerBlackValue, self._glassValue
        )
        grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        density = -np.log((grey.astype(np.float32) + 1.0) / 255.0)
        tissue = (density > _TISSUE_OD) & ~marker
        # The opening is skipped here on purpose: at the coarse mining
        # resolution a 20 um kernel is a handful of pixels and would erase the
        # signal rather than clean it. This pass only ranks; the label is made
        # at the working resolution, where the opening means something.
        coarse = CleanTileScreen(
            **{
                **{f: getattr(self._screen, f) for f in self._screen.__slots__},
                "vacuoleOpeningMicrons": 0.0,
            }
        )
        vacuolation = measureVacuolation(tissue, mpp, coarse)
        footprint, vacuolated = vacuolation.footprint, vacuolation.damaged

        integrals = {
            "footprint": cv2.integral(footprint.astype(np.uint8)),
            "marker": cv2.integral(marker.astype(np.uint8)),
            "dark": cv2.integral((grey < 60).astype(np.uint8)),
            "vacuolated": cv2.integral(vacuolated.astype(np.uint8)),
        }

        def windowSum(name, x, y):
            table = integrals[name]
            return float(
                table[y + tileSize, x + tileSize]
                - table[y, x + tileSize]
                - table[y + tileSize, x]
                + table[y, x]
            )

        area = float(tileSize * tileSize)
        rejections = {}
        candidates = []
        examined = 0
        for y in range(0, max(1, height - tileSize + 1), stride):
            for x in range(0, max(1, width - tileSize + 1), stride):
                examined += 1
                coverage = windowSum("footprint", x, y) / area
                # Same order as the full screen: ink and darkness are positive
                # findings and both lower coverage, so testing coverage first
                # would blame an inked tile on being off-section.
                if windowSum("marker", x, y) / area > self._screen.maxInkFraction:
                    rejections["ink"] = rejections.get("ink", 0) + 1
                    continue
                if windowSum("dark", x, y) / area > self._screen.maxDarkFraction:
                    rejections["dark"] = rejections.get("dark", 0) + 1
                    continue
                if coverage < self._screen.minCoverage:
                    rejections["offSection"] = rejections.get("offSection", 0) + 1
                    continue
                vacuoleFraction = windowSum("vacuolated", x, y) / max(
                    windowSum("footprint", x, y), 1.0
                )
                candidates.append(
                    CleanTileCandidate(
                        x=x,
                        y=y,
                        coverage=coverage,
                        focusScore=0.0,
                        vacuoleFraction=vacuoleFraction,
                        # Coverage alone. Vacuolation used to be penalised
                        # here, which is how the pool ended up unrepresentative;
                        # it now decides which bucket a candidate falls in, not
                        # whether it is wanted.
                        cleanliness=coverage,
                    )
                )
        candidates.sort(key=lambda candidate: -candidate.cleanliness)
        if limit is not None:
            candidates = stratifyByVacuolation(candidates, limit)
        report = CleanPoolReport(
            slideId="",
            examined=examined,
            accepted=len(candidates),
            rejections=dict(sorted(rejections.items(), key=lambda item: -item[1])),
        )
        return tuple(candidates), report
