"""Slide inference: any zoom, geometry, stitching, fusion, separate masks and coordinates."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from frozenqc.config.models import MultiLabelConfig
from frozenqc.config.service import loadConfig
from frozenqc.core.exceptions import ConfigurationError, InvalidSlideError
from frozenqc.multilabel.context import contextFor
from frozenqc.multilabel.dataset import ZoomPlan
from frozenqc.multilabel.fusion import (
    CANVAS_PX,
    Evidence,
    Fusion,
    WideCanvas,
    canvasEvidence,
    fitFusion,
    packLogits,
    tiledLogits,
    zoomKey,
)
from frozenqc.multilabel.infer import (
    OutputGrid,
    SlideSegmenter,
    clearBeneathOpaque,
    sampleRows,
    sectionOf,
    tileOrigins,
)
from frozenqc.multilabel.model import CONTEXT_CHANNELS, FrozenQcNet, buildFromSettings
from frozenqc.multilabel.realcuts import shifted
from frozenqc.multilabel.report import writeSlide
from frozenqc.multilabel.shapes import removeImplausible
from frozenqc.multilabel.taxonomy import CHANNEL_NAMES, TARGET_COUNT, VOID_CHANNEL, bit
from frozenqc.multilabel.views import readView
from frozenqc.wsi.models import SlideMetadata

FOLD, FOCUS, TEAR = (CHANNEL_NAMES.index(name) for name in ("fold", "outOfFocus", "tear"))


class FakeSlide:
    """An in-memory slide with tissue and two coloured, overlapping patches, and a pyramid."""

    def __init__(self, mpp: float, width: int = 2300, height: int = 1700) -> None:
        image = np.full((height, width, 3), 245, dtype=np.uint8)
        image[200:1500, 300:2000] = (200, 120, 170)
        image[500:1000, 700:1300, 0] = 90
        image[700:1300, 1000:1700, 1] = 30
        self.levels = [image, cv2.resize(image, (width // 4, height // 4), interpolation=cv2.INTER_AREA)]
        sizes = tuple((level.shape[1], level.shape[0]) for level in self.levels)
        self.metadata = SlideMetadata("test", 20.0, mpp, mpp, 2, sizes, (1.0, 4.0))

    def readRegion(self, location, level, size) -> np.ndarray:
        image = self.levels[level]
        x, y = (int(round(edge / self.metadata.levelDownsamples[level])) for edge in location)
        tile = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        part = image[max(y, 0) : y + size[1], max(x, 0) : x + size[0]]
        tile[: part.shape[0], : part.shape[1]] = part
        return tile


class ColourNet(torch.nn.Module):
    """Close up it sees folds (low red) and blur (low green); from afar only folds."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: set[float] = set()
        self.told: dict[float, float] = {}

    def forward(self, images, mpp, reference=None, context=None) -> torch.Tensor:
        self.told[float(mpp[0])] = float(context[:, -1].max())
        self.seen |= set(mpp.tolist())
        logits = torch.full((images.shape[0], TARGET_COUNT, *images.shape[2:]), -9.0)
        logits[:, FOLD] = torch.where(images[:, 0] < -0.3, 9.0, -9.0)
        if float(mpp[0]) <= 2:
            logits[:, FOCUS] = torch.where(images[:, 1] < -1.0, 9.0, -9.0)
        return logits


def fusionFor(*zooms: float) -> dict:
    weights = np.full((len(zooms), TARGET_COUNT), 1.0 / len(zooms))
    weights[:, FOCUS] = [1.0] + [0.0] * (len(zooms) - 1)
    return Fusion(zooms, weights, np.zeros(TARGET_COUNT), np.full(TARGET_COUNT, 0.5)).toRecord()


def segmenter(network: torch.nn.Module | None = None, **changes) -> SlideSegmenter:
    settings = MultiLabelConfig(batchSizeInference=4, readWorkers=2, **{"outputMpp": 1.0, **changes})
    single = {"thresholds": [0.5] * TARGET_COUNT, "temperatures": [1.0] * TARGET_COUNT}
    record = {
        "settings": {"tileSize": 512},
        "singleZoom": {"0.5": single, "2.0": single},
        "fusions": {zoomKey(z): fusionFor(*z) for z in ((0.5, 2.0, 8.0), (2.0, 8.0), (8.0,), (0.5,))},
    }
    tissue = loadConfig(Path("configs/default.yaml"), None).tissue
    return SlideSegmenter(network or ColourNet(), record, settings, tissue, "cpu")


@pytest.mark.parametrize("mpp", [0.5, 0.2525, 2.0])
def test_masksLandRightAndStaySeparateAtEveryMagnification(mpp: float) -> None:
    network = ColourNet()
    maps = segmenter(network).run(FakeSlide(mpp))
    assert maps.zooms == ((2.0, 8.0) if mpp == 2.0 else (0.5, 2.0, 8.0))
    assert network.seen == set(maps.zooms)
    # Only the widest view has nobody to ask.
    assert {zoom for zoom, told in network.told.items() if told == 0} == {8.0}
    scale = maps.grid.scale
    assert maps.grid.mpp == pytest.approx(max(1.0, mpp))
    fold, focus = (maps.bits & bit(FOLD)) != 0, (maps.bits & bit(FOCUS)) != 0
    for mask, box in ((fold, (700, 500, 1300, 1000)), (focus, (1000, 700, 1700, 1300))):
        ys, xs = np.nonzero(mask)
        found = [xs.min() * scale, ys.min() * scale, (xs.max() + 1) * scale, (ys.max() + 1) * scale]
        # A wide view blurs edges, by up to about one of its own pixels.
        assert np.allclose(found, box, atol=max(2.5 * scale, 8.0 / mpp))
    assert (fold & focus).sum() * scale**2 == pytest.approx(300 * 300, rel=0.12)


def test_stitchingLeavesNoSeams() -> None:
    fold = (segmenter().run(FakeSlide(0.5)).bits & bit(FOLD)) != 0
    ys, xs = np.nonzero(fold)
    assert fold[ys.min() + 5 : ys.max() - 4, xs.min() + 5 : xs.max() - 4].all()


def test_aSlideTooCoarseForEveryZoomIsRefused() -> None:
    with pytest.raises(InvalidSlideError):
        segmenter().run(FakeSlide(12.0))


def test_viewsShowTheRightPlaceAtEveryZoomAndGlassBeyondTheScan() -> None:
    slide = FakeSlide(0.5)
    for mpp in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
        side = 128
        half = side * mpp / 0.5 / 2
        view = readView(slide, 700 - half, 750 - half, side, mpp, 0.5)
        assert view.shape == (side, side, 3)
        middle = side // 2
        # The fold patch begins at x = 700: red drops from left to right of the middle.
        assert view[middle, middle - 6, 0] > 150 and view[middle, middle + 6, 0] < 120
    outside = readView(slide, -5000, -5000, 64, 0.5, 0.5)
    assert outside.min() > 240


def test_wideAnswersAreReadAtTheRightPlace() -> None:
    fine, coarse = OutputGrid(400, 300, 4.0, 0.5), OutputGrid(100, 75, 16.0, 0.5)
    ramp = torch.arange(100).float().view(1, 1, -1).expand(TARGET_COUNT, 75, 100) / 100 * 8 - 4
    rows = sampleRows((coarse, packLogits(ramp)), fine, 40, 20, "cpu")
    assert rows.shape == (TARGET_COUNT, 20, 400)
    # Output column 200 is the middle of the slide, and so is column 50 of the wide map.
    assert float(rows[0, 5, 200]) == pytest.approx(0.0, abs=0.1)
    assert float(rows[0, 5, 300]) == pytest.approx(2.0, abs=0.1)


def test_trainingMeetsTheWholeRangeOfZooms() -> None:
    plan = ZoomPlan((0.25, 0.5, 1.0, 2.0, 4.0, 8.0), (0.1, 0.3, 0.15, 0.2, 0.15, 0.1))
    rng = np.random.default_rng(0)
    sharp = np.array([plan.draw(0.25, rng) for _ in range(3000)])
    assert sharp.min() < 0.3 and sharp.max() > 7
    assert np.histogram(np.log2(sharp), bins=10, range=(-2, 3))[0].min() > 60
    usual = [plan.draw(0.5, rng) for _ in range(500)]
    assert min(usual) >= 0.4
    assert min(plan.draw(2.0, rng) for _ in range(200)) >= 1.6


def test_fusionTrustsTheZoomThatKnows() -> None:
    generator = torch.Generator().manual_seed(1)
    evidence = []
    bits = (1 << torch.arange(TARGET_COUNT)).view(-1, 1, 1)
    for patient in range(6):
        truth = torch.rand((TARGET_COUNT, 64, 64), generator=generator) < 0.2
        good = truth.float() * 6 - 3 + torch.randn(truth.shape, generator=generator)
        noise = torch.randn(truth.shape, generator=generator) * 3
        present = (truth * bits).sum(0).to(torch.int16)
        evidence.append(
            Evidence((packLogits(noise), packLogits(good)), present, torch.zeros_like(present), f"P{patient}")
        )
    fusion = fitFusion(evidence, (0.5, 2.0), (0, 1))
    tear = CHANNEL_NAMES.index("tear")
    assert fusion.weights[1, tear] > 5 * fusion.weights[0, tear]
    # Folds cannot be made out at 0.5 um per pixel, nor blur at 8.
    assert fusion.weights[0, FOLD] == 0
    assert fitFusion(evidence, (0.5, 8.0), (0, 1)).weights[1, FOCUS] == 0
    again = Fusion.fromRecord(json.loads(json.dumps(fusion.toRecord())))
    parts = evidence[0].answers((0, 1), "cpu")
    assert torch.allclose(again.combine(parts), fusion.combine(parts), atol=1e-3)


def test_tiledLogitsEqualAPixelwiseNetwork() -> None:
    image = np.random.default_rng(0).integers(0, 255, (900, 900, 3), dtype=np.uint8)
    result = tiledLogits(lambda x, _, __: x.permute(0, 3, 1, 2).float() / 255, image, 1.0, 512, 2)
    assert torch.allclose(result, torch.from_numpy(image).permute(2, 0, 1) / 255, atol=1e-4)


def test_tilesCoverEverythingAndEndAtTheEdge() -> None:
    for extent in (100, 256, 257, 1000):
        starts = tileOrigins(extent, 256, 192)
        covered = np.zeros(max(extent, 256), bool)
        for start in starts:
            covered[start : start + 256] = True
        assert covered.all() and max(starts[-1] + 256, extent) == max(extent, 256)


def test_nothingIsSaidAboutTissueUnderInk() -> None:
    ink, spot = (bit(CHANNEL_NAMES.index(name)) for name in ("markingDye", "darkSpot"))
    bits = np.array([[bit(FOLD) | ink, bit(FOLD) | bit(FOCUS), ink | spot | bit(FOCUS), bit(TEAR)]], dtype=np.uint16)
    clearBeneathOpaque(bits)
    assert bits.tolist() == [[ink, bit(FOLD) | bit(FOCUS), ink | spot | bit(FOCUS), bit(TEAR)]]


def test_findingsTooSmallToBeRealGoButVoidsStay() -> None:
    bits = np.zeros((400, 400), dtype=np.uint16)
    bits[2:6, 2:6] = bit(FOLD) | bit(VOID_CHANNEL)
    bits[100:112, 50:250] = bit(FOLD)
    bits[200:240, 200:240] = bit(TEAR) | bit(FOCUS)
    cleaned = removeImplausible(bits, 2.0)
    assert cleaned[3, 3] == bit(VOID_CHANNEL)
    # 80 um across is enough for a tear and too little to call a place blurred.
    assert cleaned[105, 100] == bit(FOLD) and cleaned[220, 220] == bit(TEAR)


def test_outputsAreOneMaskPerClassWithSlideCoordinates(tmp_path: Path) -> None:
    slide = FakeSlide(0.5)
    maps = segmenter().run(slide)
    summary = writeSlide(tmp_path, "S", maps, slide.levels[0], 0.9, "test")
    names = {path.stem for path in (tmp_path / "masks").glob("*.png")}
    assert names == {"fold", "outOfFocus", "section"}
    mask = cv2.imread(str(tmp_path / "masks" / "fold.png"), cv2.IMREAD_GRAYSCALE)
    assert mask.shape == (maps.grid.height, maps.grid.width) and set(np.unique(mask)) == {0, 255}
    assert summary["overlapFraction"] > 0.02 and summary["zoomsUmPerPixel"] == [0.5, 2.0, 8.0]
    features = json.loads((tmp_path / "regions.geojson").read_text())["features"]
    fold = next(f for f in features if f["properties"]["classification"]["name"] == "Tissue fold")
    points = np.array(fold["geometry"]["coordinates"][0])
    assert np.allclose([*points.min(0), *points.max(0)], [700, 500, 1300, 1000], atol=16)


def small(**changes) -> FrozenQcNet:
    return FrozenQcNet("timm-efficientnet-b0", "unet", pretrained=False, **changes).eval()


def test_everythingTheNetworkIsToldStartsWithoutEffectAndCanMatter() -> None:
    model = small(attention=True, slideReference=True, sharedContext=True)
    images = torch.randn(2, 3, 64, 64)
    grey, dark = torch.full((2, 5, 3), 0.8), torch.full((2, 5, 3), 0.3)
    near, far = torch.tensor([0.5, 0.5]), torch.tensor([8.0, 8.0])
    said = torch.ones(2, CONTEXT_CHANNELS, 16, 16)
    base = model(images, near, grey, torch.zeros_like(said))
    assert base.shape == (2, TARGET_COUNT, 64, 64)
    others = [(far, grey, 0 * said), (near, dark, 0 * said), (near, grey, said)]
    for arguments in others:
        assert torch.allclose(model(images, *arguments), base, atol=1e-5)
    for layer in (model.zoom.mix[-1], model.context.middle, model.colour.mix):
        torch.nn.init.normal_(layer.weight, std=0.3)
    base = model(images, near, grey, torch.zeros_like(said))
    for arguments in others:
        assert not torch.allclose(model(images, *arguments), base, atol=1e-3)


def test_earlierModelsStillLoad() -> None:
    old = small(voidHead=False, zoomConditioning=False)
    assert old(torch.randn(1, 3, 64, 64), torch.tensor([1.0]), None, None).shape == (1, TARGET_COUNT, 64, 64)
    assert set(small().state_dict()) == set(buildFromSettings(
        {"encoder": "timm-efficientnet-b0", "decoder": "unet", "voidHead": True, "zoomConditioning": True, "dropout": 0.1},
        False,
    ).state_dict())


def test_contextLandsOnTheRightPlace() -> None:
    # A wide map of 200 by 200 pixels in which every pixel says where it is.
    rows, columns = torch.meshgrid(torch.arange(200.0) + 0.5, torch.arange(200.0) + 0.5, indexing="ij")
    said = torch.zeros(TARGET_COUNT, 200, 200)
    said[0], said[1] = rows / 200 * 10, columns / 200 * 10
    for extent in (32.0, 64.0, 128.0):
        context = contextFor(said, 40.0, 50.0, extent, 256)
        assert context.shape == (CONTEXT_CHANNELS, 64, 64) and (context[-1] > 0.99).all()
        step = extent / 64
        for index in (3, 30, 60):
            assert float(context[0, index, 10]) * 200 == pytest.approx(40 + (index + 0.5) * step, abs=1.1)
            assert float(context[1, 10, index]) * 200 == pytest.approx(50 + (index + 0.5) * step, abs=1.1)
    beyond = contextFor(said, 180.0, 180.0, 64.0, 256)
    assert beyond[-1, 5, 5] > 0.99 and beyond[-1, 60, 60] == 0
    assert not contextFor(said, 900.0, 900.0, 64.0, 256).any()


def test_trainingViewsAndTheirContextShowTheSamePlace() -> None:
    from frozenqc.multilabel.dataset import CanvasBatch
    from frozenqc.multilabel.train import cutViews, lookWider

    class Teller(torch.nn.Module):
        """Says "fold" wherever the picture is dark."""

        def forward(self, images, mpp, reference, context):
            logits = torch.full((len(images), TARGET_COUNT, *images.shape[2:]), -10.0)
            logits[:, FOLD] = torch.where(images[:, 0] < 0, 10.0, -10.0)
            return logits

    class Plain:
        def autocast(self):
            import contextlib

            return contextlib.nullcontext()

    canvas = np.full((1024, 1024, 3), 240, np.uint8)
    canvas[600:760, 200:520] = 20
    for widening in (2, 4):
        inner = 1024 // widening
        around = np.full((512, 512, 3), 240, np.uint8)
        edge = (512 - inner) // 2
        around[edge : edge + inner, edge : edge + inner] = cv2.resize(canvas, (inner, inner), interpolation=cv2.INTER_AREA)
        batch = CanvasBatch(
            torch.from_numpy(canvas)[None], torch.zeros((1, 1024, 1024, 2), dtype=torch.int16),
            torch.from_numpy(around)[None], torch.tensor([2.0]), (widening,), torch.full((1, 5, 3), 128), ("P",),
        )
        views = cutViews(batch, [(0, 480, 100), (0, 0, 512)], 512, "cpu")
        context = lookWider(Teller(), batch, views, 512, "cpu", Plain())
        seen = torch.nn.functional.avg_pool2d((views.images[..., 0] < 100).float()[:, None], 4)[:, 0]
        told = (context[:, FOLD] + 1) / 2
        assert (seen[0] - told[0]).abs().mean() < 0.02 and told[1].max() < 0.01


def test_zoomSettingsAreChecked() -> None:
    for wrong in ({"canvasesKept": 4}, {"aimedViews": 1.5}, {"missWeights": {"fold": 1.5}}, {"zooms": (1.0, 2.0)}, {"zooms": (0.5, 8.0, 2.0)}, {"zooms": (0.5, 16.0)}, {"zoomShares": (1.0,)}):
        with pytest.raises(ConfigurationError):
            MultiLabelConfig(**wrong)


def test_tissueThinnedToALaceStillBelongsToTheSection() -> None:
    rng = np.random.default_rng(0)
    overview = np.clip(rng.normal(243, 1.0, (400, 400, 3)), 0, 255).astype(np.uint8)
    overview[100:300, 100:300:12] = 215
    overview[100:300:12, 100:300] = 215
    overview[30:33, 30:33] = 150
    section = sectionOf(overview, 8.0, np.zeros((400, 400), bool))
    assert section[105:295, 105:295].mean() > 0.98
    assert not section[:80].any() and not section[330:].any()


def test_wideViewsOfACanvasShowItsSurroundingsAndTellTheCloserOnes() -> None:
    sizes, told = set(), {}

    def predict(images: torch.Tensor, zoom: float, context: torch.Tensor | None) -> torch.Tensor:
        sizes.add(images.shape[1])
        told[zoom] = context
        # Says "present" where the picture is bright.
        return (images[..., :1].permute(0, 3, 1, 2).float() - 128).expand(-1, TARGET_COUNT, -1, -1) / 20

    image = np.zeros((CANVAS_PX, CANVAS_PX, 3), dtype=np.uint8)
    image[:, : CANVAS_PX // 2] = 255
    around = {8.0: np.full((512, 512, 3), 128, dtype=np.uint8)}
    targets = np.zeros((CANVAS_PX, CANVAS_PX, 2), dtype=np.uint16)
    targets[:2048, :, 0], targets[2048:, :, 1] = bit(FOLD), bit(TEAR)
    canvas = WideCanvas(image, targets, around, np.full((5, 3), 128, np.uint8), "P")
    evidence = canvasEvidence(predict, canvas, (2.0, 4.0, 8.0), 512, 8, "cpu")
    assert sizes == {512} and told[8.0] is None
    present, known = evidence.truth("cpu")
    assert present[FOLD, 100, 100] and not present[FOLD, 900, 100] and not known[TEAR, 900, 100]
    for part in evidence.answers((0, 1, 2), "cpu"):
        assert part.shape == (TARGET_COUNT, 1024, 1024) and part[0, 500, 100] > 5 and part[0, 500, 900] < -5
    # The 4 um view covers the whole canvas and heard from the widest one where it is bright.
    heard = told[4.0][0]
    assert heard[0, 64, 10] > 0.5 and heard[0, 64, 120] < -0.5


def test_aModelGivenMoreInputsFirstAnswersLikeTheOneItContinues(tmp_path: Path) -> None:
    import torch

    from frozenqc.multilabel.context import noContext
    from frozenqc.multilabel.model import FrozenQcNet

    torch.manual_seed(0)
    before = FrozenQcNet("timm-efficientnet-b0", "unet", pretrained=False).eval()
    torch.nn.init.normal_(before.zoom.mix[-1].weight, std=0.05)
    torch.save({"model": before.state_dict()}, tmp_path / "before.pt")
    after = FrozenQcNet(
        "timm-efficientnet-b0", "unet", pretrained=False, slideReference=True, sharedContext=True
    ).eval()
    after.startFrom(tmp_path / "before.pt")
    images, zooms = torch.rand(2, 3, 64, 64), torch.tensor([0.5, 4.0])
    with torch.no_grad():
        expected = before(images, zooms)
        got = after(images, zooms, torch.rand(2, 5, 3), noContext(2, 64, "cpu") + 1.0)
    assert torch.allclose(got, expected, atol=1e-4)


def test_aCutOffMovesAsFarInEveryCombinationOfZooms() -> None:
    assert shifted(0.3, 0.3, 0.15) == pytest.approx(0.15)
    assert shifted(0.5, 0.3, 0.3) == pytest.approx(0.5)
    assert 0.0 < shifted(0.05, 0.3, 0.15) < 0.05
