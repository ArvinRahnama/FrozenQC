"""Slide inference: geometry, stitching, separate masks and coordinates."""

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
from frozenqc.multilabel.infer import SlideSegmenter, removeSmallRegions, tileOrigins
from frozenqc.multilabel.model import FrozenQcNet
from frozenqc.multilabel.report import writeSlide
from frozenqc.multilabel.taxonomy import CHANNEL_NAMES, ICE_CHANNEL, TARGET_COUNT, VOID_CHANNEL, bit
from frozenqc.wsi.models import SlideMetadata

FOLD, FOCUS = CHANNEL_NAMES.index("fold"), CHANNEL_NAMES.index("outOfFocus")


class FakeSlide:
    """An in-memory slide with a tissue rectangle and two coloured, overlapping patches."""

    def __init__(self, mpp: float, width: int = 2300, height: int = 1700) -> None:
        self.image = np.full((height, width, 3), 245, dtype=np.uint8)
        self.image[200:1500, 300:2000] = (200, 120, 170)
        self.image[500:1000, 700:1300, 0] = 90
        self.image[700:1300, 1000:1700, 1] = 30
        self.metadata = SlideMetadata("test", 20.0, mpp, mpp, 1, ((width, height),), (1.0,))

    def readRegion(self, location, level, size) -> np.ndarray:
        x, y = location
        tile = np.full((size[1], size[0], 3), 255, dtype=np.uint8)
        part = self.image[max(y, 0) : y + size[1], max(x, 0) : x + size[0]]
        tile[: part.shape[0], : part.shape[1]] = part
        return tile


class ColourNet(torch.nn.Module):
    """Calls low red a fold and low green out of focus, independently."""

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        logits = torch.full((images.shape[0], TARGET_COUNT, *images.shape[2:]), -12.0)
        logits[:, FOLD] = torch.where(images[:, 0] < -0.3, 12.0, -12.0)
        logits[:, FOCUS] = torch.where(images[:, 1] < -1.0, 12.0, -12.0)
        return logits


def segmenter(**changes) -> SlideSegmenter:
    settings = MultiLabelConfig(batchSizeInference=4, readWorkers=2, outputMpp=1.0, **changes)
    record = {"settings": {"tileSize": 512, "mpp": 0.5}, "thresholds": [0.5] * TARGET_COUNT, "temperatures": [1.0] * TARGET_COUNT}
    tissue = loadConfig(Path("configs/default.yaml"), None).tissue
    return SlideSegmenter(ColourNet(), record, settings, tissue, "cpu")


@pytest.mark.parametrize("mpp", [0.5, 0.2525])
def test_masksLandWhereTheArtifactsAreAndStaySeparate(mpp: float) -> None:
    slide = FakeSlide(mpp)
    maps = segmenter().run(slide)
    scale = maps.grid.scale
    assert maps.grid.mpp == pytest.approx(1.0, rel=0.01)
    fold, focus = (maps.bits & bit(FOLD)) != 0, (maps.bits & bit(FOCUS)) != 0
    for mask, (left, top, right, bottom) in ((fold, (700, 500, 1300, 1000)), (focus, (1000, 700, 1700, 1300))):
        ys, xs = np.nonzero(mask)
        assert np.allclose([xs.min() * scale, ys.min() * scale, (xs.max() + 1) * scale, (ys.max() + 1) * scale],
                           [left, top, right, bottom], atol=2.5 * scale)
    both = fold & focus
    assert both.sum() * scale**2 == pytest.approx(300 * 300, rel=0.05)


def test_stitchingLeavesNoSeams() -> None:
    fold = (segmenter().run(FakeSlide(0.5)).bits & bit(FOLD)) != 0
    ys, xs = np.nonzero(fold)
    assert fold[ys.min() + 2 : ys.max() - 1, xs.min() + 2 : xs.max() - 1].all()


def test_coarseSlidesAreRefused() -> None:
    with pytest.raises(InvalidSlideError):
        segmenter().run(FakeSlide(2.0))


def test_tilesCoverEverythingAndEndAtTheEdge() -> None:
    for extent in (100, 256, 257, 1000):
        starts = tileOrigins(extent, 256, 192)
        covered = np.zeros(max(extent, 256), bool)
        for start in starts:
            covered[start : start + 256] = True
        assert covered.all() and max(starts[-1] + 256, extent) == max(extent, 256)


def test_smallRegionsGoButVoidsStay() -> None:
    bits = np.zeros((50, 50), dtype=np.uint16)
    bits[2:4, 2:4] = bit(FOLD) | bit(VOID_CHANNEL)
    bits[20:40, 20:40] = bit(FOLD)
    cleaned = removeSmallRegions(bits, 100)
    assert cleaned[2, 2] == bit(VOID_CHANNEL) and cleaned[30, 30] == bit(FOLD)


def test_outputsAreOneMaskPerClassWithSlideCoordinates(tmp_path: Path) -> None:
    slide = FakeSlide(0.5)
    maps = segmenter().run(slide)
    summary = writeSlide(tmp_path, "S", maps, slide.image, 0.9, "test")
    names = {path.stem for path in (tmp_path / "masks").glob("*.png")}
    assert names == {"fold", "outOfFocus", "section"}
    mask = cv2.imread(str(tmp_path / "masks" / "fold.png"), cv2.IMREAD_GRAYSCALE)
    assert mask.shape == (maps.grid.height, maps.grid.width) and set(np.unique(mask)) == {0, 255}
    assert summary["overlapFraction"] > 0.02
    features = json.loads((tmp_path / "regions.geojson").read_text())["features"]
    fold = next(f for f in features if f["properties"]["classification"]["name"] == "Tissue fold")
    points = np.array(fold["geometry"]["coordinates"][0])
    assert np.allclose([*points.min(0), *points.max(0)], [700, 500, 1300, 1000], atol=10)


def network(**changes) -> FrozenQcNet:
    return FrozenQcNet("timm-efficientnet-b0", "unet", 0.5, pretrained=False, **changes).eval()


def test_iceFollowsVoidsButVoidsDoNotFollowIce() -> None:
    model = network()
    torch.nn.init.normal_(model.coupling.mix[-1].weight, std=1.0)
    logits = model(torch.randn(1, 3, 128, 128))
    logits[:, ICE_CHANNEL].sum().backward()
    assert model.coupling.mix[-1].weight.grad.abs().sum() > 0
    assert not model.voidHead.weight.grad.any()


def test_theNetworkRunsWithEachPartSwitchedOff() -> None:
    for changes in ({}, {"voidCoupling": False}, {"voidHead": False, "voidCoupling": False}):
        assert network(**changes)(torch.zeros(1, 3, 64, 64)).shape == (1, TARGET_COUNT, 64, 64)
    with pytest.raises(ConfigurationError):
        network(voidHead=False)


def test_tissueThinnedToALaceStillBelongsToTheSection() -> None:
    from frozenqc.multilabel.infer import sectionOf

    rng = np.random.default_rng(0)
    overview = np.clip(rng.normal(243, 1.0, (400, 400, 3)), 0, 255).astype(np.uint8)
    overview[100:300, 100:300:12] = 215
    overview[100:300:12, 100:300] = 215
    overview[30:33, 30:33] = 150
    section = sectionOf(overview, 8.0, np.zeros((400, 400), bool))
    assert section[105:295, 105:295].mean() > 0.98
    assert not section[:80].any() and not section[330:].any()
