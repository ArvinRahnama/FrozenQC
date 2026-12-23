"""Tests for exporting the frozen-section artifact model as a portable bundle.

The invariants here are about a model artifact that outlives the run that made
it. A bundle is copied around, loaded months later, and fed patches by code that
never saw the training configuration -- so what has to be protected is that it
carries enough to be used correctly, refuses to be used incorrectly, and cannot
quietly serve stale vectors from a cache.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from frozenqc.artifactseg.constants import CLASS_COUNT, CLASS_NAMES
from frozenqc.artifactseg.export import (
    DEFAULT_POOL_STAGES,
    EXPORT_FORMAT,
    METADATA_FILENAME,
    WEIGHTS_FILENAME,
    ExportRequest,
    bundlePath,
    exportModel,
    listBundles,
    loadExportedModel,
    poolEncoderFeatures,
    readBundle,
)
from frozenqc.core.exceptions import ResearchPlatformError

_TILE = 128
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def _request(name: str = "unet-effnetb0", architecture: str = "unet-effnetb0") -> ExportRequest:
    """Return an export descriptor over a small tile, to keep the tests quick."""
    return ExportRequest(
        name=name,
        architecture=architecture,
        tileSize=_TILE,
        trainingMpp=0.5,
        screenMpp=2.0,
        candidateMpp=1.0,
        overlap=0.25,
    )


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write a training-shaped checkpoint once, and reuse it across the module."""
    from frozenqc.artifactseg.architectures import buildModel

    model = buildModel("unet-effnetb0", classes=CLASS_COUNT, pretrained=False)
    path = tmp_path_factory.mktemp("run") / "best.pt"
    torch.save(
        {
            "experimentId": "unet-effnetb0_deadbeef1234",
            "epoch": 3,
            "best": 0.71,
            "bestEpoch": 2,
            "model": model.state_dict(),
            # Everything below is resume state, and must not survive the export.
            "optimizer": {"state": {}, "param_groups": [{"lr": 2e-4}]},
            "scheduler": {"step": 3},
            "amp": {"scale": 65536.0},
            "history": [
                {"epoch": 0, "trainLoss": 2.0, "macroDice": 0.40, "perClassDice": {"tissue": 0.5}},
                {"epoch": 2, "trainLoss": 1.0, "macroDice": 0.71, "perClassDice": {"tissue": 0.9}},
                {"epoch": 1, "trainLoss": 1.5, "macroDice": 0.60, "perClassDice": {"tissue": 0.7}},
            ],
        },
        path,
    )
    return path


@pytest.fixture(scope="module")
def bundleDir(checkpoint: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Export the checkpoint once into a cache-shaped directory."""
    cache = tmp_path_factory.mktemp("cache")
    destination = bundlePath(cache, "unet-effnetb0")
    exportModel(checkpoint, destination, _request(), _MEAN, _STD, {"dataset": {"trainTiles": 12}})
    return destination


def test_exportWritesWeightsAndMetadata(bundleDir: Path) -> None:
    assert (bundleDir / WEIGHTS_FILENAME).is_file()
    assert (bundleDir / METADATA_FILENAME).is_file()


def test_exportDropsResumeState(bundleDir: Path) -> None:
    # A bundle is for loading, not resuming. Optimiser and scaler state would
    # multiply its size for something no consumer of it can use.
    payload = torch.load(bundleDir / WEIGHTS_FILENAME, map_location="cpu", weights_only=False)
    assert set(payload) == {"format", "architecture", "classes", "model"}


def test_exportRecordsTheGeometryTheModelWasFittedAt(bundleDir: Path) -> None:
    # The protocol hands a model pixels with no scale attached, so if the bundle
    # does not carry the geometry there is nothing anywhere that does.
    bundle = readBundle(bundleDir)
    assert bundle.tileSize == _TILE
    assert bundle.trainingMpp == 0.5
    assert bundle.mean == _MEAN
    assert bundle.std == _STD
    assert bundle.classNames == tuple(CLASS_NAMES)


def test_exportTakesTheBestEpochNotTheLast(bundleDir: Path) -> None:
    # The history is deliberately out of order in the fixture: selection must be
    # by score, not by position, or a run that ended badly exports its worst.
    bundle = readBundle(bundleDir)
    assert bundle.bestEpoch == 2
    assert bundle.bestMacroDice == pytest.approx(0.71)


def test_syntheticSupervisionTravelsWithTheWeights(bundleDir: Path) -> None:
    # The one claim that must never be separable from the model: this score was
    # earned on simulated damage.
    #
    # Asserted as properties rather than as one fixed sentence. The caveat was
    # rewritten once already -- it used to end "no such measurement exists until
    # annotated slides do", which became false the day the benchmark existed --
    # and a test pinned to the old wording would have failed for the wrong
    # reason while saying nothing about whether the replacement was honest.
    bundle = readBundle(bundleDir)
    assert bundle.supervision == "synthetic"
    assert bundle.annotatedTiles == 0

    caveat = bundle.caveat
    assert "NOT accuracy on real artifacts" in caveat, (
        "the bundle no longer disclaims its own Dice as real-artifact accuracy"
    )
    assert "SIMULATED DAMAGE" in caveat
    # And it must say where a real measurement can be had, because a disclaimer
    # that leaves the reader with nothing invites them to use the Dice anyway.
    assert "artifactseg benchmark" in caveat
    assert "HELD-OUT" in caveat, (
        "the caveat points at the benchmark without pointing at the row that is "
        "not contaminated by the training split"
    )
    assert "not clinical accuracy" in caveat


def test_loadedBundleSegmentsIntoTheFullVocabulary(bundleDir: Path) -> None:
    model, bundle = loadExportedModel(bundleDir, "cpu")
    with torch.inference_mode():
        logits = model(torch.zeros(1, 3, _TILE, _TILE))
    assert logits.shape == (1, CLASS_COUNT, _TILE, _TILE)
    assert bundle.classCount == CLASS_COUNT


def test_embeddingWidthIsMeasuredNotDeclared(bundleDir: Path) -> None:
    # The recorded width has to be what the encoder actually produces. If it is
    # taken from a table it will one day disagree, and the disagreement surfaces
    # as a cache full of vectors that fail validation slide by slide.
    model, bundle = loadExportedModel(bundleDir, "cpu")
    with torch.inference_mode():
        stages = model.encoder(torch.zeros(2, 3, _TILE, _TILE))
        pooled = poolEncoderFeatures(stages, bundle.poolStages)
    assert pooled.shape == (2, bundle.embeddingDim)
    assert bundle.embeddingDim == sum(bundle.stageChannels)


def test_weightsVersionTracksTheWeightsNotTheName(checkpoint: Path, tmp_path: Path) -> None:
    # Re-exporting a better model under the same name must invalidate vectors the
    # old one produced. Only the content can decide that, so the identifier is
    # derived from the content.
    first = exportModel(checkpoint, tmp_path / "a", _request(), _MEAN, _STD)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    key = next(iter(payload["model"]))
    payload["model"][key] = payload["model"][key] + 1.0
    moved = tmp_path / "moved.pt"
    torch.save(payload, moved)
    second = exportModel(moved, tmp_path / "b", _request(), _MEAN, _STD)
    assert first.weightsVersion != second.weightsVersion
    assert first.name == second.name


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_weightsThatDoNotFitTheArchitectureAreRefused(checkpoint: Path, tmp_path: Path) -> None:
    # Loading a state dictionary loosely into the wrong network produces a model
    # that runs and is wrong. Exporting one would propagate that to every
    # consumer, so the mismatch is refused at the point it is detectable.
    with pytest.raises(ResearchPlatformError, match="do not fit architecture"):
        exportModel(
            checkpoint,
            tmp_path / "wrong",
            _request(architecture="unet-effnetb3"),
            _MEAN,
            _STD,
        )


def test_anUnknownBundleFormatIsRefusedRatherThanGuessed(bundleDir: Path, tmp_path: Path) -> None:
    record = json.loads((bundleDir / METADATA_FILENAME).read_text(encoding="utf-8"))
    record["format"] = EXPORT_FORMAT + 1
    future = tmp_path / "future"
    future.mkdir()
    (future / METADATA_FILENAME).write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ResearchPlatformError, match="format"):
        readBundle(future)


def test_aMissingBundleSaysHowToMakeOne(tmp_path: Path) -> None:
    with pytest.raises(ResearchPlatformError, match="artifactseg export"):
        readBundle(tmp_path / "absent")


def test_listingSkipsACorruptBundleRatherThanHidingTheRest(bundleDir: Path, tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    good = bundlePath(cache, "good")
    good.mkdir(parents=True)
    for name in (WEIGHTS_FILENAME, METADATA_FILENAME):
        (good / name).write_bytes((bundleDir / name).read_bytes())
    broken = bundlePath(cache, "broken")
    broken.mkdir(parents=True)
    (broken / METADATA_FILENAME).write_text("{not json", encoding="utf-8")
    assert [bundle.name for bundle in listBundles(cache)] == ["unet-effnetb0"]


def test_poolingRefusesAStageThatDoesNotExist(bundleDir: Path) -> None:
    model, _ = loadExportedModel(bundleDir, "cpu")
    with torch.inference_mode():
        stages = model.encoder(torch.zeros(1, 3, _TILE, _TILE))
    with pytest.raises(ResearchPlatformError, match="does not exist"):
        poolEncoderFeatures(stages, (len(stages) + 2,))


def test_defaultPoolStagesAreTheDeepThree() -> None:
    # Not arbitrary: the shallow stages are close to raw colour, which stain
    # jitter deliberately perturbs, so pooling them would encode the augmentation
    # rather than the tissue.
    assert DEFAULT_POOL_STAGES == (3, 4, 5)


def test_metricsDescribeTheSavedWeightsNotTheLaggingHistory(
    checkpoint: Path, tmp_path: Path
) -> None:
    # `best.pt` is written from inside the branch that decided this epoch is the
    # best, BEFORE that epoch's record is appended, so the history it carries
    # stops one epoch short of the weights beside it. Taking the maximum over
    # that history labels the new weights with the previous best -- observed once
    # as a bundle reporting 0.9276/epoch 34 for epoch 36's 0.9284 weights.
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    payload["best"] = 0.93
    payload["bestEpoch"] = 9
    payload["history"] = [
        {"epoch": 7, "trainLoss": 1.0, "macroDice": 0.90, "perClassDice": {"tissue": 0.9}},
        {"epoch": 8, "trainLoss": 0.9, "macroDice": 0.91, "perClassDice": {"tissue": 0.91}},
    ]
    lagging = tmp_path / "lagging.pt"
    torch.save(payload, lagging)
    bundle = exportModel(lagging, tmp_path / "out", _request(), _MEAN, _STD)
    assert bundle.bestEpoch == 9
    assert bundle.bestMacroDice == pytest.approx(0.93)


def test_perClassComesFromTheRunRecordWhenTheCheckpointLags(
    checkpoint: Path, tmp_path: Path
) -> None:
    # The run record holds the complete history, so it can supply the per-class
    # detail for an epoch the checkpoint's own history never reached.
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    payload["best"] = 0.93
    payload["bestEpoch"] = 9
    payload["history"] = [{"epoch": 8, "trainLoss": 0.9, "macroDice": 0.91, "perClassDice": {}}]
    lagging = tmp_path / "lagging.pt"
    torch.save(payload, lagging)
    runRecord = {
        "history": [
            {"epoch": 8, "macroDice": 0.91, "perClassDice": {"tissue": 0.91}},
            {"epoch": 9, "macroDice": 0.93, "perClassDice": {"tissue": 0.95, "fold": 0.88}},
        ]
    }
    bundle = exportModel(lagging, tmp_path / "out", _request(), _MEAN, _STD, runRecord)
    assert bundle.perClassDice == {"tissue": 0.95, "fold": 0.88}


def test_perClassIsAbsentRatherThanBorrowedFromAnotherEpoch(
    checkpoint: Path, tmp_path: Path
) -> None:
    # Numbers attributed to the wrong epoch are worse than no numbers.
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    payload["best"] = 0.93
    payload["bestEpoch"] = 9
    payload["history"] = [{"epoch": 8, "macroDice": 0.91, "perClassDice": {"tissue": 0.91}}]
    lagging = tmp_path / "lagging.pt"
    torch.save(payload, lagging)
    bundle = exportModel(lagging, tmp_path / "out", _request(), _MEAN, _STD)
    assert bundle.perClassDice == {}


def test_exportedWeightsAreTheCheckpointsWeightsExactly(checkpoint: Path, tmp_path: Path) -> None:
    # The bundle is measured before it is written: _stageChannels pushes a zero
    # tensor through the encoder to read its stage widths. With the model left in
    # train mode -- which is how buildModel returns it, and which
    # torch.inference_mode does not change -- every BatchNorm on that path folds
    # the statistics of that zero batch into its running buffers before the state
    # dict is saved. The bundle shipped on 2026-09-01 carried exactly that: 243
    # learned parameters identical, 144 encoder buffers not, num_batches_tracked
    # reading 35114 against the checkpoint's 35113.
    before = torch.load(checkpoint, map_location="cpu", weights_only=False)["model"]

    bundle = exportModel(checkpoint, tmp_path / "bundle", _request(), _MEAN, _STD)
    saved = torch.load(bundle.weightsPath, map_location="cpu", weights_only=False)["model"]

    assert set(saved) == set(before)
    drifted = [key for key in before if not torch.equal(saved[key], before[key].to(torch.float32))]
    assert not drifted, f"export mutated {len(drifted)} tensor(s): {drifted[:4]}"


def test_exportLeavesBatchNormCountersUntouched(checkpoint: Path, tmp_path: Path) -> None:
    # The counter is the cheapest witness that a forward pass ran in train mode,
    # and it is the one that made the corruption findable at all.
    before = torch.load(checkpoint, map_location="cpu", weights_only=False)["model"]
    counters = {k: int(v) for k, v in before.items() if "num_batches_tracked" in k}
    assert counters, "fixture carries no BatchNorm counters, so this proves nothing"

    bundle = exportModel(checkpoint, tmp_path / "bundle", _request(), _MEAN, _STD)
    saved = torch.load(bundle.weightsPath, map_location="cpu", weights_only=False)["model"]

    assert {key: int(saved[key]) for key in counters} == counters
