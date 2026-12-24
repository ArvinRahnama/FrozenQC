"""Setting a class's cut-off on real tissue instead of drawn artifacts.

Purpose:
    A model answers with probabilities, and a cut-off turns them into a mask. Cut-offs
    learned on canvases with drawn folds were wrong for real ones: a network that ranked
    real folds as well as another found 41% of them where the other found 74%, only
    because its cut-off was too high for them.

    Folds can be measured on real slides, so their cut-off is set there, on the patients
    of the validation arm. Results have to be reported on other patients.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from frozenqc.config.models import AppConfig
from frozenqc.data.slides import SlideRecord, indexSlides
from frozenqc.data.splits import loadSplit
from frozenqc.multilabel.foldmaps import FOLD
from frozenqc.multilabel.infer import SlideSegmenter
from frozenqc.multilabel.metrics import BINS, averagePrecision, bestThresholds
from frozenqc.multilabel.taxonomy import CHANNEL_NAMES
from frozenqc.multilabel.train import buildFoldMaps, buildInkMaps, loadModel
from frozenqc.wsi.reader import OpenSlideReader

_CLOSEST = 2.0
# Probability maps of larger slides take too much memory; in map pixels of 8 um.
_LARGEST_MAP = 2_800_000
_CHANNEL = CHANNEL_NAMES.index("fold")


def smallestSlides(config: AppConfig, arm: str) -> list[SlideRecord]:
    """Return one measured slide of moderate size for each patient of an arm."""
    folds, ink = buildFoldMaps(config), buildInkMaps(config)
    patients = loadSplit().patients(arm)
    chosen: dict[str, tuple[int, SlideRecord]] = {}
    for slide in indexSlides(config.paths.slideRoots).slides:
        if slide.patientId not in patients or not (folds.has(slide.slideId) and ink.has(slide.slideId)):
            continue
        size = folds.load(slide.slideId).size
        if size <= _LARGEST_MAP and size < chosen.get(slide.patientId, (size + 1,))[0]:
            chosen[slide.patientId] = (size, slide)
    return [chosen[patient][1] for patient in sorted(chosen)]


def foldHistograms(config: AppConfig, segmenter: SlideSegmenter, slides: list[SlideRecord]) -> np.ndarray:
    """Return fold probabilities of measured folds and of other tissue, per slide.

    Returns:
        A ``(slides, 2, BINS)`` array of pixel counts. Tissue on or near ink, and dark
        patches the measurement is unsure about, are left out.
    """
    folds, ink = buildFoldMaps(config), buildInkMaps(config)
    result = np.zeros((len(slides), 2, BINS))
    for row, slide in enumerate(slides):
        with OpenSlideReader().open(slide.slidePath) as handle:
            maps = segmenter.run(handle, closest=_CLOSEST)
        bins = np.minimum(maps.probabilities[_CHANNEL].astype(np.int32) * BINS // 255, BINS - 1)
        measured, dyed = (
            cv2.resize(store.load(slide.slideId), bins.shape[::-1], interpolation=cv2.INTER_NEAREST)
            for store in (folds, ink)
        )
        usable = maps.section & (dyed == 0)
        for truth, value in ((0, 0), (1, FOLD)):
            result[row, truth] = np.bincount(bins[usable & (measured == value)], minlength=BINS)
    return result


def shifted(threshold: float, old: float, new: float) -> float:
    """Move a cut-off as far, in logits, as another one moved from ``old`` to ``new``."""
    def logit(value: float) -> float:
        value = min(max(value, 0.005), 0.995)
        return float(np.log(value / (1.0 - value)))

    return float(1.0 / (1.0 + np.exp(-(logit(threshold) + logit(new) - logit(old)))))


def tuneFoldCut(config: AppConfig, directory: Path, device: str) -> dict[str, Any]:
    """Set a finished model's cut-off for folds on real ones and write it to its record.

    The cut-offs learned on drawn folds are kept in the record, and tuning again starts
    from those.
    """
    path = directory / "model.json"
    network, record = loadModel(directory, device)
    drawn = record.get("drawnFoldCuts") or {
        key: fusion["thresholds"][_CHANNEL] for key, fusion in record["fusions"].items()
    }
    settings = dataclasses.replace(config.multilabel, writeProbabilities=True)
    segmenter = SlideSegmenter(network, record, settings, config.tissue, device)
    slides = smallestSlides(config, "validation")
    total = foldHistograms(config, segmenter, slides).sum(axis=0)
    used = ",".join(f"{zoom:g}" for zoom in segmenter.zoomsFrom(_CLOSEST))
    new = float(bestThresholds(total[None])[0])
    for key, fusion in record["fusions"].items():
        fusion["thresholds"][_CHANNEL] = round(shifted(drawn[key], drawn[used], new), 5)
    record["drawnFoldCuts"] = drawn
    record["foldCut"] = {
        "patients": len(slides), "before": drawn[used], "after": new, "averagePrecision": averagePrecision(total),
        "note": "Set on folds measured on validation patients. Report results on others.",
    }
    path.write_text(json.dumps(record, indent=1), encoding="utf-8")
    return record["foldCut"]
