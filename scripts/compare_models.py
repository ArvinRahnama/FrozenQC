"""Scores models on the same balanced test canvases.

Every canvas shows three artifacts dealt out in turn, so each class occurs with twenty
patients or more. Weights for combining zooms and thresholds are learned for every model
in the same way, and each patient is scored with those learned from the others.

The artifacts are drawn or, for ice and folds, measured. This ranks models; it does not
say how good any of them is on real artifacts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from frozenqc.config.service import loadConfig
from frozenqc.data.splits import loadSplit
from frozenqc.multilabel.fusion import SCORE_MPP, crossValidate, fitFusion
from frozenqc.multilabel.metrics import patientInterval
from frozenqc.multilabel.shapes import removeImplausible
from frozenqc.multilabel.taxonomy import CHANNEL_COUNT, TARGET_COUNT, bit
from frozenqc.multilabel.train import (
    TARGET_NAMES,
    gatherEvidence,
    loadModel,
    metricRecord,
    testCanvases,
)


def shapeEffect(evidence: list, zooms: tuple[float, ...]) -> dict[str, tuple[float, float]]:
    """Return Dice per class before and after dropping implausible findings.

    Weights come from one half of the patients and are applied to the other half.
    """
    patients = sorted({item.patientId for item in evidence})
    counts = np.zeros((2, CHANNEL_COUNT, 3))
    rows = range(len(zooms))
    for held in (set(patients[::2]), set(patients[1::2])):
        fusion = fitFusion([item for item in evidence if item.patientId not in held], zooms, rows)
        limits = torch.from_numpy(fusion.thresholds).cuda().float().view(-1, 1, 1)
        for item in evidence:
            if item.patientId not in held:
                continue
            found = (fusion.combine(item.answers(rows, "cuda")) >= limits).cpu().numpy()
            packed = sum(found[channel].astype(np.uint16) * np.uint16(bit(channel)) for channel in range(TARGET_COUNT))
            present, known = (part.cpu().numpy() for part in item.truth("cuda"))
            for stage, masks in enumerate((packed, removeImplausible(packed, SCORE_MPP))):
                for channel in range(CHANNEL_COUNT):
                    mask = ((masks & bit(channel)) != 0) & known[channel]
                    truth = present[channel] & known[channel]
                    counts[stage, channel] += [(mask & truth).sum(), mask.sum(), truth.sum()]
    dice = 2 * counts[..., 0] / np.maximum(counts[..., 1] + counts[..., 2], 1)
    return {TARGET_NAMES[channel]: tuple(dice[:, channel].tolist()) for channel in range(CHANNEL_COUNT)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/pilots/comparison.json"))
    args = parser.parse_args()
    config = loadConfig()
    settings = config.multilabel
    split = loadSplit()
    results = json.loads(args.output.read_text(encoding="utf-8")) if args.output.is_file() else {}
    canvases = testCanvases(config, split)
    key = canvases.directory.name
    for directory in args.models:
        network, _ = loadModel(directory, "cuda")
        evidence = gatherEvidence(network, canvases, settings.zooms, settings.tileSize, 8, "cuda")
        rows = range(len(settings.zooms))
        accumulator, thresholds = crossValidate(evidence, settings.zooms, rows, TARGET_NAMES)
        record = metricRecord(accumulator, thresholds)
        record["shapes"] = shapeEffect(evidence, settings.zooms)
        record["interval"] = patientInterval(accumulator, thresholds).tolist()
        record["canvases"] = key
        results[directory.name] = record
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=1), encoding="utf-8")
        del network, evidence
        torch.cuda.empty_cache()
    shown = [name for name in results if results[name]["canvases"] == key]
    print("canvases", key)
    for name in shown:
        before, after = np.mean(list(results[name]["shapes"].values()), axis=0)
        print(
            f"{name}: mean Dice {results[name]['macroDice']:.3f}, AP {results[name]['macroAp']:.3f}; "
            f"scored on halves, shape rules change it from {before:.3f} to {after:.3f}"
        )
    print(f"{'':14s}patients " + " ".join(f"{name[-10:]:>24s}" for name in shown))
    for channel, name in enumerate(TARGET_NAMES):
        classes = [results[model]["classes"][channel] for model in shown]
        cells = " ".join(f"{c['dice']:8.3f} [{c['diceLow']:.2f},{c['diceHigh']:.2f}]" for c in classes)
        print(f"{name:14s}{classes[0]['patients']:8d} {cells}")


if __name__ == "__main__":
    main()
