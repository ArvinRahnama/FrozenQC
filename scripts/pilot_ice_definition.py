"""Pilot P1: does a void-based definition of ice-crystal damage beat a density rule?

Both definitions are scored on tiles graded blind by three independent automated
readings (not pathologists). Parameters are chosen on patients the prior split put
in train or validation; the reported comparison uses only the remaining patients.
"""

from __future__ import annotations

import argparse
import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import spearmanr

from frozenqc.multilabel.voids import VoidParameters, measureVoids
from frozenqc.preprocessing.marker import detectMarker

PRESENCE = 0.05


def scores(judged: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Presence and extent agreement over a set of tiles."""
    a, b = judged > PRESENCE, predicted > PRESENCE
    hit = float((a & b).sum())
    clean = ~a
    return {
        "recall": hit / max(a.sum(), 1),
        "precision": hit / max(b.sum(), 1),
        "specificity": float((clean & ~b).sum()) / max(clean.sum(), 1),
        "f1": 2 * hit / max(a.sum() + b.sum(), 1),
        "spearman": float(spearmanr(judged, predicted).statistic) if np.ptp(predicted) else 0.0,
        "mae": float(np.abs(judged - predicted).mean()),
        "bias": float((predicted - judged).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    manifest = json.loads((args.benchmark / "manifest.json").read_text(encoding="utf-8"))
    stored = json.loads((args.benchmark / "predictions.json").read_text(encoding="utf-8"))
    split = json.loads(args.split.read_text(encoding="utf-8"))
    seen = set(split["train"]) | set(split["validation"])
    tiles = manifest["tiles"]
    patients = np.array([tile["patientId"] for tile in tiles])
    heldOut = np.array([patient not in seen for patient in patients])
    judged = np.array([tile["extents"].get("iceCrystal", 0.0) for tile in tiles])

    images = []
    for tile in tiles:
        bgr = cv2.imread(str(args.benchmark / "tiles" / tile["tileId"]))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        images.append((rgb, detectMarker(rgb, 0.30, 0.20, 0.90)))

    grid = [
        VoidParameters(clearOd=c, minMicrons=m, rimContrast=r, fieldDensity=f, windowMicrons=w)
        for c, m, r, f, w in itertools.product(
            (0.06, 0.10, 0.14), (4.0, 6.0, 8.0), (0.08, 0.15), (0.05, 0.10, 0.18), (45.0, 80.0)
        )
    ]

    def extents(parameters: VoidParameters) -> np.ndarray:
        return np.array(
            [measureVoids(rgb, manifest["mpp"], parameters, ink).field.mean() for rgb, ink in images]
        )

    with ThreadPoolExecutor(14) as pool:
        table = list(pool.map(extents, grid))
    # Chosen on the fitting patients only: agreement on presence, then on extent.
    objective = [
        scores(judged[~heldOut], row[~heldOut])["f1"] - scores(judged[~heldOut], row[~heldOut])["mae"]
        for row in table
    ]
    best = int(np.argmax(objective))
    methods = {
        "density rule": np.array([stored["density rule"][t["tileId"]].get("iceCrystal", 0.0) for t in tiles]),
        "prior network": np.array([stored["best"][t["tileId"]].get("iceCrystal", 0.0) for t in tiles]),
        "void rule": table[best],
    }
    result = {
        "chosen": {k: getattr(grid[best], k) for k in ("clearOd", "minMicrons", "maxMicrons", "rimContrast", "windowMicrons", "fieldDensity")},
        "tiles": {"fit": int((~heldOut).sum()), "heldOut": int(heldOut.sum())},
        "patients": {"fit": len(set(patients[~heldOut])), "heldOut": len(set(patients[heldOut]))},
        "judgedMeanExtent": {"fit": float(judged[~heldOut].mean()), "heldOut": float(judged[heldOut].mean())},
        "fit": {name: scores(judged[~heldOut], row[~heldOut]) for name, row in methods.items()},
        "heldOut": {name: scores(judged[heldOut], row[heldOut]) for name, row in methods.items()},
    }
    # Patient bootstrap of the held-out difference from the density rule.
    rng = np.random.default_rng(0)
    groups = [np.flatnonzero(heldOut & (patients == p)) for p in sorted(set(patients[heldOut]))]
    draws = []
    for _ in range(2000):
        pick = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        a, b = scores(judged[pick], methods["void rule"][pick]), scores(judged[pick], methods["density rule"][pick])
        draws.append([a[k] - b[k] for k in ("f1", "mae", "precision", "recall")])
    low, high = np.nanpercentile(np.array(draws), [2.5, 97.5], axis=0)
    result["voidMinusDensity95CI"] = {
        k: [float(low[i]), float(high[i])] for i, k in enumerate(("f1", "mae", "precision", "recall"))
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result["chosen"]), result["tiles"], result["patients"], result["judgedMeanExtent"])
    for part in ("fit", "heldOut"):
        for name, row in result[part].items():
            print(f"{part:8s}{name:15s}" + "  ".join(f"{k} {v:+.3f}" for k, v in row.items()))
    print("void - density, 95% CI:", result["voidMinusDensity95CI"])


if __name__ == "__main__":
    main()
