"""Scores models on folds measured on whole slides of the validation patients.

Three slides are too few to rank models by, so this uses all validation patients. The
reference is the rule that also supplied the training labels, applied to patients nobody
trained on. It finds straight, isolated folds and leaves other dark areas open, which are
not counted. It ranks models trained on the same labels; it does not say how many of all
folds a model finds.

Folds are read from the views at 2 um/px and wider, so the close view is skipped. One
slide per patient is used, the one with the smallest file, which keeps the check short.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from frozenqc.cli import _segmenter
from frozenqc.config.service import loadConfig
from frozenqc.data.slides import indexSlides
from frozenqc.data.splits import loadSplit
from frozenqc.multilabel.foldmaps import FOLD
from frozenqc.multilabel.taxonomy import CHANNEL_NAMES, bit
from frozenqc.multilabel.train import buildFoldMaps
from frozenqc.wsi.reader import OpenSlideReader

FOLD_CHANNEL = CHANNEL_NAMES.index("fold")
CLOSEST = 2.0


def scores(counts: np.ndarray) -> np.ndarray:
    """Return recall, precision and Dice from hits, marked and measured pixels."""
    hit, marked, measured = np.moveaxis(counts.astype(np.float64), -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.stack([hit / measured, hit / marked, 2 * hit / (marked + measured)], axis=-1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, nargs="+", required=True, help="The first is what the others are compared with.")
    parser.add_argument("--arm", default="validation", choices=("validation", "testInternal", "testExternal"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("outputs/pilots/measured_folds"))
    args = parser.parse_args()
    config = loadConfig()
    store = buildFoldMaps(config)
    patients = loadSplit().patients(args.arm)
    slides = [s for s in indexSlides(config.paths.slideRoots).slides if s.patientId in patients and store.has(s.slideId)]
    size = {slide.slideId: slide.slidePath.stat().st_size for slide in slides}
    smallest = {slide.patientId: slide for slide in sorted(slides, key=lambda s: size[s.slideId], reverse=True)}
    slides = [smallest[patient] for patient in sorted(smallest)][: args.limit or None]
    args.output.mkdir(parents=True, exist_ok=True)
    tables = {}
    for directory in args.models:
        path = args.output / f"{directory.name}_{args.arm}.json"
        rows = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        waiting = [slide for slide in slides if slide.slideId not in rows]
        segmenter = _segmenter(config, directory)[0] if waiting else None

        def score(slide, segmenter=segmenter) -> tuple[str, list[int]]:
            with OpenSlideReader().open(slide.slidePath) as handle:
                maps = segmenter.run(handle, closest=CLOSEST)
            marked = (maps.bits & bit(FOLD_CHANNEL)) != 0
            reference = cv2.resize(store.load(slide.slideId), marked.shape[::-1], interpolation=cv2.INTER_NEAREST)
            known = maps.section & ((reference == FOLD) | (reference == 0))
            measured = reference == FOLD
            return slide.slideId, [int((part & known).sum()) for part in (marked & measured, marked, measured)]

        with ThreadPoolExecutor(1) as pool:
            for slideId, counts in pool.map(score, waiting):
                rows[slideId] = counts
                path.write_text(json.dumps(rows, indent=1), encoding="utf-8")
        tables[directory.name] = np.array([rows[slide.slideId] for slide in slides])
    names = [slide.patientId for slide in slides]
    unique = sorted(set(names))
    member = np.array([[name == patient for name in names] for patient in unique], dtype=np.int64)
    draws = np.random.default_rng(0).multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=2000)
    drawn = {name: scores(draws @ (member @ table)) for name, table in tables.items()}
    first = next(iter(tables))
    withFolds = int(((member @ tables[first])[:, 2] > 0).sum())
    print(f"{len(slides)} slides of {len(unique)} patients, {withFolds} of them with measured folds")
    for name, table in tables.items():
        cells = []
        for index, label in enumerate(("recall", "precision", "Dice")):
            low, high = np.nanpercentile(drawn[name][:, index], [2.5, 97.5])
            cells.append(f"{label} {scores(table.sum(axis=0))[index]:.3f} [{low:.2f},{high:.2f}]")
        if name != first:
            change = drawn[name][:, 2] - drawn[first][:, 2]
            low, high = np.nanpercentile(change, [2.5, 97.5])
            cells.append(f"Dice against the first {np.nanmean(change):+.3f} [{low:+.3f},{high:+.3f}]")
        print(f"{name[-10:]}: " + ", ".join(cells))


if __name__ == "__main__":
    main()
