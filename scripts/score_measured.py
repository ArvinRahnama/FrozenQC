"""Scores models on folds and ink measured on whole slides.

Folds and coloured ink can be measured on real slides by simple rules. Those rules also
supply training labels; here they are applied to patients no network trained on. The rule for
folds finds straight, isolated ones, the rule for ink only vivid green and blue. Whatever
they call doubtful is not counted. This ranks models trained on the same labels, and it
shows mistakes that drawn artifacts cannot show, such as ink taken for a fold. It does
not say how many of all folds a model finds.

Cut-offs may have been set on the validation patients, so results to report come from
``--arm testInternal``. Its slides are measured here when needed and are used for
nothing else.

The close view is skipped. One slide per patient is used, the one with the smallest
file, which keeps the check short.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from frozenqc.cli import _segmenter
from frozenqc.config.service import loadConfig
from frozenqc.data.slides import indexSlides
from frozenqc.data.splits import loadSplit
from frozenqc.multilabel.foldmaps import FOLD, FoldParameters, measureSlideFolds
from frozenqc.multilabel.inkmaps import INK, InkParameters, measureSlideInk
from frozenqc.multilabel.taxonomy import CHANNEL_NAMES, bit
from frozenqc.multilabel.train import buildFoldMaps, buildInkMaps
from frozenqc.wsi.magnification import nativeMppOf
from frozenqc.wsi.reader import OpenSlideReader

FOLD_BIT, DYE_BIT = (bit(CHANNEL_NAMES.index(name)) for name in ("fold", "markingDye"))
CLOSEST = 2.0
MEASURES = ("recall", "precision", "Dice")


def scores(counts: np.ndarray) -> np.ndarray:
    """Return recall, precision and Dice from hits, marked and measured pixels."""
    hit, marked, measured = np.moveaxis(counts.astype(np.float64), -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.stack([hit / measured, hit / marked, 2 * hit / (marked + measured)], axis=-1)


def count(marked: np.ndarray, reference: np.ndarray, value: int, section: np.ndarray | None) -> list[int]:
    """Return hits, marked and measured pixels where the measurement is sure."""
    measured = reference == value
    known = measured | (reference == 0)
    if section is not None:
        known &= section
    return [int((part & known).sum()) for part in (marked & measured, marked, measured)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, nargs="+", required=True, help="The others are compared with the first.")
    parser.add_argument("--arm", default="validation", choices=("validation", "testInternal", "testExternal"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("outputs/pilots/measured"))
    args = parser.parse_args()
    config = loadConfig()
    folds, ink = buildFoldMaps(config), buildInkMaps(config)
    patients = loadSplit().patients(args.arm)
    slides = [s for s in indexSlides(config.paths.slideRoots).slides if s.patientId in patients]
    size = {slide.slideId: slide.slidePath.stat().st_size for slide in slides}
    smallest = {slide.patientId: slide for slide in sorted(slides, key=lambda s: size[s.slideId], reverse=True)}
    slides = [smallest[patient] for patient in sorted(smallest)][: args.limit or None]
    for slide in slides:
        if not (folds.has(slide.slideId) and ink.has(slide.slideId)):
            with OpenSlideReader().open(slide.slidePath) as handle:
                native = nativeMppOf(handle.metadata)[0]
                folds.write(slide.slideId, measureSlideFolds(handle, native, FoldParameters()))
                ink.write(slide.slideId, measureSlideInk(handle, native, InkParameters()))
    args.output.mkdir(parents=True, exist_ok=True)
    tables = {}
    for directory in args.models:
        record = json.loads((directory / "model.json").read_text(encoding="utf-8"))
        cut = record.get("foldCut", {}).get("after")
        path = args.output / f"{directory.name}_{args.arm}{'' if cut is None else f'_cut{cut:.2f}'}.json"
        rows = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        waiting = [slide for slide in slides if slide.slideId not in rows]
        segmenter = _segmenter(config, directory)[0] if waiting else None
        for slide in waiting:
            with OpenSlideReader().open(slide.slidePath) as handle:
                maps = segmenter.run(handle, closest=CLOSEST)
            shape = maps.bits.shape[::-1]
            fold, dye = ((maps.bits & part) != 0 for part in (FOLD_BIT, DYE_BIT))
            foldMap, inkMap = (
                cv2.resize(store.load(slide.slideId), shape, interpolation=cv2.INTER_NEAREST) for store in (folds, ink)
            )
            rows[slide.slideId] = {
                "fold": count(fold, foldMap, FOLD, maps.section),
                "ink": count(dye, inkMap, INK, None),
                "foldOnInk": [int((fold & (inkMap == INK)).sum()), int(fold.sum()), int((inkMap == INK).sum())],
            }
            path.write_text(json.dumps(rows, indent=1), encoding="utf-8")
        tables[directory.name] = [rows[slide.slideId] for slide in slides]
    first = next(iter(tables))
    clear = np.array([row["ink"][2] == 0 for row in tables[first]])
    groups = (("fold", "", clear | True), ("fold", " where there is no ink", clear), ("ink", "", clear | True))
    for kind, where, chosen in groups:
        counts = {name: np.array([row[kind] for row in table])[chosen] for name, table in tables.items()}
        number = int(chosen.sum())
        if not number:
            continue
        draws = np.random.default_rng(0).multinomial(number, np.full(number, 1 / number), size=2000)
        print(f"{kind}{where}: {number} patients, {int((counts[first][:, 2] > 0).sum())} of them with any")
        drawn = {name: scores(draws @ table) for name, table in counts.items()}
        for name, table in counts.items():
            cells = []
            for index, label in enumerate(MEASURES):
                low, high = np.nanpercentile(drawn[name][:, index], [2.5, 97.5])
                cells.append(f"{label} {scores(table.sum(axis=0))[index]:.3f} [{low:.2f},{high:.2f}]")
            if name != first:
                change = drawn[name][:, 2] - drawn[first][:, 2]
                low, high = np.nanpercentile(change, [2.5, 97.5])
                cells.append(f"Dice against the first {np.nanmean(change):+.3f} [{low:+.3f},{high:+.3f}]")
            print(f"  {name[-10:]}: " + ", ".join(cells))
    for name, table in tables.items():
        onInk, marked, covered = np.array([row["foldOnInk"] for row in table]).sum(axis=0)
        print(f"  {name[-10:]}: {onInk / max(marked, 1):.0%} of its folds lie on ink, {onInk / max(covered, 1):.0%} of the ink is called fold")


if __name__ == "__main__":
    main()
