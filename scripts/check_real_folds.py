"""Pilot P3: does a model find real folds?

Compares a model's fold mask with GrandQC's on chosen slides. GrandQC was trained on
real folds in FFPE tissue. It is a second opinion here, not the truth: on frozen tissue
it also marks tile-shaped blocks that are no folds. The picture written beside the
numbers is what decides.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from frozenqc.artifact import constants
from frozenqc.artifact.grandqc import GrandQcDetector
from frozenqc.artifact.reader import readSlideAtMpp
from frozenqc.cli import _segmenter
from frozenqc.config.service import loadConfig
from frozenqc.data.slides import indexSlides
from frozenqc.multilabel.taxonomy import CHANNEL_NAMES, bit
from frozenqc.wsi.reader import OpenSlideReader

SLIDES = ("TCGA-76-6285-01A-01-BS1", "TCGA-15-1446-01A-01-BS1", "TCGA-26-6174-01A-01-BS1")
FOLD = CHANNEL_NAMES.index("fold")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--slides", nargs="+", default=SLIDES)
    parser.add_argument("--output", type=Path, default=Path("outputs/pilots/real_folds"))
    args = parser.parse_args()
    config = loadConfig(overrides=["multilabel.writeProbabilities=true"])
    index = indexSlides(config.paths.slideRoots).bySlideId()
    segmenter, _ = _segmenter(config, args.model)
    grandqc = GrandQcDetector(config.paths.cacheDir, "cuda", 4, True)
    args.output.mkdir(parents=True, exist_ok=True)

    def read(slideId: str) -> tuple[np.ndarray, np.ndarray]:
        with OpenSlideReader().open(index[slideId].slidePath) as handle:
            return readSlideAtMpp(handle, grandqc.inputMpp, 6)[0], readSlideAtMpp(handle, 8.0, 2)[0]

    # GrandQC's maps do not change, so they are kept between runs.
    kept = {slideId: args.output / f"{slideId}_grandqc.png" for slideId in args.slides}
    with ThreadPoolExecutor(3) as pool:
        missing = [slideId for slideId, path in kept.items() if not path.is_file()]
        for slideId, (image, overview) in zip(missing, pool.map(read, missing), strict=True):
            fold = grandqc.segment(image) == constants.CLASS_FOLD
            cv2.imwrite(str(kept[slideId]), fold.astype(np.uint8) * 255)
            cv2.imwrite(str(args.output / f"{slideId}_overview.jpg"), overview[..., ::-1])
    results = {}
    rows = []
    for slideId in args.slides:
        with OpenSlideReader().open(index[slideId].slidePath) as handle:
            maps = segmenter.run(handle)
        ours = (maps.bits & bit(FOLD)) != 0
        probability = maps.probabilities[FOLD].astype(np.float32) / 255
        reference = cv2.imread(str(kept[slideId]), cv2.IMREAD_GRAYSCALE)
        theirs = cv2.resize(reference, ours.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        theirs &= maps.section
        results[slideId] = {
            "grandqcShare": float(theirs.sum() / maps.section.sum()),
            "oursShare": float((ours & maps.section).sum() / maps.section.sum()),
            "grandqcFoldsFound": float(ours[theirs].mean()) if theirs.any() else None,
            "oursInsideGrandqc": float(theirs[ours].mean()) if ours.any() else None,
            "meanProbabilityInside": float(probability[theirs].mean()) if theirs.any() else None,
            "meanProbabilityOutside": float(probability[maps.section & ~theirs].mean()),
        }
        print(slideId, {k: None if v is None else round(v, 4) for k, v in results[slideId].items()}, f"{maps.seconds:.0f} s")
        overview = cv2.imread(str(args.output / f"{slideId}_overview.jpg"))
        cells = [overview]
        for mask, colour in ((theirs, (200, 60, 0)), (ours, (0, 0, 220))):
            share = cv2.resize(mask.astype(np.float32), overview.shape[1::-1], interpolation=cv2.INTER_AREA)
            alpha = 0.7 * share[..., None]
            cells.append((overview * (1 - alpha) + np.array(colour) * alpha).astype(np.uint8))
        factor = 420 / max(overview.shape[:2])
        cells = [cv2.resize(cell, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA) for cell in cells]
        row = np.full((430, 1290, 3), 255, dtype=np.uint8)
        joined = np.hstack(cells)
        row[: joined.shape[0], : joined.shape[1]] = joined
        rows.append(row)
    cv2.imwrite(str(args.output / f"{args.model.name}.jpg"), np.vstack(rows))
    (args.output / f"{args.model.name}.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
