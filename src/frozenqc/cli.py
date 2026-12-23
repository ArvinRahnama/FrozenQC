"""Command line of FrozenQC. Run ``frozenqc <command> --help`` for the options."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

from frozenqc.config.models import AppConfig
from frozenqc.config.service import DEFAULT_CONFIG, LOCAL_PATHS, loadConfig
from frozenqc.core.constants import TEXT_ENCODING
from frozenqc.core.exceptions import ConfigurationError, ResearchPlatformError
from frozenqc.utils.logging import configureLogging, getLogger

_logger = getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    """Run one command and return the process exit code."""
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        config = loadConfig(args.config, args.paths, args.set or ())
        configureLogging("INFO", config.paths.logsDir / f"{args.command}.log")
        args.run(config, args)
    except ResearchPlatformError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="frozenqc", description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--paths", type=Path, default=LOCAL_PATHS, help="machine-specific addresses")
    parser.add_argument("--set", action="append", metavar="section.key=value", help="override one setting")
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, run, text: str) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=text, description=text)
        command.set_defaults(run=run)
        return command

    add("info", _info, "Show the indexed cohort and the split.")
    add("import-prior", _importPrior, "Copy small reusable files from the prior project. Slides are not copied.")
    mine = add("mine", _mine, "Find tissue tiles that artifacts can be drawn into.")
    mine.add_argument("--limit", type=int)
    fit = add("train", _train, "Fit the multi-label model.")
    fit.add_argument("--resume", action="store_true")
    test = add("evaluate", _evaluate, "Score a model on real tiles.")
    test.add_argument("--model", type=Path, required=True)
    test.add_argument("--human", metavar="ARM", help="score against human annotations of one split arm")
    test.add_argument("--unlock-test", action="store_true",
                      help="allow the locked test arm; only once model and protocol are frozen")
    predict = add("predict", _predict, "Write one mask per artifact for whole slides.")
    predict.add_argument("--model", type=Path, required=True)
    predict.add_argument("--slide", action="append", help="slide id or path to a slide; repeatable")
    predict.add_argument("--arm", help="every slide of one split arm")
    predict.add_argument("--limit", type=int)
    predict.add_argument("--force", action="store_true", help="redo slides already written")
    draw = add("annotate-export", _annotateExport, "Write a page for marking artifacts by hand.")
    draw.add_argument("--arm", default="lockedTest")
    draw.add_argument("--slides", type=int, default=20)
    draw.add_argument("--tiles", type=int, default=5, help="tiles per slide")
    draw.add_argument("--offset", type=int, default=0)
    draw.add_argument("--assisted", action="store_true",
                      help="training labels only: prefer suspicious tiles and pre-draw outlines")
    load = add("annotate-import", _annotateImport, "Read a saved annotation page.")
    load.add_argument("file", type=Path)
    load.add_argument("--annotator", required=True)
    load.add_argument("--provenance", choices=("expert", "reviewed"), required=True,
                      help="expert only when a pathologist drew or confirmed the regions")
    listing = add("gdc-select", _gdcSelect, "Choose more frozen slides from the NIH GDC portal.")
    listing.add_argument("--projects", nargs="+", required=True, help="for example TCGA-KIRC TCGA-LUAD")
    listing.add_argument("--patients", type=int, default=20, help="patients per project")
    listing.add_argument("--max-gb", type=float, default=100.0)
    listing.add_argument("--output", type=Path, default=Path("outputs/gdc"))
    get = add("gdc-download", _gdcDownload, "Download the chosen slides, with resume and checksums.")
    get.add_argument("--manifest", type=Path, default=Path("outputs/gdc/slides.csv"))
    get.add_argument("--root", type=Path, required=True)
    get.add_argument("--workers", type=int, default=3)
    return parser


def _info(config: AppConfig, args: argparse.Namespace) -> None:
    from collections import Counter

    from frozenqc.data.slides import indexSlides
    from frozenqc.data.splits import loadSplit

    manifest = indexSlides(config.paths.slideRoots)
    split = loadSplit()
    print(f"{len(manifest.slides)} frozen slides, {len(manifest.patients)} patients")
    print("projects:", dict(Counter(s.project for s in manifest.slides)))
    print("sections:", dict(Counter(s.sectionCode for s in manifest.slides)))
    print("patients per split arm:", {arm: len(p) for arm, p in split.arms.items()})
    placed = {patient for patients in split.arms.values() for patient in patients}
    missing = [p.patientId for p in manifest.patients if p.patientId not in placed]
    if missing:
        print(f"{len(missing)} patients are in no arm; make a new split version before using them.")


def _importPrior(config: AppConfig, args: argparse.Namespace) -> None:
    from frozenqc.application.prior import importPrior

    for item, count in importPrior(config).items():
        print(f"{count:5d} new file(s)  {item}")


def _mine(config: AppConfig, args: argparse.Namespace) -> None:
    from frozenqc.application.artifactseg_use_cases import MineCleanPoolUseCase
    from frozenqc.artifactseg.factory import buildCleanPoolStore, buildMiner, resolvePoolConcurrency
    from frozenqc.data.slides import DatasetManifest, indexSlides
    from frozenqc.data.splits import LOCKED_ARM, loadSplit
    from frozenqc.wsi.reader import OpenSlideReader

    locked = loadSplit().patients(LOCKED_ARM, unlock=True)
    manifest = indexSlides(config.paths.slideRoots)
    # Locked patients are left out here, so no tile of theirs can reach training.
    manifest = DatasetManifest(tuple(p for p in manifest.patients if p.patientId not in locked))
    slideWorkers, readWorkers = resolvePoolConcurrency(config)
    s = config.artifactSeg
    summary = MineCleanPoolUseCase(
        OpenSlideReader(), buildMiner(config), buildCleanPoolStore(config), s.poolScreenMpp,
        s.fineMpp, s.tileSize, s.poolCoarseMicrons, s.poolStrideFraction, s.poolTilesPerSlide,
        readWorkers, slideWorkers,
    ).run(manifest, limit=args.limit)
    print(f"{summary.processed} mined, {summary.skipped} already done, {summary.failed} failed, "
          f"{summary.totalTiles} tiles")


def _train(config: AppConfig, args: argparse.Namespace) -> None:
    from frozenqc.multilabel.train import train

    print(train(config, resume=args.resume))


def _segmenter(config: AppConfig, directory: Path):
    import torch

    from frozenqc.multilabel.infer import SlideSegmenter
    from frozenqc.multilabel.train import loadModel

    if not (directory / "model.json").is_file():
        raise ConfigurationError(f"No finished model in {directory}.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    network, record = loadModel(directory, device)
    return SlideSegmenter(network, record, config.multilabel, config.tissue, device), record


def _evaluate(config: AppConfig, args: argparse.Namespace) -> None:
    import numpy as np

    from frozenqc.artifactseg.benchmark import loadBenchmark
    from frozenqc.data.splits import loadSplit
    from frozenqc.multilabel.evaluate import agreement, benchmarkExtents

    if args.human:
        _evaluateHuman(config, args)
        return
    segmenter, record = _segmenter(config, args.model)
    benchmark = loadBenchmark(config.paths.outputsDir / "artifactseg" / "benchmark" / "blind-120")
    split = loadSplit()
    seen = split.patients("train") | split.patients("validation")
    heldOut = frozenset(t.patientId for t in benchmark.tiles) - seen
    extents = {record["identifier"]: benchmarkExtents(benchmark, segmenter.segmentTile)}
    stored = json.loads((benchmark.directory / "predictions.json").read_text(encoding=TEXT_ENCODING))
    for name, label in (("best", "single-label baseline"), ("density rule", "density rule")):
        rows = {}
        for tile, values in stored[name].items():
            damage = sum(v for k, v in values.items() if k not in ("background", "tissue"))
            rows[tile] = {**values, "damaged": damage}
        extents[label] = rows
    result = {}
    for label, rows in extents.items():
        result[label] = {
            "heldOut": dataclasses.asdict(agreement(benchmark, rows, heldOut)),
            "all": dataclasses.asdict(agreement(benchmark, rows)),
        }
        print(f"{label}: " + "  ".join(f"{k} {v:.3f}" for k, v in result[label]["heldOut"].items()))
    result["extents"] = extents[record["identifier"]]
    result["note"] = "Graded by automated readers, not pathologists. Detects gross failure only."
    result["meanIceExtentJudged"] = float(np.mean([t.extentOf("iceCrystal") for t in benchmark.tiles]))
    path = args.model / "graded_tiles.json"
    path.write_text(json.dumps(result, indent=1), encoding=TEXT_ENCODING)
    print("wrote", path)


def _evaluateHuman(config: AppConfig, args: argparse.Namespace) -> None:
    import numpy as np

    from frozenqc.artifactseg.dataset import SlideAccess, SlidePixelCache
    from frozenqc.artifactseg.factory import buildAnnotationStore
    from frozenqc.data.slides import indexSlides
    from frozenqc.data.splits import loadSplit
    from frozenqc.multilabel.evaluate import (
        coveringTiles,
        humanOnly,
        rasteriseMultiLabel,
        scoreTargets,
    )
    from frozenqc.multilabel.train import TARGET_NAMES, metricRecord
    from frozenqc.wsi.reader import OpenSlideReader

    split = loadSplit()
    members = split.patients(args.human, unlock=args.unlock_test)
    segmenter, record = _segmenter(config, args.model)
    trained = record["settings"]
    slides = indexSlides(config.paths.slideRoots).bySlideId()
    store = buildAnnotationStore(config)
    work, access = [], {}
    for slideId in store.slideIds():
        annotations = store.load(slideId)
        if annotations is None or slideId not in slides or slides[slideId].patientId not in members:
            continue
        regions = humanOnly(annotations.regions)
        if regions:
            slide = slides[slideId]
            access[slideId] = SlideAccess(slideId, slide.patientId, slide.slidePath, annotations.nativeMpp)
            work.append((slide, annotations.nativeMpp, regions))
    if not work:
        raise ConfigurationError(f"No human annotations for the {args.human} arm. Import some with 'annotate-import'.")
    pixels = SlidePixelCache(OpenSlideReader(), access)
    size = trained["tileSize"]

    def tiles():
        for slide, native, regions in work:
            level0Tile = int(round(size * trained["mpp"] / native))
            for x, y in coveringTiles(regions, level0Tile):
                targets = rasteriseMultiLabel(regions, (x, y), (size, size), level0Tile / size)
                yield pixels.read(slide.slideId, x, y, size, trained["mpp"]), targets, slide.patientId

    accumulator = scoreTargets(segmenter, tiles(), TARGET_NAMES)
    thresholds = segmenter.calibratedThresholds().cpu().numpy().ravel()
    result = metricRecord(accumulator, np.asarray(thresholds))
    result |= {"arm": args.human, "slides": len(work), "regions": sum(len(r) for _, _, r in work),
               "splitFingerprint": split.fingerprint}
    path = args.model / f"human_{args.human}.json"
    path.write_text(json.dumps(result, indent=1), encoding=TEXT_ENCODING)
    for item in result["classes"]:
        if item["presentPixels"]:
            print(f"{item['name']:15s} Dice {item['dice']:.3f} [{item['diceLow']:.3f}, {item['diceHigh']:.3f}]"
                  f"  precision {item['precision']:.3f}  recall {item['recall']:.3f}  patients {item['patients']}")
    print("wrote", path)


def _predict(config: AppConfig, args: argparse.Namespace) -> None:
    from frozenqc.artifact.reader import readSlideAtMpp
    from frozenqc.data.slides import indexSlides
    from frozenqc.data.splits import loadSplit
    from frozenqc.multilabel.report import writeCohortTable, writeSlide
    from frozenqc.wsi.reader import OpenSlideReader

    slides: list[tuple[str, Path]] = []
    if args.arm:
        members = loadSplit().patients(args.arm)
        slides += [(s.slideId, s.slidePath) for s in indexSlides(config.paths.slideRoots).slides if s.patientId in members]
    if args.slide:
        index = None
        for name in args.slide:
            if Path(name).is_file():
                slides.append((Path(name).name.split(".")[0], Path(name)))
                continue
            index = index or indexSlides(config.paths.slideRoots).bySlideId()
            if name not in index:
                raise ConfigurationError(f"Slide {name} is neither a file nor in the indexed cohort.")
            slides.append((name, index[name].slidePath))
    if not slides:
        raise ConfigurationError("Name slides with --slide or --arm.")
    segmenter, record = _segmenter(config, args.model)
    root = config.paths.outputsDir / "predictions" / record["identifier"]
    summaries = []
    failed = 0
    for number, (slideId, path) in enumerate(slides[: args.limit], 1):
        directory = root / slideId
        summaryPath = directory / "summary.json"
        if summaryPath.is_file() and not args.force:
            summaries.append(json.loads(summaryPath.read_text(encoding=TEXT_ENCODING)))
            continue
        started = time.time()
        try:
            with OpenSlideReader().open(path) as handle:
                maps = segmenter.run(handle)
                overview, _ = readSlideAtMpp(handle, 8.0, config.multilabel.readWorkers)
            summary = writeSlide(directory, slideId, maps, overview, config.multilabel.reviewEntropy, record["identifier"])
        except ResearchPlatformError as error:
            failed += 1
            _logger.warning("%s skipped: %s", slideId, error)
            continue
        summaries.append(summary)
        top = sorted(summary["classes"].items(), key=lambda item: -item[1]["sectionFraction"])[:4]
        _logger.info(
            "[%d/%d] %s: burden %.1f%%, %s (%d tiles, %.0f s)", number, len(slides[: args.limit]),
            slideId, 100 * summary["artifactBurden"],
            ", ".join(f"{name} {100 * item['sectionFraction']:.1f}%" for name, item in top),
            maps.tiles, time.time() - started,
        )
    writeCohortTable(root / "slides.csv", summaries)
    print(f"{len(summaries)} slide(s) in {root}" + (f", {failed} skipped" if failed else ""))


def _annotateExport(config: AppConfig, args: argparse.Namespace) -> None:
    from frozenqc.application.artifactseg_use_cases import BuildAnnotationSessionUseCase
    from frozenqc.data.slides import indexSlides
    from frozenqc.data.splits import loadSplit
    from frozenqc.wsi.reader import OpenSlideReader

    if args.assisted and args.arm != "train":
        raise ConfigurationError("--assisted would bias a test set; it is allowed for the train arm only.")
    # Annotating the locked arm is how it becomes a test set; only predicting on it is guarded.
    members = loadSplit().patients(args.arm, unlock=True)
    patients = [p for p in indexSlides(config.paths.slideRoots).patients if p.patientId in members]
    # One slide per patient, taking source sites in turn.
    bySite: dict[str, list] = {}
    for patient in patients:
        bySite.setdefault(patient.slides[0].siteCode, []).append(patient.slides[0])
    order = [
        column[row] for row in range(max(map(len, bySite.values()), default=0))
        for _, column in sorted(bySite.items()) if row < len(column)
    ]
    chosen = order[args.offset : args.offset + args.slides]
    if not chosen:
        raise ConfigurationError(f"No slides left in {args.arm} at offset {args.offset}.")
    session = BuildAnnotationSessionUseCase(
        reader=OpenSlideReader(), outputsDir=config.paths.outputsDir,
        screenMpp=config.artifactSeg.poolScreenMpp, fineMpp=config.artifactSeg.fineMpp,
        tileSize=config.artifactSeg.tileSize, readWorkers=config.compute.qcReadWorkers,
    ).run(
        tuple((s.slideId, s.patientId, s.slidePath) for s in chosen), tilesPerSlide=args.tiles,
        sessionId=f"{args.arm}-{args.offset:03d}-{len(chosen)}x{args.tiles}", seed=config.multilabel.seed, unbiased=not args.assisted,
    )
    print(f"{session.tileCount} tiles from {session.slideCount} slides. Open in a browser: {session.path}")


def _annotateImport(config: AppConfig, args: argparse.Namespace) -> None:
    from frozenqc.artifactseg.annotate import importAnnotations
    from frozenqc.artifactseg.factory import buildAnnotationStore

    store = buildAnnotationStore(config)
    records = importAnnotations(args.file, provenance=args.provenance, annotator=args.annotator)
    for record in records:
        store.append(record)
    print(f"{sum(r.regionCount for r in records)} regions on {len(records)} slides stored")


def _gdcSelect(config: AppConfig, args: argparse.Namespace) -> None:
    from frozenqc.data.gdc import chooseSlides, queryFrozenSlides, writeManifest

    slides = chooseSlides(queryFrozenSlides(args.projects), args.patients, args.max_gb, config.multilabel.seed)
    table = writeManifest(slides, args.output)
    print(f"{len(slides)} slides, {sum(s.sizeBytes for s in slides) / 1e9:.1f} GB: {table}")


def _gdcDownload(config: AppConfig, args: argparse.Namespace) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from frozenqc.data.gdc import download, readManifest

    slides = readManifest(args.manifest)

    def fetch(slide) -> str | None:
        try:
            download(slide, args.root)
        except (OSError, ResearchPlatformError) as error:
            return f"{slide.fileName}: {error}"
        return None

    with ThreadPoolExecutor(max(1, args.workers)) as pool:
        problems = [problem for problem in pool.map(fetch, slides) if problem]
    print(f"{len(slides) - len(problems)} of {len(slides)} slides ready in {args.root}")
    for problem in problems:
        print("  failed:", problem)
    print("Add this root to configs/paths.local.yaml under paths.slideRoots.")


if __name__ == "__main__":
    raise SystemExit(main())
