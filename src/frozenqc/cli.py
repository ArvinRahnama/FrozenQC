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
from frozenqc.core.exceptions import ConfigurationError, DatasetError, ResearchPlatformError
from frozenqc.utils.logging import configureLogging, getLogger

_logger = getLogger(__name__)

_CLIENT_PAGE = "https://gdc.cancer.gov/access-data/gdc-data-transfer-tool"
# Slides handed to gdc-client in one go.
_CLIENT_SLIDES = 6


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
    grow = add("split-extend", _splitExtend, "Assign newly downloaded patients to training, validation or held-out organs.")
    grow.add_argument("--hold-out", nargs="+", default=[], metavar="PROJECT", help="organs never trained on")
    mine = add("mine", _mine, "Find tissue tiles that artifacts can be drawn into.")
    mine.add_argument("--limit", type=int)
    maps = add("label-maps", _labelMaps, "Measure ice damage and folds on whole slides, as labels for wide views.")
    maps.add_argument("--per-patient", type=int, default=1, help="slides per patient measured for ice")
    maps.add_argument("--workers", type=int, default=10)
    doubt = add("doubt-maps", _doubtMaps, "Let a model mark where untouched training slides may hold unlabelled artifacts.")
    doubt.add_argument("--model", type=Path, required=True)
    doubt.add_argument("--limit", type=int)
    add("test-canvases", _testCanvases, "Build the balanced test canvases and count who shows what.")
    fit = add("train", _train, "Fit the multi-label model.")
    fit.add_argument("--resume", action="store_true")
    cut = add("tune-cuts", _tuneCuts, "Set a trained model's cut-off for folds on real folds of the validation patients.")
    cut.add_argument("--model", type=Path, required=True)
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
    listing.add_argument("--besides", type=Path, nargs="+", default=[], help="lists whose patients are left out")
    listing.add_argument("--output", type=Path, default=Path("outputs/gdc"))
    get = add("gdc-download", _gdcDownload, "Download the chosen slides in full with the NIH's gdc-client.")
    get.add_argument("--manifest", type=Path, nargs="+", default=[Path("outputs/gdc/slides.csv")])
    get.add_argument("--root", type=Path, required=True)
    get.add_argument("--tool", type=Path, default=Path("tools/gdc-client/gdc-client.exe"))
    get.add_argument("--incoming", type=Path, default=Path("cache/gdc-client"), help="where unfinished slides wait")
    get.add_argument("--connections", type=int, default=6)
    get.add_argument("--keep-free-gb", type=float, default=100.0, help="stop before the disk gets fuller than this")
    get.add_argument("--window", metavar="HH:MM-HH:MM", help="download only in these hours, then pause")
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


def _splitExtend(config: AppConfig, args: argparse.Namespace) -> None:
    from frozenqc.data.slides import indexSlides
    from frozenqc.data.splits import (
        SPLIT_DIRECTORY,
        extendSplit,
        loadSplit,
        newestSplit,
        writeSplit,
    )

    version, _ = newestSplit()
    old = loadSplit()
    slides = indexSlides(config.paths.slideRoots).slides
    unknown = set(args.hold_out) - {slide.project for slide in slides}
    if unknown:
        raise ConfigurationError(f"No slides of {', '.join(sorted(unknown))}.")
    new = extendSplit(old, ((s.patientId, s.project) for s in slides), args.hold_out, seed=config.multilabel.seed)
    added = {arm: len(new.arms[arm]) - len(old.arms.get(arm, ())) for arm in new.arms}
    if not any(added.values()):
        print("Every patient is already assigned.")
        return
    path = SPLIT_DIRECTORY / f"cohort_v{version + 1}.json"
    writeSplit(new, f"Version {version} plus newly downloaded organs. Held out: {', '.join(args.hold_out) or 'none'}.", path)
    print(f"wrote {path}; new patients: { {arm: count for arm, count in added.items() if count} }")


def _mine(config: AppConfig, args: argparse.Namespace) -> None:
    from frozenqc.application.artifactseg_use_cases import MineCleanPoolUseCase
    from frozenqc.artifactseg.factory import buildCleanPoolStore, buildMiner, resolvePoolConcurrency
    from frozenqc.data.slides import DatasetManifest, indexSlides
    from frozenqc.data.splits import LOCKED_ARM, ORGAN_ARM, loadSplit
    from frozenqc.wsi.reader import OpenSlideReader

    split = loadSplit()
    locked = split.patients(LOCKED_ARM, unlock=True) | frozenset(split.arms.get(ORGAN_ARM, ()))
    manifest = indexSlides(config.paths.slideRoots)
    # Locked patients and held-out organs stay out, so no tile of theirs can reach training.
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


def _labelMaps(config: AppConfig, args: argparse.Namespace) -> None:
    from concurrent.futures import ThreadPoolExecutor

    import cv2

    from frozenqc.artifactseg.factory import buildCleanPoolStore, screenOf
    from frozenqc.data.slides import indexSlides
    from frozenqc.data.splits import loadSplit
    from frozenqc.multilabel.foldmaps import FoldParameters, measureSlideFolds
    from frozenqc.multilabel.icemaps import measureSlide
    from frozenqc.multilabel.inkmaps import InkParameters, measureSlideInk
    from frozenqc.multilabel.train import buildFoldMaps, buildIceMaps, buildInkMaps, wildSlides
    from frozenqc.wsi.magnification import nativeMppOf
    from frozenqc.wsi.reader import OpenSlideReader

    split = loadSplit()
    pool = buildCleanPoolStore(config)
    mined = set(pool.slideIdsWithTiles())
    wild = wildSlides(config, split)
    screen = screenOf(config.artifactSeg)
    ice, folds, ink = buildIceMaps(config), buildFoldMaps(config), buildInkMaps(config)
    jobs = []
    for arm in ("validation", "train"):
        members = split.patients(arm)
        for patient in indexSlides(config.paths.slideRoots).patients:
            if patient.patientId in members:
                slides = [s for s in patient.slides if s.slideId in mined]
                # Folds and ink take a tenth of a second and ice half a minute.
                jobs += [("folds", s) for s in slides if not folds.has(s.slideId)]
                jobs += [("ink", s) for s in slides if not ink.has(s.slideId)]
                jobs += [("ice", s) for s in slides[: args.per_patient] if not ice.has(s.slideId)]
    # Slides too damaged to draw into are never mined, but what they show is measured.
    jobs += [(kind, slide) for slide in wild for kind, store in (("folds", folds), ("ink", ink), ("ice", ice)) if not store.has(slide.slideId)]
    jobs.sort(key=lambda job: job[0] == "ice")
    print(f"{len(jobs)} maps to measure", flush=True)
    cv2.setNumThreads(1)

    def measure(job) -> str | None:
        kind, slide = job
        try:
            with OpenSlideReader().open(slide.slidePath) as handle:
                native = nativeMppOf(handle.metadata)[0]
                if kind == "folds":
                    folds.write(slide.slideId, measureSlideFolds(handle, native, FoldParameters()))
                elif kind == "ink":
                    ink.write(slide.slideId, measureSlideInk(handle, native, InkParameters()))
                else:
                    ice.write(slide.slideId, measureSlide(handle, native, screen, config.multilabel.voids))
        except (OSError, ResearchPlatformError) as error:
            return f"{slide.slideId}: {error}"
        return None

    started = time.time()
    with ThreadPoolExecutor(max(1, args.workers)) as workers:
        for number, problem in enumerate(workers.map(measure, jobs), 1):
            if problem:
                print("failed:", problem, flush=True)
            if number % 50 == 0 or number == len(jobs):
                print(f"{number}/{len(jobs)} after {(time.time() - started) / 60:.1f} min", flush=True)


def _doubtMaps(config: AppConfig, args: argparse.Namespace) -> None:
    from frozenqc.data.slides import indexSlides
    from frozenqc.data.splits import loadSplit
    from frozenqc.multilabel.doubt import CLOSEST, MAP_MPP
    from frozenqc.multilabel.train import buildDoubtMaps, buildFoldMaps, buildIceMaps
    from frozenqc.wsi.reader import OpenSlideReader

    config = dataclasses.replace(config, multilabel=dataclasses.replace(config.multilabel, outputMpp=MAP_MPP))
    segmenter, _ = _segmenter(config, args.model)
    split = loadSplit()
    folds, ice, doubts = buildFoldMaps(config), buildIceMaps(config), buildDoubtMaps(config)
    slides = [
        slide
        for arm in ("validation", "train")
        for patient in indexSlides(config.paths.slideRoots).patients
        if patient.patientId in split.patients(arm)
        for slide in patient.slides
        if folds.has(slide.slideId)
    ]
    # The slides measured for ice come first: they are used in every wide view.
    slides.sort(key=lambda slide: not ice.has(slide.slideId))
    todo = [slide for slide in slides[: args.limit] if not doubts.has(slide.slideId)]
    print(f"{len(todo)} slides to look at", flush=True)
    started = time.time()
    for number, slide in enumerate(todo, 1):
        try:
            with OpenSlideReader().open(slide.slidePath) as handle:
                doubts.write(slide.slideId, segmenter.run(handle, closest=CLOSEST).bits)
        except ResearchPlatformError as error:
            _logger.warning("%s: %s", slide.slideId, error)
        if number % 25 == 0 or number == len(todo):
            print(f"{number}/{len(todo)} after {(time.time() - started) / 60:.1f} min", flush=True)


def _testCanvases(config: AppConfig, args: argparse.Namespace) -> None:
    import cv2

    from frozenqc.data.splits import loadSplit
    from frozenqc.multilabel.dataset import ThreadedLoader
    from frozenqc.multilabel.taxonomy import CLASSES, bit
    from frozenqc.multilabel.train import testCanvases

    cv2.setNumThreads(1)
    canvases = testCanvases(config, loadSplit())
    started = time.time()
    shown: dict[str, set[str]] = {item.name: set() for item in CLASSES}
    for number, canvas in enumerate(ThreadedLoader(canvases, 1, 4, join=lambda items: items[0], ahead=2), 1):
        present = canvas.targets[::4, ::4, 0]
        for item in CLASSES:
            # A thousandth of the canvas is about 4,000 um2.
            if ((present & bit(item.id)) != 0).mean() > 0.001:
                shown[item.name].add(canvas.patientId)
        if number % 16 == 0 or number == len(canvases):
            print(f"{number}/{len(canvases)} after {(time.time() - started) / 60:.1f} min", flush=True)
    print("patients showing each artifact:", {name: len(patients) for name, patients in shown.items()})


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


def _tuneCuts(config: AppConfig, args: argparse.Namespace) -> None:
    import torch

    from frozenqc.multilabel.realcuts import tuneFoldCut

    found = tuneFoldCut(config, args.model, "cuda" if torch.cuda.is_available() else "cpu")
    print(f"cut-off for folds: {found['before']:.2f} -> {found['after']:.2f}, set on {found['patients']} patients")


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
    extents = {record["identifier"]: benchmarkExtents(benchmark, lambda rgb: segmenter.segmentTile(rgb, benchmark.mpp))}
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
    from frozenqc.artifactseg.factory import buildAnnotationStore
    from frozenqc.data.slides import indexSlides
    from frozenqc.data.splits import loadSplit
    from frozenqc.multilabel.evaluate import humanOnly, scoreSlide
    from frozenqc.multilabel.metrics import HistogramAccumulator
    from frozenqc.multilabel.train import TARGET_NAMES, metricRecord
    from frozenqc.wsi.reader import OpenSlideReader

    split = loadSplit()
    members = split.patients(args.human, unlock=args.unlock_test)
    config = dataclasses.replace(
        config, multilabel=dataclasses.replace(config.multilabel, writeProbabilities=True)
    )
    segmenter, _ = _segmenter(config, args.model)
    slides = indexSlides(config.paths.slideRoots).bySlideId()
    store = buildAnnotationStore(config)
    accumulator = HistogramAccumulator(TARGET_NAMES)
    regionCount = slideCount = 0
    for slideId in store.slideIds():
        annotations = store.load(slideId)
        if annotations is None or slideId not in slides or slides[slideId].patientId not in members:
            continue
        regions = humanOnly(annotations.regions)
        if not regions:
            continue
        with OpenSlideReader().open(slides[slideId].slidePath) as handle:
            maps = segmenter.run(handle)
        scoreSlide(accumulator, maps, regions, slides[slideId].patientId)
        regionCount += len(regions)
        slideCount += 1
    if not slideCount:
        raise ConfigurationError(f"No human annotations for the {args.human} arm. Import some with 'annotate-import'.")
    result = metricRecord(accumulator, segmenter.thresholds)
    result |= {"arm": args.human, "slides": slideCount, "regions": regionCount,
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
    from frozenqc.data.gdc import chooseSlides, queryFrozenSlides, readManifest, writeManifest

    taken = [slide for table in args.besides for slide in readManifest(table)]
    found = queryFrozenSlides(args.projects)
    slides = chooseSlides(found, args.patients, args.max_gb, config.multilabel.seed, taken)
    table = writeManifest(slides, args.output)
    print(f"{len(slides)} slides, {sum(s.sizeBytes for s in slides) / 1e9:.1f} GB: {table}")


def _gdcDownload(config: AppConfig, args: argparse.Namespace) -> None:
    import shutil

    from frozenqc.data.gdc import DailyWindow, collect, isComplete, readManifest, runClient

    if not args.tool.is_file():
        raise DatasetError(f"{args.tool} is missing. Get gdc-client from {_CLIENT_PAGE} and put it there.")
    slides = [slide for table in args.manifest for slide in readManifest(table)]
    window = DailyWindow.parse(args.window) if args.window else None
    args.root.mkdir(parents=True, exist_ok=True)

    def allowed() -> bool:
        return window is None or window.isOpen()

    def missing() -> list:
        return [slide for slide in slides if not (isComplete(slide, args.root) or collect(slide, args.incoming, args.root))]

    def fits(some: list) -> bool:
        free = shutil.disk_usage(args.root).free
        return free - sum(slide.sizeBytes for slide in some) >= args.keep_free_gb * 1e9

    todo = missing()
    _logger.info("%d of %d slides still to download.", len(todo), len(slides))
    if todo and not allowed():
        _logger.info("Outside the allowed hours %s; nothing downloaded.", args.window)
        return
    idle = 0
    while todo and allowed():
        # A few at a time, so that finished slides are in place early. After a round
        # without success the next ones get their turn.
        start = idle * _CLIENT_SLIDES % len(todo)
        some = todo[start:start + _CLIENT_SLIDES]
        if not fits(some):
            _logger.warning("Stopped to keep %.0f GB of the disk free.", args.keep_free_gb)
            break
        runClient(some, args.incoming, args.tool, args.connections, allowed)
        left = missing()
        idle = idle + 1 if len(left) == len(todo) else 0
        todo = left
        _logger.info("%d of %d slides are complete.", len(slides) - len(todo), len(slides))
        if idle:
            # Without a window a few rounds must do; inside one, keep trying until it closes.
            if window is None and idle >= 4:
                break
            if allowed():
                time.sleep(60)
    _logger.info("%d of %d slides are in %s.", len(slides) - len(todo), len(slides), args.root)


if __name__ == "__main__":
    raise SystemExit(main())
