"""Writing slide results: separate masks, overlay, coordinates and measurements."""

from __future__ import annotations

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from frozenqc.core.constants import TEXT_ENCODING
from frozenqc.multilabel.infer import SlideMaps
from frozenqc.multilabel.shapes import CLASS_THREADS
from frozenqc.multilabel.taxonomy import CLASSES, VOID_CHANNEL, ArtifactClass, bit

# Slide masks are larger than Pillow's default safety limit for untrusted images.
Image.MAX_IMAGE_PIXELS = None

_OVERLAY_SIDE = 3000
_OUTLINE_MPP = 4.0
_MIN_HOLE_MICRONS2 = 400.0


def writeSlide(
    directory: Path,
    slideId: str,
    maps: SlideMaps,
    overview: np.ndarray,
    reviewEntropy: float,
    model: str,
) -> dict[str, Any]:
    """Write every output of one slide and return its summary.

    Files:
        ``masks/<class>.png`` one binary mask per class found, 255 where present;
        ``masks/iceVoid.png`` the individual ice voids;
        ``masks/section.png`` the tissue section areas are measured in;
        ``uncertainty.png`` the entropy map; ``overlay.jpg`` and ``panels.jpg`` for
        viewing; ``regions.geojson`` outlines in level-0 pixels, which QuPath opens;
        ``summary.json`` areas and settings.
    """
    masks = directory / "masks"
    masks.mkdir(parents=True, exist_ok=True)
    for stale in masks.glob("*.png"):
        stale.unlink()
    pixelArea = maps.grid.mpp**2 / 1e6
    sectionPixels = max(int(maps.section.sum()), 1)
    classes: dict[str, Any] = {}
    features: list[dict[str, Any]] = []

    def writeClass(item: ArtifactClass) -> tuple[int, int, list[dict[str, Any]]]:
        """Write one mask and return its area, its area in the section and its outlines."""
        mask = (maps.bits & np.uint16(bit(item.id))) != 0
        if not mask.any():
            return 0, 0, []
        _writeMask(masks / f"{item.name}.png", mask)
        inside = int((mask & maps.section).sum())
        return int(mask.sum()), inside, _outlines(mask, item.label, item.colour, maps)

    with ThreadPoolExecutor(CLASS_THREADS) as pool:
        for item, (pixels, inside, outlines) in zip(CLASSES, pool.map(writeClass, CLASSES), strict=True):
            classes[item.name] = {
                "family": item.family,
                "areaMm2": pixels * pixelArea,
                "sectionFraction": inside / sectionPixels,
                "regions": len(outlines),
            }
            features += outlines
    layers = _layers(maps.bits)
    voids = (maps.bits & bit(VOID_CHANNEL)) != 0
    if voids.any():
        _writeMask(masks / "iceVoid.png", voids)
    _writeMask(masks / "section.png", maps.section)
    cv2.imwrite(str(directory / "uncertainty.png"), maps.entropy)
    review = maps.section & (maps.entropy >= reviewEntropy * 255)
    overlay = _overlay(overview, maps)
    cv2.imwrite(str(directory / "overlay.jpg"), overlay, [cv2.IMWRITE_JPEG_QUALITY, 88])
    cv2.imwrite(str(directory / "panels.jpg"), _panels(overview, maps), [cv2.IMWRITE_JPEG_QUALITY, 88])
    if maps.probabilities is not None:
        np.savez_compressed(directory / "probabilities.npz", probabilities=maps.probabilities)
    (directory / "regions.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": features}), encoding=TEXT_ENCODING
    )
    summary = {
        "slideId": slideId,
        "model": model,
        "grid": {
            "width": maps.grid.width, "height": maps.grid.height, "mpp": maps.grid.mpp,
            "level0PixelsPerMaskPixel": maps.grid.scale, "nativeMpp": maps.grid.nativeMpp,
        },
        "sectionMm2": sectionPixels * pixelArea,
        "artifactBurden": float(((layers >= 1) & maps.section).sum()) / sectionPixels,
        "iceVoidFraction": float((voids & maps.section).sum()) / sectionPixels,
        "reviewFraction": float(review.sum()) / sectionPixels,
        "overlapFraction": float(((layers >= 2) & maps.section).sum()) / sectionPixels,
        "classes": classes,
        "zoomsUmPerPixel": list(maps.zooms),
        "views": maps.tiles,
        "seconds": round(maps.seconds, 1),
        "note": "Research output. The model has not been validated against pathologist annotations.",
    }
    (directory / "summary.json").write_text(json.dumps(summary, indent=1), encoding=TEXT_ENCODING)
    return summary


def _writeMask(path: Path, mask: np.ndarray) -> None:
    """Write a mask as a one-bit PNG."""
    image = Image.fromarray(mask)
    image.save(path, compress_level=1)


def writeCohortTable(path: Path, summaries: list[dict[str, Any]]) -> None:
    """Write one row per slide with the burden of every class."""
    names = [item.name for item in CLASSES]
    header = ["slideId", "sectionMm2", "artifactBurden", "iceVoidFraction", "reviewFraction", "overlapFraction"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding=TEXT_ENCODING, newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([*header, *names])
        for item in summaries:
            writer.writerow(
                [item[key] for key in header] + [item["classes"][name]["sectionFraction"] for name in names]
            )


def _layers(bits: np.ndarray) -> np.ndarray:
    """Return how many artifact classes cover each pixel."""
    return np.bitwise_count(bits & np.uint16((1 << VOID_CHANNEL) - 1))


def _outlines(
    mask: np.ndarray, label: str, colour: tuple[int, int, int], maps: SlideMaps
) -> list[dict[str, Any]]:
    """Return GeoJSON polygons, with holes, in level-0 pixels.

    Outlines are for viewing and correcting, so they are traced on a coarser grid
    than the masks, and holes smaller than the smallest region are filled. Areas are
    always measured on the masks.
    """
    step = max(1, int(round(_OUTLINE_MPP / maps.grid.mpp)))
    height, width = -(-mask.shape[0] // step), -(-mask.shape[1] // step)
    padded = np.zeros((height * step, width * step), dtype=np.uint8)
    padded[: mask.shape[0], : mask.shape[1]] = mask
    coarse = cv2.resize(padded * 255, (width, height), interpolation=cv2.INTER_AREA) >= 128
    contours, hierarchy = cv2.findContours(coarse.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    scale = maps.grid.scale * step
    minArea = _MIN_HOLE_MICRONS2 / (maps.grid.mpp * step) ** 2
    parents = hierarchy[0][:, 3]
    rings: dict[int, list[list[list[float]]]] = {}
    # OpenCV lists every outer contour before or after its holes in no fixed
    # order, so outers are collected first.
    for holes in (False, True):
        for index in np.flatnonzero((parents != -1) == holes):
            contour = contours[index]
            if len(contour) < 3 or (holes and cv2.contourArea(contour) < minArea):
                continue
            points = cv2.approxPolyDP(contour, 1.0, True)[:, 0]
            if len(points) < 3:
                continue
            # Contours run through pixel centres; half a pixel moves them to the grid.
            ring = ((points + 0.5) * scale).round(1).tolist()
            ring.append(ring[0])
            if not holes:
                rings[int(index)] = [ring]
            elif int(parents[index]) in rings:
                rings[int(parents[index])].append(ring)
    return [
        {
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": coordinates},
            "properties": {
                "objectType": "annotation",
                "classification": {"name": label, "color": list(colour)},
            },
        }
        for coordinates in rings.values()
    ]


def _fit(overview: np.ndarray, side: int) -> np.ndarray:
    """Return the overview as BGR with its longest side limited."""
    factor = min(1.0, side / max(overview.shape[:2]))
    size = (max(1, round(overview.shape[1] * factor)), max(1, round(overview.shape[0] * factor)))
    return cv2.cvtColor(cv2.resize(overview, size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)


def _shrink(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Return the share of each display pixel a mask covers."""
    return cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA)


def _overlay(overview: np.ndarray, maps: SlideMaps) -> np.ndarray:
    """Tint every class in its own colour and add a legend."""
    image = _fit(overview, _OVERLAY_SIDE).astype(np.float32)
    size = (image.shape[1], image.shape[0])
    shown = []
    for item in CLASSES:
        mask = (maps.bits & bit(item.id)) != 0
        if not mask.any():
            continue
        alpha = 0.5 * _shrink(mask, size)[..., None]
        image = image * (1 - alpha) + np.array(item.colour[::-1], dtype=np.float32) * alpha
        shown.append((item, float((mask & maps.section).sum()) / max(maps.section.sum(), 1)))
    canvas = np.full((image.shape[0], image.shape[1] + 430, 3), 255, dtype=np.uint8)
    canvas[:, : image.shape[1]] = image.astype(np.uint8)
    for row, (item, share) in enumerate(shown):
        y = 30 + row * 34
        cv2.rectangle(canvas, (size[0] + 15, y), (size[0] + 39, y + 22), item.colour[::-1], -1)
        cv2.putText(canvas, f"{item.label}  {share:.1%}", (size[0] + 48, y + 17), 0, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
    return canvas


def _panels(overview: np.ndarray, maps: SlideMaps, side: int = 700) -> np.ndarray:
    """Show the section and each class on its own, so overlaps cannot hide a class."""
    base = _fit(overview, side)
    size = (base.shape[1], base.shape[0])
    pale = (base.astype(np.float32) * 0.35 + 255 * 0.65).astype(np.float32)
    cells = [(base, "Section")]
    for item in CLASSES:
        mask = (maps.bits & bit(item.id)) != 0
        if mask.any():
            alpha = _shrink(mask, size)[..., None]
            cell = pale * (1 - alpha) + np.array(item.colour[::-1], dtype=np.float32) * alpha
            cells.append((cell.astype(np.uint8), item.label))
    drawn = []
    for image, title in cells:
        framed = cv2.copyMakeBorder(image, 34, 6, 6, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(framed, title, (10, 24), 0, 0.65, (30, 30, 30), 1, cv2.LINE_AA)
        drawn.append(framed)
    columns = min(4, len(drawn))
    while len(drawn) % columns:
        drawn.append(np.full_like(drawn[0], 255))
    return np.vstack([np.hstack(drawn[i : i + columns]) for i in range(0, len(drawn), columns)])
