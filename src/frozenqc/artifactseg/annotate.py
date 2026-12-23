"""The in-project annotation tool.

Purpose:
    Let a human label real artifacts on this cohort's own slides, quickly enough
    that a defensible test set is actually reachable, and record every region
    with an explicit provenance.

    **It exports a self-contained page rather than running a server.** One HTML
    file with the tiles embedded as data URIs opens in any browser, works
    offline, needs nothing installed, and can be copied to whoever is doing the
    annotating -- which for a pathologist who is not going to install a Python
    environment is the difference between getting annotations and not. It saves a
    JSON file that :func:`importAnnotations` ingests.

    **Regions are pre-seeded.** The tiles come with candidate polygons already
    drawn by the deterministic rules -- vacuolated fields, ink, voids -- so the
    work is *correcting and naming*, which is several times faster than drawing
    from scratch, and it anchors the annotator on the same boundaries the
    synthetic generators use so the two supervision sources stay commensurable.
    A seeded polygon carries no label until a human assigns one; an unreviewed
    seed is never imported.

    **The provenance of what comes back is ``reviewed``, not ``expert``**, unless
    the importing command is told otherwise. Artifact identification is a
    technical judgement rather than a diagnostic one, so a careful non-pathologist
    is a legitimate source for these classes -- but the record has to say which it
    was, because the two are not interchangeable in a methods section.

Responsibilities:
    Building the session, rendering the page, and parsing what comes back. No
    slide reading of its own, no model, no training.

Dependencies:
    Standard library, NumPy, OpenCV, and the artifactseg layer.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from frozenqc.artifactseg.constants import (
    ARTIFACT_CLASSES,
    CLASS_COLOURS,
    CLASS_LABELS,
    CLASS_NAMES,
    CLASS_TISSUE,
    PROVENANCE_ORDER,
    PROVENANCE_REVIEWED,
    classIndex,
)
from frozenqc.artifactseg.models import AnnotationRegion, AnnotationShape, SlideAnnotations
from frozenqc.core.constants import TEXT_ENCODING
from frozenqc.core.exceptions import ResearchPlatformError
from frozenqc.utils.logging import getLogger

_logger = getLogger(__name__)

# JPEG quality for the embedded tiles. High, because the annotator is deciding
# whether a texture is freezing damage and compression noise looks like exactly
# that; the file size is a secondary concern at a few hundred tiles.
_JPEG_QUALITY = 92


@dataclass(frozen=True, slots=True)
class AnnotationTask:
    """One tile presented for annotation.

    Attributes:
        slideId: Source slide.
        patientId: Source patient.
        x: Level-0 x of the tile's top-left corner.
        y: Level-0 y of the tile's top-left corner.
        mpp: Resolution the tile was rendered at.
        nativeMpp: The slide's own level-0 resolution. Carried because the import
            converts tile coordinates back to level-0, and that conversion is
            wrong by the ratio of the two on every slide that is not scanned at
            ``mpp`` -- which is 14% of this cohort.
        tileSize: Side length in pixels.
        image: The ``(H, W, 3)`` ``uint8`` RGB tile.
        seeds: Candidate polygons in tile coordinates, each ``(N, 2)``, with a
            suggested class name that the annotator confirms or overrides.
    """

    slideId: str
    patientId: str
    x: int
    y: int
    mpp: float
    nativeMpp: float
    tileSize: int
    image: np.ndarray
    seeds: tuple[tuple[str, np.ndarray], ...] = ()


def seedCandidates(
    image: np.ndarray, mpp: float, minAreaMicrons2: float = 900.0
) -> tuple[tuple[str, np.ndarray], ...]:
    """Return candidate polygons for a tile, from the deterministic rules.

    These are suggestions, not labels. Nothing here reaches the annotation store
    unless a human confirms it, and nothing carries a provenance until then.

    The rules used are the project's own local-density and ink measurements --
    deliberately not any model's output, so a reviewer is never being asked to
    agree with a prediction.

    Args:
        image: An ``(H, W, 3)`` ``uint8`` RGB tile.
        mpp: Microns per pixel of the tile.
        minAreaMicrons2: Smallest candidate worth drawing.

    Returns:
        ``(suggestedClassName, polygon)`` pairs, polygons in tile coordinates.
    """
    from frozenqc.artifactseg.cleanpool import (
        _DENSITY_WINDOW_MICRONS,
        _FOOTPRINT_CLOSING_MICRONS,
        _SOLID_DENSITY,
        _TISSUE_OD,
    )
    from frozenqc.preprocessing.marker import detectMarker

    grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    marker = detectMarker(image, 0.30, 0.20, 0.90)
    density = -np.log((grey.astype(np.float32) + 1.0) / 255.0)
    tissue = (density > _TISSUE_OD) & ~marker
    side = int(max(3, round(_FOOTPRINT_CLOSING_MICRONS / max(mpp, 1e-3))) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))
    footprint = cv2.morphologyEx(tissue.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
    window = int(max(3, round(_DENSITY_WINDOW_MICRONS / max(mpp, 1e-3))) | 1)
    local = cv2.boxFilter(tissue.astype(np.float32), -1, (window, window), normalize=True)

    minArea = int(round(minAreaMicrons2 / (mpp * mpp)))
    candidates: list[tuple[str, np.ndarray]] = []
    for name, mask in (
        ("iceCrystal", footprint & (local < _SOLID_DENSITY) & (local >= 0.20)),
        ("tear", footprint & (local < 0.20)),
        ("markingDye", marker),
    ):
        candidates.extend((name, polygon) for polygon in _polygonsOf(mask, minArea))
    return tuple(candidates)


def _polygonsOf(mask: np.ndarray, minArea: int) -> list[np.ndarray]:
    """Return simplified outer contours of a mask, above a minimum area."""
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    polygons: list[np.ndarray] = []
    for contour in contours:
        if cv2.contourArea(contour) < minArea:
            continue
        # Simplified so a reviewer can drag a handful of vertices rather than
        # several hundred. The tolerance is a fraction of the perimeter, so a
        # small region is not flattened into a triangle.
        epsilon = 0.006 * cv2.arcLength(contour, True)
        polygons.append(cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2))
    return polygons


def buildSession(tasks: tuple[AnnotationTask, ...], sessionId: str) -> str:
    """Return the self-contained annotation page for a set of tiles.

    Args:
        tasks: The tiles to annotate, with their seeded candidates.
        sessionId: Identifier stamped into the saved file.

    Returns:
        The complete HTML document.
    """
    payload = {
        "sessionId": sessionId,
        "createdAt": datetime.now(UTC).isoformat(),
        "classes": [
            {
                "name": CLASS_NAMES[index],
                "label": CLASS_LABELS[CLASS_NAMES[index]],
                "colour": _hex(CLASS_COLOURS[CLASS_NAMES[index]]),
            }
            for index in (CLASS_TISSUE, *ARTIFACT_CLASSES)
        ],
        "tiles": [
            {
                "slideId": task.slideId,
                "patientId": task.patientId,
                "x": int(task.x),
                "y": int(task.y),
                "mpp": float(task.mpp),
                "nativeMpp": float(task.nativeMpp),
                "tileSize": int(task.tileSize),
                "image": _encodeJpeg(task.image),
                "seeds": [
                    {"suggested": name, "points": polygon.astype(int).tolist()}
                    for name, polygon in task.seeds
                ],
            }
            for task in tasks
        ],
    }
    return _PAGE.replace("__SESSION_DATA__", json.dumps(payload))


def _hex(colour: tuple[int, int, int]) -> str:
    """Return an RGB triple as a CSS hex colour."""
    red, green, blue = colour
    return f"#{red:02x}{green:02x}{blue:02x}"


def _encodeJpeg(image: np.ndarray) -> str:
    """Return a tile as a base64 JPEG data URI."""
    ok, buffer = cv2.imencode(
        ".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY]
    )
    if not ok:
        raise ResearchPlatformError("Could not encode an annotation tile as JPEG.")
    return "data:image/jpeg;base64," + base64.b64encode(buffer.tobytes()).decode("ascii")


def importAnnotations(
    path: Path, provenance: str = PROVENANCE_REVIEWED, annotator: str = "unknown"
) -> tuple[SlideAnnotations, ...]:
    """Parse a saved annotation file into per-slide records.

    Tile coordinates are converted back to level-0 here, once, so nothing
    downstream has to know the tile geometry an annotation was drawn in.

    Args:
        path: The JSON the annotation page saved.
        provenance: Provenance to stamp. ``expert`` only when a pathologist drew
            or confirmed them.
        annotator: Who did the work, recorded per region.

    Returns:
        One :class:`SlideAnnotations` per slide, ready for the store.

    Raises:
        ResearchPlatformError: If the file cannot be read, the provenance is not
            a known one, or a region names a class that does not exist. None of
            these is defaulted: a mislabelled provenance could put machine
            suggestions into a test set, and an unknown class silently mapped to
            zero would relabel an artifact as bare glass.
    """
    if provenance not in PROVENANCE_ORDER:
        raise ResearchPlatformError(
            f"Unknown provenance {provenance!r}; expected one of {', '.join(PROVENANCE_ORDER)}."
        )
    try:
        with path.open("r", encoding=TEXT_ENCODING) as stream:
            payload = json.load(stream)
    except (json.JSONDecodeError, OSError) as error:
        raise ResearchPlatformError(f"Cannot read annotations from {path}: {error}.") from error

    bySlide: dict[str, list[AnnotationRegion]] = {}
    patients: dict[str, str] = {}
    mpps: dict[str, float] = {}
    for tile in payload.get("tiles", []):
        slideId = str(tile["slideId"])
        patients.setdefault(slideId, str(tile.get("patientId", "")))
        mpp = float(tile.get("mpp", 0.5))
        nativeMpp = float(tile.get("nativeMpp", 0.0)) or mpp
        mpps.setdefault(slideId, nativeMpp)
        scale = mpp / nativeMpp if nativeMpp > 0 else 1.0
        originX, originY = int(tile["x"]), int(tile["y"])
        for region in tile.get("regions", []):
            name = str(region.get("class", ""))
            try:
                index = classIndex(name)
            except KeyError as error:
                raise ResearchPlatformError(f"{path}: {error}") from error
            points = np.asarray(region.get("points", []), dtype=np.float64).reshape(-1, 2)
            if points.shape[0] < 3:
                continue
            level0 = np.empty_like(points)
            level0[:, 0] = originX + points[:, 0] * scale
            level0[:, 1] = originY + points[:, 1] * scale
            bySlide.setdefault(slideId, []).append(
                AnnotationRegion(
                    slideId=slideId,
                    classIndex=index,
                    provenance=provenance,
                    shape=AnnotationShape.POLYGON,
                    geometry=level0.astype(np.int32),
                    drawnAtMpp=mpp,
                    annotator=annotator,
                    note=str(region.get("note", "")),
                )
            )
    return tuple(
        SlideAnnotations(
            slideId=slideId,
            patientId=patients.get(slideId, ""),
            regions=tuple(regions),
            nativeMpp=mpps.get(slideId, 0.0),
        )
        for slideId, regions in sorted(bySlide.items())
    )


# The annotation page. Deliberately one file with no external requests: it has to
# work offline, on a machine with nothing installed, for someone who will not
# debug it.
_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Frozen-section artifact annotation</title>
<style>
  :root {
    --bg:#12181a;
    --panel:#1b2427;
    --line:#2c3a3e;
    --ink:#e6eded;
    --muted:#8fa3a7;
    --accent:#52bcbc;
  }
  * { box-sizing: border-box; }
  body {
    margin:0;
    background:var(--bg);
    color:var(--ink);
    font:14px/1.5 "IBM Plex Sans",system-ui,sans-serif;
    display:flex;
    height:100vh;
    overflow:hidden;
  }
  #side {
    width:300px;
    flex:none;
    background:var(--panel);
    border-right:1px solid var(--line);
    padding:14px;
    overflow-y:auto;
    display:flex;
    flex-direction:column;
    gap:14px;
  }
  #stage {
    flex:1;
    display:flex;
    flex-direction:column;
    align-items:center;
    justify-content:center;
    position:relative;
  }
  canvas {
    border:1px solid var(--line);
    cursor:crosshair;
    max-width:calc(100vw - 340px);
    max-height:calc(100vh - 90px);
  }
  h1 { font-size:15px; margin:0; letter-spacing:.02em; }
  h2 {
    font-size:11px;
    text-transform:uppercase;
    letter-spacing:.1em;
    color:var(--muted);
    margin:0 0 6px;
    font-weight:600;
  }
  button {
    font:inherit;
    background:#243033;
    color:var(--ink);
    border:1px solid var(--line);
    padding:6px 10px;
    border-radius:3px;
    cursor:pointer;
  }
  button:hover { border-color:var(--accent); }
  button.primary {
    background:var(--accent);
    color:#06201f;
    border-color:var(--accent);
    font-weight:600;
  }
  .cls {
    display:flex;
    align-items:center;
    gap:8px;
    padding:4px 6px;
    border-radius:3px;
    cursor:pointer;
    border:1px solid transparent;
  }
  .cls:hover { background:#243033; }
  .cls.on { border-color:var(--accent); background:#243033; }
  .sw { width:14px; height:14px; border-radius:2px; flex:none; border:1px solid #0006; }
  .key { margin-left:auto; color:var(--muted); font:12px "IBM Plex Mono",monospace; }
  #bar { display:flex; gap:8px; align-items:center; padding:10px; }
  #meta { color:var(--muted); font:12px "IBM Plex Mono",monospace; }
  #list { display:flex; flex-direction:column; gap:3px; max-height:34vh; overflow-y:auto; }
  .rg {
    display:flex;
    gap:6px;
    align-items:center;
    font-size:12px;
    padding:3px 5px;
    background:#243033;
    border-radius:3px;
  }
  .rg button { padding:0 5px; font-size:11px; }
  .hint { color:var(--muted); font-size:12px; }
</style>
</head>
<body>
<div id="side">
  <h1>Artifact annotation</h1>
  <div id="meta"></div>
  <div>
    <h2>Class</h2>
    <div id="classes"></div>
  </div>
  <div>
    <h2>Regions on this tile</h2>
    <div id="list"></div>
  </div>
  <div class="hint">
    Click to place points, <b>double-click</b> or <b>Enter</b> to close a polygon,
    <b>Esc</b> to cancel. Number keys pick a class. Seeded outlines are
    suggestions from the image rules &mdash; click one to adopt it, and it is
    discarded if you never do.
    <br><br>
    Mark clean areas as <b>Intact tissue</b> too: without them the file says
    nothing about where artifacts are <i>absent</i>.
  </div>
  <button class="primary" id="save">Save annotations</button>
</div>
<div id="stage">
  <canvas id="c"></canvas>
  <div id="bar">
    <button id="prev">&larr; Previous</button>
    <span id="pos"></span>
    <button id="next">Next &rarr;</button>
  </div>
</div>
<script>
const DATA = __SESSION_DATA__;
const canvas = document.getElementById("c");
const ctx = canvas.getContext("2d");
let tileIndex = 0, drawing = [], image = new Image();
let active = DATA.classes[1] ? DATA.classes[1].name : "tissue";
DATA.tiles.forEach(t => { t.regions = t.regions || []; });

function colourOf(name) {
  const found = DATA.classes.find(c => c.name === name);
  return found ? found.colour : "#ffffff";
}

function renderClasses() {
  const host = document.getElementById("classes");
  host.innerHTML = "";
  DATA.classes.forEach((c, i) => {
    const row = document.createElement("div");
    row.className = "cls" + (c.name === active ? " on" : "");
    row.innerHTML =
      `<span class="sw" style="background:${c.colour}"></span>` +
      `<span>${c.label}</span>` +
                    (i < 10 ? `<span class="key">${(i + 1) % 10}</span>` : "");
    row.onclick = () => { active = c.name; renderClasses(); };
    host.appendChild(row);
  });
}

function renderList() {
  const tile = DATA.tiles[tileIndex];
  const host = document.getElementById("list");
  host.innerHTML = "";
  tile.regions.forEach((r, i) => {
    const row = document.createElement("div");
    row.className = "rg";
    row.innerHTML = `<span class="sw" style="background:${colourOf(r.class)}"></span>
                     <span>${r.class}</span><span class="key">${r.points.length} pts</span>`;
    const del = document.createElement("button");
    del.textContent = "remove";
    del.onclick = () => { tile.regions.splice(i, 1); renderList(); draw(); };
    row.appendChild(del);
    host.appendChild(row);
  });
  const done = DATA.tiles.filter(t => t.regions.length).length;
  document.getElementById("meta").textContent =
    `${DATA.sessionId} \\u00b7 ${done}/${DATA.tiles.length} tiles annotated`;
}

function draw() {
  const tile = DATA.tiles[tileIndex];
  canvas.width = tile.tileSize; canvas.height = tile.tileSize;
  ctx.drawImage(image, 0, 0);
  (tile.seeds || []).forEach(s => {
    if (s.adopted) return;
    ctx.setLineDash([5, 4]); ctx.lineWidth = 1.5;
    ctx.strokeStyle = colourOf(s.suggested) + "cc";
    outline(s.points); ctx.stroke(); ctx.setLineDash([]);
  });
  tile.regions.forEach(r => {
    ctx.lineWidth = 2; ctx.strokeStyle = colourOf(r.class);
    ctx.fillStyle = colourOf(r.class) + "33";
    outline(r.points); ctx.fill(); ctx.stroke();
  });
  if (drawing.length) {
    ctx.lineWidth = 2; ctx.strokeStyle = colourOf(active);
    outline(drawing, false); ctx.stroke();
    ctx.fillStyle = colourOf(active);
    drawing.forEach(p => ctx.fillRect(p[0] - 3, p[1] - 3, 6, 6));
  }
  document.getElementById("pos").textContent =
    `${tileIndex + 1} / ${DATA.tiles.length} \\u00b7 ${tile.slideId} @ ${tile.x},${tile.y}`;
}

function outline(points, close = true) {
  ctx.beginPath();
  points.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]));
  if (close) ctx.closePath();
}

function load() {
  const tile = DATA.tiles[tileIndex];
  image = new Image();
  image.onload = () => { draw(); renderList(); };
  image.src = tile.image;
}

function pointAt(event) {
  const box = canvas.getBoundingClientRect();
  return [
    Math.round((event.clientX - box.left) * canvas.width / box.width),
    Math.round((event.clientY - box.top) * canvas.height / box.height),
  ];
}

function inside(point, polygon) {
  let hit = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const [xi, yi] = polygon[i], [xj, yj] = polygon[j];
    if ((yi > point[1]) !== (yj > point[1]) &&
        point[0] < (xj - xi) * (point[1] - yi) / (yj - yi) + xi) hit = !hit;
  }
  return hit;
}

canvas.addEventListener("click", e => {
  const point = pointAt(e);
  const tile = DATA.tiles[tileIndex];
  if (!drawing.length) {
    // Adopting a seed is one click, which is the whole point of seeding.
    const seed = (tile.seeds || []).find(s => !s.adopted && inside(point, s.points));
    if (seed) {
      seed.adopted = true;
      tile.regions.push({ class: active, points: seed.points });
      renderList(); draw(); return;
    }
  }
  drawing.push(point); draw();
});

canvas.addEventListener("dblclick", () => closePolygon());

function closePolygon() {
  if (drawing.length >= 3) {
    DATA.tiles[tileIndex].regions.push({ class: active, points: drawing.slice() });
  }
  drawing = []; renderList(); draw();
}

document.addEventListener("keydown", e => {
  if (e.key === "Escape") { drawing = []; draw(); return; }
  if (e.key === "Enter") { closePolygon(); return; }
  if (e.key === "ArrowRight") { step(1); return; }
  if (e.key === "ArrowLeft") { step(-1); return; }
  if (/^[0-9]$/.test(e.key)) {
    const index = (parseInt(e.key, 10) + 9) % 10;
    if (DATA.classes[index]) { active = DATA.classes[index].name; renderClasses(); }
  }
});

function step(delta) {
  tileIndex = Math.min(DATA.tiles.length - 1, Math.max(0, tileIndex + delta));
  drawing = []; load();
}
document.getElementById("next").onclick = () => step(1);
document.getElementById("prev").onclick = () => step(-1);

document.getElementById("save").onclick = () => {
  const out = {
    sessionId: DATA.sessionId,
    savedAt: new Date().toISOString(),
    tiles: DATA.tiles.map(t => ({
      slideId: t.slideId, patientId: t.patientId, x: t.x, y: t.y,
      mpp: t.mpp, nativeMpp: t.nativeMpp || t.mpp, tileSize: t.tileSize,
      regions: t.regions,
    })).filter(t => t.regions.length),
  };
  const blob = new Blob([JSON.stringify(out, null, 1)], { type: "application/json" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = DATA.sessionId + ".json";
  link.click();
};

renderClasses(); load();
</script>
</body>
</html>
"""
