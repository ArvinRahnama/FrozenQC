"""Rendering artifact predictions so a human can check them.

Purpose:
    Draw the overlays, thumbnails, crops and confidence maps a study needs, and
    that a reader needs in order to disbelieve the model when it is wrong.

    Two choices are worth stating.

    **The overlay is translucent and the original is always written beside it.**
    A solid mask hides exactly the evidence a reader would use to decide whether
    the mask is right, which makes an overlay that is impossible to disagree
    with -- the least useful kind. The alpha is configurable and the unmodified
    thumbnail is always produced.

    **Uncertain pixels are hatched, not coloured.** They belong to a predicted
    class *and* fall below the confidence floor, and colouring them as their
    class would present a guess with the same weight as a confident answer.
    Hatching says both things at once.

Responsibilities:
    Drawing only. No model, no statistics, no file layout decisions.

Dependencies:
    NumPy, OpenCV, and the artifactseg layer.
"""

from __future__ import annotations

import cv2
import numpy as np

from frozenqc.artifactseg.constants import (
    ARTIFACT_CLASSES,
    CLASS_COLOURS,
    CLASS_LABELS,
    CLASS_NAMES,
    CLASS_TISSUE,
)
from frozenqc.artifactseg.models import ArtifactRegionRecord

# Spacing, in pixels, of the diagonal hatch marking uncertain regions.
_HATCH_SPACING = 7


def classPalette() -> np.ndarray:
    """Return a ``(256, 3)`` ``uint8`` lookup mapping class indices to colours.

    Sized 256 rather than to the class count so an ``IGNORE_INDEX`` of 255, or
    any stray value, indexes into the table instead of raising.
    """
    palette = np.zeros((256, 3), dtype=np.uint8)
    for index, name in enumerate(CLASS_NAMES):
        palette[index] = CLASS_COLOURS[name]
    palette[255] = (255, 255, 255)
    return palette


def overlay(
    image: np.ndarray,
    classMap: np.ndarray,
    alpha: float = 0.45,
    uncertain: np.ndarray | None = None,
    showTissue: bool = False,
    tissue: np.ndarray | None = None,
    palette: np.ndarray | None = None,
    artifactClasses: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Return the image with predicted artifacts drawn over it.

    Args:
        image: ``(H, W, 3)`` ``uint8`` RGB.
        classMap: ``(H, W)`` class indices, same shape or resized to it.
        alpha: Opacity of the overlay.
        uncertain: Optional boolean mask hatched over the result.
        showTissue: Also tint confidently-clean tissue. Off by default: tinting
            the majority class turns the whole image a single colour and hides
            the artifacts, which are the point.
        tissue: Optional boolean mask. When given, nothing is drawn outside it --
            an artifact class predicted over bare glass is a model error, not a
            defect in the section, and colouring it in makes the overlay unusable
            for the one thing it is for.
        palette: ``(256, 3)`` colour lookup. Defaults to this module's
            vocabulary; the unified map passes its own.
        artifactClasses: The ids drawn as findings. Defaults to this module's
            vocabulary.

    Returns:
        An ``(H, W, 3)`` ``uint8`` RGB image.
    """
    height, width = image.shape[:2]
    classes = _fit(classMap, width, height, nearest=True)
    palette = classPalette() if palette is None else palette
    coloured = palette[classes]
    findings = ARTIFACT_CLASSES if artifactClasses is None else artifactClasses
    drawn = np.isin(classes, np.asarray(findings, dtype=classes.dtype))
    if showTissue:
        drawn |= classes == CLASS_TISSUE
    if tissue is not None:
        drawn &= _fit(tissue.astype(np.uint8), width, height, True).astype(bool)
    result = image.astype(np.float32)
    mask = drawn[..., None].astype(np.float32) * alpha
    result = result * (1.0 - mask) + coloured.astype(np.float32) * mask
    output = np.clip(result, 0, 255).astype(np.uint8)
    if uncertain is not None:
        output = hatch(output, _fit(uncertain.astype(np.uint8), width, height, True).astype(bool))
    return output


def artifactOnly(
    classMap: np.ndarray,
    uncertain: np.ndarray | None = None,
    size: tuple[int, int] | None = None,
    tissue: np.ndarray | None = None,
    palette: np.ndarray | None = None,
    artifactClasses: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Return the class map alone, on white, with no tissue underneath.

    The view that answers "what did the model actually say" without the image
    arguing for or against it.

    Args:
        classMap: ``(H, W)`` class indices.
        uncertain: Optional boolean mask hatched over the result.
        size: ``(width, height)`` to render at. Give it for anything whole-slide:
            at the map's own resolution the largest slides here are 961-megapixel
            images that no viewer opens and that cost gigabytes to compose, and
            this is a review picture -- ``maps.npz`` holds the authoritative
            full-resolution data. Nearest-neighbour, so a downsampled label stays
            a label rather than becoming the average of two classes.
        tissue: Optional boolean mask, applied exactly as :func:`overlay` applies
            it: nothing is drawn outside it. Give it whenever the caller has one.
            The sliding window covers the whole slide, so most of its positions
            sit on bare glass that no training tile resembles, and the classes it
            emits there are model error rather than section damage. Those pixels
            are already excluded from every measured statistic, so a picture that
            paints them contradicts the numbers it is filed next to -- on this
            cohort loudly enough to read as a broken model when the measurement
            was sound.
        palette: ``(256, 3)`` colour lookup, as for :func:`overlay`.
        artifactClasses: The ids drawn as findings, as for :func:`overlay`.
    """
    classes = np.asarray(classMap)
    if size is not None:
        classes = _fit(classes, size[0], size[1], nearest=True)
        if uncertain is not None:
            uncertain = _fit(
                np.asarray(uncertain, dtype=np.uint8), size[0], size[1], nearest=True
            ).astype(bool)
        if tissue is not None:
            tissue = _fit(
                np.asarray(tissue, dtype=np.uint8), size[0], size[1], nearest=True
            ).astype(bool)
    palette = classPalette() if palette is None else palette
    canvas = np.full((*classes.shape, 3), 255, dtype=np.uint8)
    findings = ARTIFACT_CLASSES if artifactClasses is None else artifactClasses
    drawn = np.isin(classes, np.asarray(findings, dtype=classes.dtype))
    if tissue is not None:
        drawn &= np.asarray(tissue, dtype=bool)
    canvas[drawn] = palette[classes][drawn]
    if uncertain is not None:
        canvas = hatch(canvas, np.asarray(uncertain, dtype=bool))
    return canvas


def confidenceMap(
    confidence: np.ndarray,
    tissue: np.ndarray | None = None,
    size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Return a colourised confidence map, dark where the model is unsure.

    Rendered through a perceptually ordered colormap so "less sure" reads as
    "less bright" without a legend, and masked to tissue when one is given
    because confidence over bare glass is not a finding.

    Args:
        confidence: ``(H, W)`` ``uint8`` winning probability.
        tissue: Optional boolean tissue mask.
        size: ``(width, height)`` to render at, for the reason given on
            :func:`artifactOnly`. Area-averaged, because confidence is a
            continuous quantity and averaging it is meaningful.
    """
    values = np.asarray(confidence, dtype=np.uint8)
    if size is not None:
        values = _fit(values, size[0], size[1], nearest=False)
        if tissue is not None:
            tissue = _fit(
                np.asarray(tissue, dtype=np.uint8), size[0], size[1], nearest=True
            ).astype(bool)
    coloured = cv2.applyColorMap(values, cv2.COLORMAP_VIRIDIS)
    coloured = cv2.cvtColor(coloured, cv2.COLOR_BGR2RGB)
    if tissue is not None:
        coloured[~np.asarray(tissue, dtype=bool)] = 255
    return coloured


def hatch(
    image: np.ndarray, mask: np.ndarray, colour: tuple[int, int, int] = (30, 30, 30)
) -> np.ndarray:
    """Return the image with a diagonal hatch drawn inside a mask."""
    if not np.asarray(mask).any():
        return image
    height, width = image.shape[:2]
    # Broadcast two 1-D ranges rather than materialising ``np.mgrid``, which
    # builds two int64 arrays the full size of the image: on a 21384 x 44944 map
    # that is 7.16 GiB each, and it raised mid-cohort after the slide had already
    # been segmented. Broadcasting touches the same pixels and allocates only the
    # boolean result.
    rows = np.arange(height, dtype=np.int32).reshape(-1, 1)
    cols = np.arange(width, dtype=np.int32).reshape(1, -1)
    stripes = ((rows + cols) % _HATCH_SPACING) == 0
    result = image.copy()
    result[np.asarray(mask, dtype=bool) & stripes] = colour
    return result


def legend(width: int = 420, rowHeight: int = 26) -> np.ndarray:
    """Return a legend strip naming every artifact class and its colour."""
    classes = [CLASS_NAMES[index] for index in ARTIFACT_CLASSES]
    canvas = np.full((rowHeight * len(classes) + 8, width, 3), 255, dtype=np.uint8)
    for row, name in enumerate(classes):
        y = 4 + row * rowHeight
        cv2.rectangle(canvas, (8, y + 4), (30, y + rowHeight - 6), CLASS_COLOURS[name], -1)
        cv2.rectangle(canvas, (8, y + 4), (30, y + rowHeight - 6), (60, 60, 60), 1)
        cv2.putText(
            canvas,
            CLASS_LABELS[name],
            (40, y + rowHeight - 9),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )
    return canvas


def sideBySide(panels: list[tuple[str, np.ndarray]], height: int = 512) -> np.ndarray:
    """Return labelled panels laid out horizontally at a common height.

    Used for the original / prediction / reference comparisons, where the whole
    value is that the panels are the same region at the same scale.
    """
    rendered = []
    for title, panel in panels:
        image = panel if panel.ndim == 3 else cv2.cvtColor(panel, cv2.COLOR_GRAY2RGB)
        scale = height / max(1, image.shape[0])
        resized = cv2.resize(
            image,
            (max(1, int(round(image.shape[1] * scale))), height),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
        )
        cv2.rectangle(resized, (0, 0), (resized.shape[1] - 1, 26), (255, 255, 255), -1)
        cv2.putText(
            resized, title, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA
        )
        rendered.append(resized)
    return np.hstack(rendered) if rendered else np.zeros((height, 1, 3), dtype=np.uint8)


def regionCrop(
    image: np.ndarray,
    record: ArtifactRegionRecord,
    scale: float,
    padMicrons: float = 60.0,
) -> np.ndarray:
    """Return the image crop around one detected region, with a padded margin.

    Padded because a crop tight to a bounding box shows the artifact and none of
    the tissue it has to be told apart from, which is the comparison a reviewer
    is actually making.
    """
    pad = int(round(padMicrons / max(record.detectedAtMpp, 1e-6)))
    x0 = max(0, int(record.x / scale) - pad)
    y0 = max(0, int(record.y / scale) - pad)
    x1 = min(image.shape[1], int((record.x + record.width) / scale) + pad)
    y1 = min(image.shape[0], int((record.y + record.height) / scale) + pad)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    return image[y0:y1, x0:x1]


def _fit(array: np.ndarray, width: int, height: int, nearest: bool) -> np.ndarray:
    """Resize an array to a target shape if it does not already match."""
    source = np.asarray(array)
    if source.shape[:2] == (height, width):
        return source
    interpolation = cv2.INTER_NEAREST if nearest else cv2.INTER_AREA
    return cv2.resize(source, (width, height), interpolation=interpolation)
