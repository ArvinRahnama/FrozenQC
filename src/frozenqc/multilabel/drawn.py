"""Two drawing routines the multi-zoom model needs beyond the inherited ones."""

from __future__ import annotations

import cv2
import numpy as np

from frozenqc.artifactseg.constants import CLASS_FOLD
from frozenqc.artifactseg.synthetic.base import (
    coherentNoise,
    feather,
    fromOpticalDensity,
    toOpticalDensity,
)
from frozenqc.artifactseg.synthetic.freezing import IceCrystalGenerator
from frozenqc.artifactseg.synthetic.mechanical import FoldGenerator

_FOLD_MICRONS = (25.0, 500.0)
_INHERITED_SHARE = 0.25


class OverlapFoldGenerator:
    """Draws a fold as a sharp-edged strip of doubled or tripled tissue.

    The inherited generator thins the fold towards its edges and always fits it
    into the tile. Folds on real frozen sections end abruptly, are evenly dark, and
    in a close view can fill the picture so that one edge, or none, is in sight.
    One draw in four still uses the inherited look, for variety.
    """

    name = "fold.overlapStrip"
    classIndex = CLASS_FOLD

    def __init__(self, mpp: float) -> None:
        self._mpp = mpp
        self._inherited = FoldGenerator(mpp)

    def draw(
        self, image: np.ndarray, tissue: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Composite one fold into ``image``."""
        if rng.random() < _INHERITED_SHARE:
            return self._inherited.draw(image, tissue, rng)
        side = image.shape[0]
        width = float(np.exp(rng.uniform(*np.log(_FOLD_MICRONS))))
        half = max(1.0, width / self._mpp / 2.0)
        angle = float(rng.uniform(0.0, np.pi))
        reach = min(half, side * 0.5) + side * 0.3
        offset = float(rng.uniform(-reach, reach))
        axis = np.arange(side, dtype=np.float32) - side / 2.0
        x, y = np.meshgrid(axis, axis)
        along = y * np.cos(angle) - x * np.sin(angle)
        bend = float(rng.normal(0.0, 0.12)) * along**2 / side
        across = np.abs(x * np.cos(angle) + y * np.sin(angle) - offset - bend)
        # The strip varies in width along its length and may end inside the view.
        wobble = cv2.resize(coherentNoise((1, 64), 12.0, rng), (side * 2, 1))[0]
        position = np.clip(along + side, 0, side * 2 - 1).astype(np.int32)
        local = half * (0.75 + 0.5 * wobble[position])
        if rng.random() < 0.4:
            end = float(rng.uniform(-0.2, 0.45)) * side
            local = local * np.sqrt(np.clip((end - along) / max(half * 2.0, side * 0.05), 0.0, 1.0))
        strip = (across <= local) & tissue
        if not strip.any():
            return image, np.zeros(tissue.shape, dtype=bool), {}
        alpha = feather(strip, float(rng.uniform(0.5, 1.5))) * float(rng.uniform(0.65, 1.05))
        density = toOpticalDensity(image)
        extra = np.zeros_like(density)
        layers = 1 if rng.random() < 0.5 else 2
        for _ in range(layers):
            # Other tissue of the same section, so the layers do not line up.
            other = np.rot90(density, int(rng.integers(1, 4)))
            extra += other[:, ::-1] if rng.random() < 0.5 else other
        if rng.random() < 0.5:
            # Stacked tissue is too thick to be in focus throughout.
            extra = cv2.GaussianBlur(extra, (0, 0), max(0.4, float(rng.uniform(0.5, 2.5)) / self._mpp))
        result = fromOpticalDensity(density + extra * alpha[..., None])
        return result, strip, {"widthMicrons": width, "layers": float(layers)}


class TracedIceCrystalGenerator(IceCrystalGenerator):
    """The inherited ice generator, reporting the single voids it drew.

    The voids are drawn onto one canvas instead of one mask each. In a wide view a
    field holds thousands, and a mask per void took seconds.
    """

    def __init__(self, mpp: float) -> None:
        super().__init__(mpp)
        self.lastVoids: np.ndarray | None = None

    def _vacuoles(  # type: ignore[override]
        self,
        shape: tuple[int, int],
        field: np.ndarray,
        radius: float,
        packing: float,
        elongation: float,
        axis: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Draw the voids of one field and keep them."""
        canvas = np.zeros(shape, dtype=np.uint8)
        ys, xs = np.nonzero(field)
        if xs.size:
            count = int(np.clip(xs.size * packing / (np.pi * radius**2 * elongation), 1, 40_000))
            picks = rng.integers(0, xs.size, count)
            corners = 11
            theta = np.linspace(0.0, 2.0 * np.pi, corners, endpoint=False)
            walk = rng.normal(0.0, 1.0, (count, corners))
            walk = 0.25 * np.roll(walk, 1, 1) + 0.5 * walk + 0.25 * np.roll(walk, -1, 1)
            walk /= np.abs(walk).max(axis=1, keepdims=True) + 1e-6
            size = radius * rng.uniform(0.45, 1.7, (count, 1))
            radii = size * (1.0 + rng.uniform(0.45, 0.8, (count, 1)) * walk).clip(0.25, 2.0)
            turn = axis + rng.normal(0.0, 0.25, (count, 1))
            a, b = radii * np.cos(theta) * elongation, radii * np.sin(theta)
            points = np.stack(
                [
                    a * np.cos(turn) - b * np.sin(turn) + xs[picks, None],
                    a * np.sin(turn) + b * np.cos(turn) + ys[picks, None],
                ],
                axis=-1,
            )
            # Four fractional bits keep voids of one or two pixels from vanishing.
            for polygon in np.round(points * 16).astype(np.int32):
                cv2.fillPoly(canvas, [polygon], 1, shift=4)
        self.lastVoids = canvas.astype(bool) & field
        return self.lastVoids
