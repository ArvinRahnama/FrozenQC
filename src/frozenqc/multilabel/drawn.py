"""Drawing routines the model needs beyond the inherited ones."""

from __future__ import annotations

import cv2
import numpy as np

from frozenqc.artifactseg.constants import CLASS_COMPRESSION, CLASS_FOLD, CLASS_STAIN_DEFECT
from frozenqc.artifactseg.synthetic.base import (
    coherentNoise,
    feather,
    fromOpticalDensity,
    fromStainConcentrations,
    stainConcentrations,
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


class SqueezeGenerator:
    """Draws compression as tissue that is actually squeezed.

    The inherited generator labels every place it moved, but tissue that has merely
    moved looks normal. Here a band is shortened along one direction, so nuclei in it
    are flattened and packed, and only the shortened part is labelled.
    """

    name = "compression.squeezedBand"
    classIndex = CLASS_COMPRESSION

    def __init__(self, mpp: float) -> None:
        self._mpp = mpp

    def draw(
        self, image: np.ndarray, tissue: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Composite one squeezed band into ``image``."""
        side = image.shape[0]
        width = float(np.exp(rng.uniform(np.log(80.0), np.log(700.0)))) / self._mpp
        # The tissue outside gives way to feed the band, so the band has to leave some.
        width = min(width, 0.3 * side)
        strength = float(rng.uniform(0.45, 1.0))
        angle = float(rng.uniform(0.0, np.pi))
        axis = np.arange(side, dtype=np.float32) - side / 2.0
        x, y = np.meshgrid(axis, axis)
        across = x * np.cos(angle) + y * np.sin(angle)
        half = side / 2.0 * (abs(np.cos(angle)) + abs(np.sin(angle)))
        centre = float(rng.uniform(-0.3, 0.3)) * side
        wobble = (coherentNoise((side, side), side * 1.0, rng, octaves=1) - 0.5) * width * 0.4

        def profile(position: np.ndarray) -> np.ndarray:
            """How much more source tissue a pixel of the band holds."""
            return strength * np.exp(-(((position - centre) / width * 2.0) ** 4))

        # Displacement is the running sum of the squeeze. A slight, even stretch over the
        # whole view brings it back to zero at both borders. Without that the band would
        # need tissue from outside, and whatever stood in for it would give the drawing away.
        reach = np.linspace(-half, half, 801)
        pulled = np.cumsum(profile(reach)) * (reach[1] - reach[0])
        stretch = pulled[-1] / (2.0 * half)
        pulled -= stretch * (reach + half)
        shift = np.interp(across + wobble, reach, pulled).astype(np.float32)
        squeeze = profile(across + wobble) - stretch
        column, row = np.meshgrid(np.arange(side, dtype=np.float32), np.arange(side, dtype=np.float32))
        warped = cv2.remap(
            image,
            (column + shift * np.cos(angle)).astype(np.float32),
            (row + shift * np.sin(angle)).astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        # The same tissue on less area is denser.
        density = toOpticalDensity(warped) * (1.0 + 0.45 * squeeze.clip(0.0)[..., None])
        affected = (squeeze > 0.2) & tissue
        return fromOpticalDensity(density), affected, {"widthMicrons": width * self._mpp, "strength": strength}


class VisibleStainDefectGenerator:
    """Draws regional staining failures that are strong enough to see.

    The inherited generator often draws a change of a few percent and labels it all
    the same.
    """

    name = "stainDefect.visibleRegion"
    classIndex = CLASS_STAIN_DEFECT

    def __init__(self, mpp: float) -> None:
        self._mpp = mpp

    def draw(
        self, image: np.ndarray, tissue: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Composite a region stained too strongly, too weakly, or by one stain only."""
        side = image.shape[0]
        region = coherentNoise((side, side), side / 1.6, rng)
        affected = (region >= float(np.quantile(region, 1.0 - rng.uniform(0.2, 0.85)))) & tissue
        if not affected.any():
            return image, np.zeros(tissue.shape, dtype=bool), {}
        strong = float(rng.uniform(1.55, 2.3))
        weak = float(rng.uniform(0.2, 0.55))
        normal = float(rng.uniform(0.85, 1.15))
        gains = [(strong, strong), (weak, weak), (weak, normal), (normal, weak), (strong, normal), (normal, strong)][
            int(rng.integers(6))
        ]
        density = toOpticalDensity(image)
        changed = fromStainConcentrations(stainConcentrations(density) * np.array(gains, dtype=np.float32))
        alpha = feather(affected, max(3.0, float(rng.uniform(20.0, 120.0)) / self._mpp))[..., None]
        result = fromOpticalDensity(density * (1.0 - alpha) + changed * alpha)
        return result, affected, {"haematoxylinGain": gains[0], "eosinGain": gains[1]}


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
