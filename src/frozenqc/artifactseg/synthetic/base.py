"""Shared physics and geometry for synthetic artifact generation.

Purpose:
    Give every generator the same small set of correct primitives, so realism is
    decided once rather than re-improvised per artifact.

    The important one is optical density. A brightfield H&E image is a
    transmission image: intensity falls exponentially with how much stained
    material the light passed through (Beer-Lambert). So the physically right way
    to add material -- a fold laying tissue over tissue, dye soaking into a
    margin, blood pooling -- is to *add optical density*, not to darken RGB.
    Darkening RGB desaturates towards grey; adding OD keeps the stain's hue and
    deepens it, which is what real stacked tissue looks like. Every generator
    composites in OD for that reason.

    The second is that "empty" is not white. Where a section has a hole, the
    light passes through bare glass and mountant, which in these scans is a
    specific slightly-blue off-white that differs per slide and per scanner. Ice
    crystals and tears therefore take their fill colour from the *same tile's own
    background pixels* rather than from a constant. Filling with pure white is
    the single most obvious tell in a simulated hole, and it teaches a model to
    detect the constant instead of the defect.

    The third is that nothing in histology has a hard edge. Every mask these
    generators produce is feathered before compositing, and the feather radius is
    randomised, so the model cannot learn "artifact = sharp boundary".

Responsibilities:
    Pure NumPy and OpenCV maths: optical density, glass estimation, coherent
    noise, irregular shapes, feathering. No slide access, no class decisions and
    no compositing policy.

Dependencies:
    NumPy, OpenCV, and the artifactseg/normalization layers.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import cv2
import numpy as np

from frozenqc.normalization.constants import MACENKO_REFERENCE_STAINS, MAX_INTENSITY

# Assumed illumination intensity. 255 is the convention the normalization layer
# already uses, so optical densities computed here and there are comparable.
BACKGROUND_INTENSITY: float = MAX_INTENSITY

# Optical density below which a pixel carries no stain worth speaking of. Used to
# separate glass from tissue when a caller has not supplied a mask.
_GLASS_OD = 0.15

# Canonical haematoxylin and eosin optical-density vectors, RGB order, taken from
# the normalization layer so the two cannot drift apart.
HAEMATOXYLIN_OD: np.ndarray = np.asarray(
    [row[0] for row in MACENKO_REFERENCE_STAINS], dtype=np.float32
)
EOSIN_OD: np.ndarray = np.asarray([row[1] for row in MACENKO_REFERENCE_STAINS], dtype=np.float32)

# The two stain vectors as a basis, and its pseudo-inverse, computed once.
# Both are constants; deriving them per call put a matrix inversion inside
# every stain-defect draw and every augmented tile.
STAIN_BASIS: np.ndarray = np.stack([HAEMATOXYLIN_OD, EOSIN_OD])
STAIN_PSEUDO_INVERSE: np.ndarray = np.linalg.pinv(STAIN_BASIS.T).T.astype(np.float32)


@runtime_checkable
class SyntheticArtifact(Protocol):
    """Draws one artifact class into a clean tile.

    A generator never decides *whether* it runs, only what it draws when asked.
    Selection, frequency and co-occurrence belong to the compositor, so a
    generator stays a pure, individually testable piece of image maths.
    """

    @property
    def name(self) -> str:
        """Return the canonical generator name, recorded in every recipe."""

    @property
    def classIndex(self) -> int:
        """Return the class this generator produces."""

    def draw(
        self, image: np.ndarray, tissue: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Composite one instance of this artifact into ``image``.

        Args:
            image: An ``(H, W, 3)`` ``uint8`` RGB tile of clean tissue.
            tissue: An ``(H, W)`` boolean mask of where the tissue is. Generators
                use it to place themselves plausibly -- a fold cannot occur off
                the section, and marking dye sits at its margin.
            rng: The seeded generator. Every random draw must come from here and
                nowhere else, or the tile cannot be reproduced from its recipe.

        Returns:
            The modified image, an ``(H, W)`` boolean mask of the pixels the
            artifact now occupies, and the parameters that produced it.
        """


def toOpticalDensity(image: np.ndarray) -> np.ndarray:
    """Return the ``(H, W, 3)`` optical density of an RGB tile.

    Args:
        image: An ``(H, W, 3)`` ``uint8`` RGB tile.

    Returns:
        A ``float32`` array of ``-log((I + 1) / Io)``, image-shaped. The ``+1``
        keeps a black pixel finite and matches the normalization layer's
        convention exactly, so densities are comparable between the two.
    """
    return -np.log((image.astype(np.float32) + 1.0) / BACKGROUND_INTENSITY)


def fromOpticalDensity(density: np.ndarray) -> np.ndarray:
    """Return the ``uint8`` RGB tile for an image-shaped optical density.

    The exponent is clipped before it is taken rather than the intensity after,
    so a strongly negative density cannot overflow to infinity on the way -- the
    same reasoning, and the same fix, as the stain reconstruction path.
    """
    maxExponent = float(np.log(MAX_INTENSITY / BACKGROUND_INTENSITY))
    exponent = np.clip(-density, None, maxExponent)
    intensities = BACKGROUND_INTENSITY * np.exp(exponent)
    return np.clip(intensities, 0.0, MAX_INTENSITY).astype(np.uint8)


def tissueMaskOf(image: np.ndarray) -> np.ndarray:
    """Return a boolean tissue mask for a tile, by optical density.

    A fallback for callers that have no mask to hand. Deliberately simple and
    deliberately not Otsu: a tile that is entirely tissue has no bimodality for
    Otsu to find, and it would split the tissue in half rather than returning all
    of it.
    """
    density = toOpticalDensity(image).mean(axis=2)
    return density > _GLASS_OD


def estimateGlassColour(image: np.ndarray, tissue: np.ndarray) -> np.ndarray:
    """Return the tile's own bare-glass colour as a ``(3,)`` ``float32`` RGB.

    Taken as the median of the non-tissue pixels, which is robust to the dust and
    debris that sit on the glass. Where a tile is entirely tissue there is no
    glass to sample, so the brightest percentile of the tile stands in -- still
    the tile's own illumination and white balance, which is the point.
    """
    glass = image[~tissue]
    if glass.shape[0] >= 32:
        return np.median(glass.astype(np.float32), axis=0)
    flat = image.reshape(-1, 3).astype(np.float32)
    brightness = flat.mean(axis=1)
    cutoff = np.percentile(brightness, 99.0)
    brightest = flat[brightness >= cutoff]
    if brightest.shape[0] == 0:
        return np.asarray([MAX_INTENSITY] * 3, dtype=np.float32)
    return brightest.mean(axis=0)


def coherentNoise(
    shape: tuple[int, int], scale: float, rng: np.random.Generator, octaves: int = 3
) -> np.ndarray:
    """Return smooth, spatially correlated noise in ``[0, 1]``.

    Built by upsampling small random grids and summing them at halving amplitude,
    which gives value noise with the multi-scale character real tissue texture
    has, for a fraction of the cost of a true Perlin implementation.

    Args:
        shape: ``(height, width)`` of the field.
        scale: Approximate feature size in pixels for the coarsest octave.
        rng: Seeded generator.
        octaves: How many halvings of feature size to sum.

    Returns:
        A ``float32`` field normalised to ``[0, 1]``.
    """
    height, width = shape
    field = np.zeros((height, width), dtype=np.float32)
    amplitude = 1.0
    total = 0.0
    for octave in range(max(1, octaves)):
        step = max(2, int(scale / (2**octave)))
        smallHeight = max(2, height // step + 2)
        smallWidth = max(2, width // step + 2)
        grid = rng.random((smallHeight, smallWidth)).astype(np.float32)
        upsampled = cv2.resize(grid, (width, height), interpolation=cv2.INTER_CUBIC)
        field += amplitude * upsampled
        total += amplitude
        amplitude *= 0.5
    field /= max(total, 1e-6)
    lowest = float(field.min())
    span = float(field.max()) - lowest
    return (field - lowest) / span if span > 1e-6 else np.zeros_like(field)


def irregularBlob(
    shape: tuple[int, int],
    centre: tuple[int, int],
    radius: float,
    rng: np.random.Generator,
    roughness: float = 0.35,
    elongation: float = 1.0,
    angle: float = 0.0,
    vertices: int = 24,
) -> np.ndarray:
    """Return a filled irregular closed shape as a boolean mask.

    The radius is modulated around the circle by a smoothed random walk, so the
    outline wanders the way a real vacuole or stain blob does instead of being a
    polygon with visible corners. Nothing in tissue is convex, and a model given
    convex training artifacts learns convexity.

    Args:
        shape: ``(height, width)`` of the mask.
        centre: ``(x, y)`` centre.
        radius: Mean radius in pixels.
        rng: Seeded generator.
        roughness: Relative amplitude of the radius modulation.
        elongation: Ratio of the long to the short axis.
        angle: Orientation of the long axis, in radians.
        vertices: Number of outline points.

    Returns:
        An ``(H, W)`` boolean mask.
    """
    count = max(8, vertices)
    theta = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    # Wrap-around smoothing so the outline closes without a seam.
    walk = rng.normal(0.0, 1.0, count).astype(np.float32)
    kernel = np.asarray([0.25, 0.5, 0.25], dtype=np.float32)
    for _ in range(3):
        walk = np.convolve(np.concatenate([walk[-2:], walk, walk[:2]]), kernel, mode="same")[
            2:-2
        ]
    spread = float(np.abs(walk).max())
    walk = walk / spread if spread > 1e-6 else walk
    radii = radius * (1.0 + roughness * walk)
    radii = np.clip(radii, radius * 0.25, radius * 2.0)
    xs = radii * np.cos(theta) * elongation
    ys = radii * np.sin(theta)
    rotatedX = xs * np.cos(angle) - ys * np.sin(angle) + centre[0]
    rotatedY = xs * np.sin(angle) + ys * np.cos(angle) + centre[1]
    points = np.stack([rotatedX, rotatedY], axis=1).astype(np.int32)
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(mask, [points], 1)
    return mask.astype(bool)


def wanderingPath(
    shape: tuple[int, int], rng: np.random.Generator, steps: int = 24, curvature: float = 0.35
) -> np.ndarray:
    """Return an ``(N, 2)`` ``int32`` path wandering across the tile.

    Used for tears, hairs and fold axes. The heading turns by a bounded random
    amount at each step rather than the position being perturbed, which produces
    a smooth curve with persistent direction instead of a jitter.
    """
    height, width = shape
    edge = int(rng.integers(0, 4))
    if edge == 0:
        start = np.asarray([rng.uniform(0, width), 0.0])
        heading = np.pi / 2
    elif edge == 1:
        start = np.asarray([rng.uniform(0, width), float(height)])
        heading = -np.pi / 2
    elif edge == 2:
        start = np.asarray([0.0, rng.uniform(0, height)])
        heading = 0.0
    else:
        start = np.asarray([float(width), rng.uniform(0, height)])
        heading = np.pi
    heading += float(rng.uniform(-0.6, 0.6))
    stepLength = float(max(height, width)) / max(4, steps) * 1.4
    points = [start]
    position = start.copy()
    for _ in range(max(4, steps)):
        heading += float(rng.normal(0.0, curvature))
        position = position + stepLength * np.asarray([np.cos(heading), np.sin(heading)])
        points.append(position.copy())
        if not (-width <= position[0] <= 2 * width and -height <= position[1] <= 2 * height):
            break
    return np.stack(points).astype(np.int32)


def feather(mask: np.ndarray, radius: float) -> np.ndarray:
    """Return a soft ``float32`` alpha in ``[0, 1]`` from a boolean mask.

    A Gaussian blur of the hard mask. The radius is the caller's to randomise --
    every artifact in a real section has a transition zone, and a constant one is
    itself a learnable tell.
    """
    if radius <= 0.0:
        return mask.astype(np.float32)
    kernel = int(max(3, round(radius * 3) | 1))
    blurred = cv2.GaussianBlur(mask.astype(np.float32), (kernel, kernel), radius)
    return np.clip(blurred, 0.0, 1.0)


def compositeDensity(
    image: np.ndarray, addedDensity: np.ndarray, alpha: np.ndarray
) -> np.ndarray:
    """Add optical density to a tile through a soft alpha.

    Args:
        image: ``(H, W, 3)`` ``uint8`` RGB.
        addedDensity: ``(H, W, 3)`` optical density to add.
        alpha: ``(H, W)`` coverage in ``[0, 1]``.

    Returns:
        The composited ``uint8`` tile.
    """
    density = toOpticalDensity(image)
    return fromOpticalDensity(density + addedDensity * alpha[..., None])


def compositeColour(
    image: np.ndarray, colour: np.ndarray, alpha: np.ndarray
) -> np.ndarray:
    """Blend a flat colour into a tile through a soft alpha, in intensity space.

    Used only where the artifact *replaces* what was there rather than adding to
    it -- a hole shows glass, it does not show glass plus tissue. Everything that
    adds material must use :func:`compositeDensity` instead.
    """
    blended = image.astype(np.float32) * (1.0 - alpha[..., None]) + colour * alpha[..., None]
    return np.clip(blended, 0.0, MAX_INTENSITY).astype(np.uint8)


def stainDensity(
    haematoxylin: np.ndarray | float, eosin: np.ndarray | float
) -> np.ndarray:
    """Return the ``(..., 3)`` optical density of given H and E concentrations.

    Lets a generator ask for "more eosin here" and get the right colour shift for
    free, rather than picking an RGB by eye.
    """
    h = np.asarray(haematoxylin, dtype=np.float32)[..., None]
    e = np.asarray(eosin, dtype=np.float32)[..., None]
    return h * HAEMATOXYLIN_OD + e * EOSIN_OD


def stainConcentrations(density: np.ndarray) -> np.ndarray:
    """Project an image-shaped optical density onto haematoxylin and eosin.

    Args:
        density: An ``(H, W, 3)`` optical density.

    Returns:
        An ``(H, W, 2)`` array of per-pixel stain concentrations.
    """
    return density @ STAIN_PSEUDO_INVERSE


def fromStainConcentrations(concentrations: np.ndarray) -> np.ndarray:
    """Return the optical density of image-shaped stain concentrations."""
    return concentrations @ STAIN_BASIS


def displace(image: np.ndarray, flowX: np.ndarray, flowY: np.ndarray) -> np.ndarray:
    """Remap a tile by a per-pixel displacement field.

    Args:
        image: ``(H, W, 3)`` ``uint8`` RGB.
        flowX: ``(H, W)`` ``float32`` x displacement in pixels.
        flowY: ``(H, W)`` ``float32`` y displacement in pixels.

    Returns:
        The warped tile, edges held rather than wrapped so no tissue teleports
        across the tile.
    """
    height, width = image.shape[:2]
    gridX, gridY = np.meshgrid(
        np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
    )
    return cv2.remap(
        image,
        gridX + flowX,
        gridY + flowY,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
