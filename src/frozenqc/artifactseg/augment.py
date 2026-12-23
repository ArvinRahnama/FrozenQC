"""Train-time augmentation for the artifact model.

Purpose:
    Vary the training tiles in ways that leave every label still true.

    **Segmentation augmentation for an artifact model is unusually constrained,
    and the constraint is not squeamishness.** Most of the transforms a general
    vision pipeline reaches for *are themselves artifact classes here*. Blur a
    tile and it becomes out-of-focus, but its labels still say ``tissue``. Apply
    an elastic warp and it becomes compression. Shift the hue and it becomes a
    staining defect. Add JPEG artifacts and the high-frequency statistics that
    separate sharp from soft move. Each of those teaches the model that the
    class it was built to detect is actually normal -- the exact failure the
    clean-tile miner exists to prevent, reintroduced one layer later.

    So the transforms here divide into three groups, and the division is the
    content of this module:

    *Free.* Flips and quarter-turns. A section has no canonical orientation, so
    these are exactly label-preserving and can be applied always.

    *Bounded.* Scale, small rotation, brightness, contrast and stain-concentration
    jitter. Each is safe within a range and becomes a class outside it, so each
    carries an explicit limit and a note on which class it would otherwise
    manufacture.

    *Excluded.* Blur, elastic deformation, hue rotation, added noise, compression
    simulation and cutout. Named in :data:`EXCLUDED_TRANSFORMS` with the class
    each would forge, so that "we did not use them" is a recorded decision rather
    than an oversight.

Responsibilities:
    Pure image and mask transforms. No sampling policy, no training.

Dependencies:
    NumPy, OpenCV, and the artifactseg layer.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from frozenqc.artifactseg.constants import IGNORE_INDEX
from frozenqc.artifactseg.synthetic.base import (
    fromOpticalDensity,
    fromStainConcentrations,
    stainConcentrations,
    toOpticalDensity,
)

# Transforms deliberately not used, and the class each would counterfeit. Kept as
# data so the reproducibility report can print it, and so a future contributor
# adding one has to delete a line that says why not.
EXCLUDED_TRANSFORMS: dict[str, str] = {
    "gaussianBlur": "manufactures outOfFocus while the labels still say tissue",
    "motionBlur": "manufactures outOfFocus, and no motion occurs in a static scan",
    "elasticDeformation": "manufactures compression and, at strength, tear",
    "gridDistortion": "manufactures compression",
    "hueRotation": "manufactures markingDye and stainDefect",
    "gaussianNoise": "raises the high-frequency floor the focus classes depend on",
    "jpegCompression": "alters exactly the statistics that separate sharp from soft",
    "cutout": "manufactures tear with no corresponding label",
    "randomErasing": "manufactures tear or foreignObject with no corresponding label",
}


@dataclass(frozen=True, slots=True)
class AugmentationPolicy:
    """Which bounded transforms to apply, and how far.

    Every bound is the point at which the transform starts producing a class of
    its own, taken deliberately conservatively -- the cost of an over-cautious
    bound is a slightly less varied training set, and the cost of a loose one is
    a model taught that its own target class is normal.

    Attributes:
        flip: Apply horizontal and vertical flips. Free.
        quarterTurns: Apply 90-degree rotations. Free.
        rotationDegrees: Maximum free rotation. Small: a large rotation needs
            interpolation over the whole tile, which softens it, which is
            out-of-focus by another route.
        scaleJitter: Maximum relative scale change. Bounded because scaling up
            interpolates (softening) and scaling down aliases, and because the
            physical size of an ice crystal is part of what defines it -- scale a
            tile by two and its crystals leave the size range the class means.
        brightnessJitter: Maximum additive shift, as a fraction of full range.
        contrastJitter: Maximum multiplicative contrast change.
        stainJitter: Maximum relative perturbation of haematoxylin and eosin
            concentrations, applied independently. This is the one colour
            transform that is safe, because it moves along the axes real staining
            varies on rather than off them -- but past roughly 0.25 it becomes
            indistinguishable from the stainDefect class.
        probability: Chance of applying each bounded transform.
    """

    flip: bool = True
    quarterTurns: bool = True
    rotationDegrees: float = 12.0
    scaleJitter: float = 0.12
    brightnessJitter: float = 0.10
    contrastJitter: float = 0.12
    stainJitter: float = 0.18
    probability: float = 0.5


class TileAugmenter:
    """Applies the permitted transforms to an image and its label map together."""

    def __init__(self, policy: AugmentationPolicy) -> None:
        """Initialise the augmenter.

        Args:
            policy: Which transforms to apply and their bounds.
        """
        self._policy = policy

    @property
    def policy(self) -> AugmentationPolicy:
        """Return the policy in force, so a run record can state it."""
        return self._policy

    def apply(
        self, image: np.ndarray, labels: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return an augmented image and its correspondingly transformed labels.

        Args:
            image: ``(H, W, 3)`` ``uint8`` RGB.
            labels: ``(H, W)`` ``uint8`` class indices.
            rng: Seeded generator.

        Returns:
            The transformed pair. Geometric transforms are applied to both;
            photometric transforms to the image alone. Label interpolation is
            always nearest neighbour, and any pixel rotated in from outside the
            tile becomes :data:`IGNORE_INDEX` rather than a class -- inventing a
            border of background would teach a slide edge that is not there.
        """
        policy = self._policy
        if policy.flip:
            if rng.random() < 0.5:
                image, labels = image[:, ::-1], labels[:, ::-1]
            if rng.random() < 0.5:
                image, labels = image[::-1], labels[::-1]
        if policy.quarterTurns:
            turns = int(rng.integers(0, 4))
            if turns:
                image = np.rot90(image, turns)
                labels = np.rot90(labels, turns)
        image = np.ascontiguousarray(image)
        labels = np.ascontiguousarray(labels)

        wantsAffine = policy.rotationDegrees > 0 or policy.scaleJitter > 0
        if wantsAffine and rng.random() < policy.probability:
            image, labels = self._affine(image, labels, rng)
        if policy.stainJitter > 0 and rng.random() < policy.probability:
            image = self._jitterStain(image, rng)
        wantsTone = policy.brightnessJitter > 0 or policy.contrastJitter > 0
        if wantsTone and rng.random() < policy.probability:
            image = self._jitterTone(image, rng)
        return image, labels

    def _affine(
        self, image: np.ndarray, labels: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Rotate and scale image and labels about the tile centre."""
        policy = self._policy
        height, width = image.shape[:2]
        angle = float(rng.uniform(-policy.rotationDegrees, policy.rotationDegrees))
        scale = 1.0 + float(rng.uniform(-policy.scaleJitter, policy.scaleJitter))
        matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, scale)
        warpedImage = cv2.warpAffine(
            image,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        # Labels are filled with IGNORE outside the source, not reflected: a
        # reflected label is a claim about tissue that was never there.
        warpedLabels = cv2.warpAffine(
            labels,
            matrix,
            (width, height),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=IGNORE_INDEX,
        )
        return warpedImage, warpedLabels

    def _jitterStain(self, image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Perturb haematoxylin and eosin concentrations independently.

        Done in optical-density space against the canonical stain vectors, so the
        result stays on the manifold real H&E variation lives on. A perturbation
        in RGB would leave it, and leaving it is what makes a colour jitter look
        like a staining defect.
        """
        amount = self._policy.stainJitter
        haematoxylin = 1.0 + float(rng.uniform(-amount, amount))
        eosin = 1.0 + float(rng.uniform(-amount, amount))
        scaled = stainConcentrations(toOpticalDensity(image)) * np.asarray(
            [haematoxylin, eosin], dtype=np.float32
        )
        return fromOpticalDensity(fromStainConcentrations(scaled))

    def _jitterTone(self, image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Apply a bounded brightness and contrast change."""
        policy = self._policy
        brightness = float(rng.uniform(-policy.brightnessJitter, policy.brightnessJitter)) * 255.0
        contrast = 1.0 + float(rng.uniform(-policy.contrastJitter, policy.contrastJitter))
        adjusted = (image.astype(np.float32) - 128.0) * contrast + 128.0 + brightness
        return np.clip(adjusted, 0.0, 255.0).astype(np.uint8)


def describePolicy(policy: AugmentationPolicy) -> dict[str, object]:
    """Return the policy and the exclusions as one record, for the report.

    Both halves in one place because a methods section that lists what was
    applied and omits what was deliberately not applied is the less useful half
    of the description.
    """
    return {
        "applied": {
            "flip": policy.flip,
            "quarterTurns": policy.quarterTurns,
            "rotationDegrees": policy.rotationDegrees,
            "scaleJitter": policy.scaleJitter,
            "brightnessJitter": policy.brightnessJitter,
            "contrastJitter": policy.contrastJitter,
            "stainJitter": policy.stainJitter,
            "probability": policy.probability,
        },
        "excluded": dict(EXCLUDED_TRANSFORMS),
    }
