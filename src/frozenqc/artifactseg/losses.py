"""Loss functions for artifact segmentation.

Purpose:
    Provide the losses this problem's class distribution actually calls for, and
    make the weighting a function of measured frequencies rather than a guess.

    **The imbalance here is not where a segmentation problem usually puts it.**
    Measured over 814 slides and 2.09 million tiles, the on-section composition
    is roughly 54% intact tissue and 41% freezing damage, with tear, marking dye,
    dark spot and bubble each under 1%. So the headline artifact class is
    *abundant* -- nearly as common as normal tissue -- while the secondary ones
    span two orders of magnitude below it. A plain cross-entropy would learn ice
    crystal perfectly well and never emit a tear.

    That shape dictates two choices.

    Weights are **inverse square-root** frequency, not inverse frequency. Inverse
    frequency would give a class at 0.3% a weight 180 times that of tissue, and
    the gradient would be dominated by a handful of pixels whose labels are the
    least certain in the set. The square root keeps the rare classes learnable
    without handing them the run.

    The compound is **cross-entropy plus Dice plus focal Tversky**. Cross-entropy
    supplies a stable per-pixel gradient; Dice optimises the overlap the metric
    is actually reported in; focal Tversky, with beta above alpha, buys recall on
    the rare classes at a controlled cost in precision -- which is the right trade
    for a quality-control model, where missing a defect passes bad tissue
    downstream and a false positive only discards good tissue.

    Every loss here honours ``IGNORE_INDEX``. That is not a detail: with sparse
    annotation most pixels of most tiles are unstated, and a loss that counted
    them as a class would train the model to predict that class everywhere.

Responsibilities:
    Loss maths only. No weight estimation policy beyond the stated formula, no
    training loop, no configuration parsing.

Dependencies:
    NumPy, torch (imported lazily), and the artifactseg layer.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from frozenqc.artifactseg.constants import CLASS_COUNT, IGNORE_INDEX
from frozenqc.core.exceptions import ResearchPlatformError

LOSS_CROSS_ENTROPY = "crossEntropy"
LOSS_DICE = "dice"
LOSS_FOCAL = "focal"
LOSS_TVERSKY = "tversky"
LOSS_FOCAL_TVERSKY = "focalTversky"
LOSS_COMPOUND = "compound"

SUPPORTED_LOSSES: tuple[str, ...] = (
    LOSS_COMPOUND,
    LOSS_CROSS_ENTROPY,
    LOSS_DICE,
    LOSS_FOCAL,
    LOSS_TVERSKY,
    LOSS_FOCAL_TVERSKY,
)

# Smoothing added to both numerator and denominator of every overlap ratio. Keeps
# a class absent from a batch at a loss of zero rather than a division by zero,
# which matters constantly here because most tiles contain most classes not at
# all.
_SMOOTH = 1.0


def inverseSqrtWeights(counts: np.ndarray, floor: float = 1.0) -> np.ndarray:
    """Return class weights from measured pixel counts.

    Args:
        counts: ``(CLASS_COUNT,)`` labelled-pixel counts.
        floor: Count substituted for a class with none, so an absent class gets a
            large but finite weight instead of an infinite one.

    Returns:
        A ``(CLASS_COUNT,)`` ``float32`` array normalised to a mean of one, so
        changing the weighting scheme does not also change the effective learning
        rate -- which would confound every comparison between schemes.
    """
    safe = np.maximum(np.asarray(counts, dtype=np.float64), floor)
    weights = 1.0 / np.sqrt(safe)
    weights = weights / weights.mean()
    return weights.astype(np.float32)


def _oneHot(targets: Any, classCount: int, valid: Any) -> Any:
    """Return ``(B, C, H, W)`` one-hot targets with invalid pixels zeroed."""
    import torch

    safe = torch.where(valid, targets, torch.zeros_like(targets))
    encoded = torch.nn.functional.one_hot(safe.long(), classCount)
    encoded = encoded.permute(0, 3, 1, 2).float()
    return encoded * valid.unsqueeze(1).float()


class SegmentationLoss:
    """A compound segmentation loss that ignores unstated pixels.

    Attributes are fixed at construction so the loss used by a run is fully
    described by its configuration record.
    """

    def __init__(
        self,
        name: str,
        classWeights: np.ndarray | None = None,
        crossEntropyWeight: float = 1.0,
        diceWeight: float = 1.0,
        focalTverskyWeight: float = 1.0,
        focalGamma: float = 2.0,
        tverskyAlpha: float = 0.3,
        tverskyBeta: float = 0.7,
        focalTverskyGamma: float = 0.75,
        ignoreIndex: int = IGNORE_INDEX,
        classCount: int = CLASS_COUNT,
    ) -> None:
        """Initialise the loss.

        Args:
            name: One of :data:`SUPPORTED_LOSSES`.
            classWeights: Optional ``(C,)`` per-class weights.
            crossEntropyWeight: Weight of the cross-entropy term in the compound.
            diceWeight: Weight of the Dice term in the compound.
            focalTverskyWeight: Weight of the focal-Tversky term in the compound.
            focalGamma: Focusing exponent for the focal loss.
            tverskyAlpha: Penalty on false positives. Below ``tverskyBeta`` on
                purpose: for quality control, a missed defect is worse than a
                discarded good tile.
            tverskyBeta: Penalty on false negatives.
            focalTverskyGamma: Focusing exponent for focal Tversky. Below 1
                sharpens the focus on hard classes; above 1 softens it.
            ignoreIndex: Label value excluded from every term.
            classCount: Number of classes.

        Raises:
            ResearchPlatformError: If ``name`` is not supported.
        """
        if name not in SUPPORTED_LOSSES:
            raise ResearchPlatformError(
                f"Unknown loss {name!r}; supported: {', '.join(SUPPORTED_LOSSES)}."
            )
        self._name = name
        self._classWeights = classWeights
        self._crossEntropyWeight = crossEntropyWeight
        self._diceWeight = diceWeight
        self._focalTverskyWeight = focalTverskyWeight
        self._focalGamma = focalGamma
        self._tverskyAlpha = tverskyAlpha
        self._tverskyBeta = tverskyBeta
        self._focalTverskyGamma = focalTverskyGamma
        self._ignoreIndex = ignoreIndex
        self._classCount = classCount
        self._weightTensor: Any = None

    @property
    def name(self) -> str:
        """Return the configured loss name."""
        return self._name

    def asFingerprint(self) -> dict[str, object]:
        """Return the loss's identity and parameters, for the experiment record."""
        return {
            "loss": self._name,
            "crossEntropyWeight": self._crossEntropyWeight,
            "diceWeight": self._diceWeight,
            "focalTverskyWeight": self._focalTverskyWeight,
            "focalGamma": self._focalGamma,
            "tverskyAlpha": self._tverskyAlpha,
            "tverskyBeta": self._tverskyBeta,
            "focalTverskyGamma": self._focalTverskyGamma,
            "weighted": self._classWeights is not None,
        }

    def __call__(self, logits: Any, targets: Any) -> Any:
        """Return the scalar loss for one batch.

        Args:
            logits: ``(B, C, H, W)`` raw scores.
            targets: ``(B, H, W)`` class indices, possibly containing the ignore
                index.

        Returns:
            A scalar tensor.
        """
        import torch

        valid = targets != self._ignoreIndex
        if not bool(valid.any()):
            # Every pixel unstated. Returning zero *multiplied by the logits*
            # rather than a bare constant keeps the tensor attached to the graph,
            # so a batch of fully-unannotated tiles contributes nothing without
            # breaking the backward pass.
            return logits.sum() * 0.0
        if self._name == LOSS_CROSS_ENTROPY:
            return self._crossEntropy(logits, targets)
        if self._name == LOSS_FOCAL:
            return self._focal(logits, targets, valid)
        if self._name == LOSS_DICE:
            return self._dice(logits, targets, valid)
        if self._name in (LOSS_TVERSKY, LOSS_FOCAL_TVERSKY):
            focal = self._name == LOSS_FOCAL_TVERSKY
            return self._tversky(logits, targets, valid, focal=focal)
        total = torch.zeros((), device=logits.device, dtype=logits.dtype)
        if self._crossEntropyWeight:
            total = total + self._crossEntropyWeight * self._crossEntropy(logits, targets)
        if self._diceWeight:
            total = total + self._diceWeight * self._dice(logits, targets, valid)
        if self._focalTverskyWeight:
            total = total + self._focalTverskyWeight * self._tversky(
                logits, targets, valid, focal=True
            )
        return total

    def _weights(self, logits: Any) -> Any:
        """Return the class-weight tensor on the right device, built once."""
        import torch

        if self._classWeights is None:
            return None
        if self._weightTensor is None or self._weightTensor.device != logits.device:
            self._weightTensor = torch.as_tensor(
                self._classWeights, dtype=torch.float32, device=logits.device
            )
        return self._weightTensor

    def _crossEntropy(self, logits: Any, targets: Any) -> Any:
        """Return weighted cross-entropy, ignoring unstated pixels."""
        import torch

        return torch.nn.functional.cross_entropy(
            logits,
            targets.long(),
            weight=self._weights(logits),
            ignore_index=self._ignoreIndex,
        )

    def _focal(self, logits: Any, targets: Any, valid: Any) -> Any:
        """Return focal loss, ignoring unstated pixels."""
        import torch

        logProbabilities = torch.log_softmax(logits, dim=1)
        encoded = _oneHot(targets, self._classCount, valid)
        logProbability = (logProbabilities * encoded).sum(dim=1)
        probability = logProbability.exp()
        modulation = (1.0 - probability) ** self._focalGamma
        loss = -modulation * logProbability
        weights = self._weights(logits)
        if weights is not None:
            perPixel = (encoded * weights.view(1, -1, 1, 1)).sum(dim=1)
            loss = loss * perPixel
        return loss[valid].mean()

    def _dice(self, logits: Any, targets: Any, valid: Any) -> Any:
        """Return the soft Dice loss, macro-averaged over present classes.

        Averaged over the classes actually present in the batch rather than over
        all of them. Including absent classes would add a constant near zero to
        every batch and make the loss look better the fewer classes a batch
        contains, which is precisely backwards.
        """
        import torch

        probabilities = torch.softmax(logits, dim=1) * valid.unsqueeze(1)
        encoded = _oneHot(targets, self._classCount, valid)
        dims = (0, 2, 3)
        intersection = (probabilities * encoded).sum(dim=dims)
        totals = probabilities.sum(dim=dims) + encoded.sum(dim=dims)
        dice = (2.0 * intersection + _SMOOTH) / (totals + _SMOOTH)
        present = encoded.sum(dim=dims) > 0
        if not bool(present.any()):
            return torch.zeros((), device=logits.device, dtype=logits.dtype)
        return 1.0 - dice[present].mean()

    def _tversky(self, logits: Any, targets: Any, valid: Any, focal: bool) -> Any:
        """Return the Tversky or focal-Tversky loss over present classes."""
        import torch

        probabilities = torch.softmax(logits, dim=1) * valid.unsqueeze(1)
        encoded = _oneHot(targets, self._classCount, valid)
        dims = (0, 2, 3)
        truePositive = (probabilities * encoded).sum(dim=dims)
        falsePositive = (probabilities * (1.0 - encoded)).sum(dim=dims)
        falseNegative = ((1.0 - probabilities) * encoded).sum(dim=dims)
        index = (truePositive + _SMOOTH) / (
            truePositive
            + self._tverskyAlpha * falsePositive
            + self._tverskyBeta * falseNegative
            + _SMOOTH
        )
        loss = 1.0 - index
        if focal:
            loss = loss**self._focalTverskyGamma
        present = encoded.sum(dim=dims) > 0
        if not bool(present.any()):
            return torch.zeros((), device=logits.device, dtype=logits.dtype)
        return loss[present].mean()
