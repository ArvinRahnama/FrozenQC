"""Losses for independent, partly unknown masks."""

from __future__ import annotations

import torch
import torch.nn.functional as functional
from torch import nn

from frozenqc.multilabel.taxonomy import CHANNEL_COUNT, TARGET_COUNT, hiddenBits


def unpack(targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split packed ``(B, H, W, 2)`` masks into present and known tensors.

    Returns:
        Two boolean ``(B, 14, H, W)`` tensors.
    """
    bits = (1 << torch.arange(TARGET_COUNT, device=targets.device, dtype=torch.int32)).view(
        1, -1, 1, 1
    )
    # Sixteen-bit masks arrive as signed numbers; the mask makes the top bit a bit again.
    packed = targets.to(torch.int32) & 0xFFFF
    present = (packed[..., 0].unsqueeze(1) & bits) != 0
    known = (packed[..., 1].unsqueeze(1) & bits) == 0
    return present, known


class MultiLabelLoss(nn.Module):
    """Class-balanced cross-entropy plus an overlap term, over known pixels only.

    The overlap term is Tversky's: with a miss weight of one half it is Dice, above
    that a missed pixel costs more than a false one, below it less. Each class is
    averaged over its own known pixels before classes are averaged, so a class that
    is often unknown is not drowned out. Overlap counts only classes that occur in
    the batch.
    """

    def __init__(
        self,
        positiveWeights: torch.Tensor,
        diceWeight: float = 1.0,
        voidWeight: float = 0.5,
        missWeights: torch.Tensor | None = None,
    ) -> None:
        """Initialise the loss.

        Args:
            positiveWeights: Weight of present pixels, one per channel.
            diceWeight: Weight of the overlap term.
            voidWeight: Weight of the void channel relative to one artifact class
                average; zero leaves the void head untrained.
            missWeights: Cost of a miss against a false mark, one per channel, between
                0 and 1. ``None`` is one half throughout.
        """
        super().__init__()
        self.register_buffer("positiveWeights", positiveWeights.view(1, -1, 1, 1).float())
        if missWeights is None:
            missWeights = torch.full((TARGET_COUNT,), 0.5)
        self.register_buffer("missWeights", missWeights.float())
        self._diceWeight = diceWeight
        self._voidWeight = voidWeight

    def forward(
        self, logits: torch.Tensor, present: torch.Tensor, known: torch.Tensor
    ) -> torch.Tensor:
        """Return the scalar loss."""
        logits = logits.float()
        target = present.float()
        mask = known.float()
        entropy = functional.binary_cross_entropy_with_logits(
            logits, target, pos_weight=self.positiveWeights, reduction="none"
        )
        axes = (0, 2, 3)
        perClass = (entropy * mask).sum(axes) / mask.sum(axes).clamp_min(1.0)
        probability = torch.sigmoid(logits) * mask
        target = target * mask
        hit = (probability * target).sum(axes)
        missed = target.sum(axes) - hit
        false = probability.sum(axes) - hit
        cost = self.missWeights * missed + (1.0 - self.missWeights) * false
        overlap = 1.0 - (hit + 0.5) / (hit + cost + 0.5)
        occurs = (target.sum(axes) > 0).float()
        combined = perClass + self._diceWeight * overlap * occurs
        return combined[:CHANNEL_COUNT].mean() + self._voidWeight * combined[CHANNEL_COUNT]


def visibleClasses(zooms: torch.Tensor) -> torch.Tensor:
    """Return, per view, which channels its zoom can show, as ``(B, 14, 1, 1)``."""
    rows = [[not hiddenBits(zoom) >> channel & 1 for channel in range(TARGET_COUNT)] for zoom in zooms.tolist()]
    return torch.tensor(rows, device=zooms.device).view(len(rows), TARGET_COUNT, 1, 1)


def consistencyLoss(
    logits: torch.Tensor, steady: torch.Tensor, known: torch.Tensor, zooms: torch.Tensor, sure: float = 0.85
) -> torch.Tensor:
    """Ask for the same answer when only the colours of a picture were changed.

    Used where nobody has labelled anything. The answer to keep is that of the slowly
    moving average of the network on the unchanged picture, and only where it is sure.
    This teaches steadiness and not new facts: no other model's opinion enters.

    Args:
        logits: The network's answers on the changed picture.
        steady: Probabilities of the averaged network on the unchanged one.
        known: Where there is a label.
        zooms: Microns per pixel of each view.
        sure: Smallest probability, of present or absent, that counts.
    """
    usable = ~known & visibleClasses(zooms) & ((steady > sure) | (steady < 1.0 - sure))
    difference = functional.binary_cross_entropy_with_logits(logits.float(), steady, reduction="none")
    weight = usable.float()
    axes = (0, 2, 3)
    perClass = (difference * weight).sum(axes) / weight.sum(axes).clamp_min(1.0)
    return perClass.mean()


def teacherLoss(
    logits: torch.Tensor, taught: torch.Tensor, zooms: torch.Tensor, positiveWeights: torch.Tensor
) -> torch.Tensor:
    """Ask for the answers of a finished model, wherever the zoom can show the class.

    Pixels the teacher marks count as much more as labelled ones do. The weight applies to
    both sides of the entropy, so the loss is still smallest at the teacher's own answer.

    Args:
        logits: The network's answers.
        taught: Probabilities of the teacher.
        zooms: Microns per pixel of each view.
        positiveWeights: Weight of present pixels, one per channel.
    """
    difference = functional.binary_cross_entropy_with_logits(logits.float(), taught, reduction="none")
    weight = visibleClasses(zooms) * (1.0 + (positiveWeights.view(1, -1, 1, 1) - 1.0) * taught)
    axes = (0, 2, 3)
    return ((difference * weight).sum(axes) / weight.sum(axes).clamp_min(1.0)).mean()


def positiveWeightsFrom(
    presentPixels: torch.Tensor, knownPixels: torch.Tensor, cap: float
) -> torch.Tensor:
    """Return square-root inverse-frequency weights, between 1 and ``cap``."""
    positive = presentPixels.double().clamp_min(1.0)
    negative = (knownPixels.double() - presentPixels.double()).clamp_min(1.0)
    return torch.sqrt(negative / positive).clamp(1.0, cap).float()
