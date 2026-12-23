"""Loss for independent, partly unknown masks."""

from __future__ import annotations

import torch
import torch.nn.functional as functional
from torch import nn

from frozenqc.multilabel.taxonomy import CHANNEL_COUNT, TARGET_COUNT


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
    """Class-balanced cross-entropy plus Dice, over known pixels only.

    Each class is averaged over its own known pixels before classes are averaged, so
    a class that is often unknown is not drowned out. Dice counts only classes that
    occur in the batch.
    """

    def __init__(
        self, positiveWeights: torch.Tensor, diceWeight: float = 1.0, voidWeight: float = 0.5
    ) -> None:
        """Initialise the loss.

        Args:
            positiveWeights: Weight of present pixels, one per channel.
            diceWeight: Weight of the Dice term.
            voidWeight: Weight of the void channel relative to one artifact class
                average; zero leaves the void head untrained.
        """
        super().__init__()
        self.register_buffer("positiveWeights", positiveWeights.view(1, -1, 1, 1).float())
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
        overlap = (probability * target).sum(axes)
        dice = 1.0 - (2.0 * overlap + 1.0) / (probability.sum(axes) + target.sum(axes) + 1.0)
        occurs = (target.sum(axes) > 0).float()
        combined = perClass + self._diceWeight * dice * occurs
        return combined[:CHANNEL_COUNT].mean() + self._voidWeight * combined[CHANNEL_COUNT]


def positiveWeightsFrom(
    presentPixels: torch.Tensor, knownPixels: torch.Tensor, cap: float
) -> torch.Tensor:
    """Return square-root inverse-frequency weights, between 1 and ``cap``."""
    positive = presentPixels.double().clamp_min(1.0)
    negative = (knownPixels.double() - presentPixels.double()).clamp_min(1.0)
    return torch.sqrt(negative / positive).clamp(1.0, cap).float()
