"""The FrozenQC network.

Purpose:
    An encoder-decoder with one independent output per artifact class, so classes may
    overlap, and a separate output that outlines single ice voids.

    One network serves every zoom. It is told how many microns a pixel covers, because
    the same texture means different things close up and from afar: clear spots ten
    pixels wide are ice voids at 0.5 um per pixel and tears at 8. The zoom scales and
    shifts the deepest features and the decoder's output, starting from no effect.
"""

from __future__ import annotations

from pathlib import Path

import segmentation_models_pytorch as smp
import torch
from torch import nn

from frozenqc.core.exceptions import ConfigurationError
from frozenqc.multilabel.taxonomy import CHANNEL_COUNT

_DECODERS = {"unet": smp.Unet, "unetplusplus": smp.UnetPlusPlus}
_REFERENCE_MPP = 0.5


class ZoomConditioning(nn.Module):
    """Scales and shifts feature maps according to the zoom."""

    def __init__(self, *widths: int) -> None:
        super().__init__()
        self._widths = widths
        self.mix = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 2 * sum(widths)))
        nn.init.zeros_(self.mix[-1].weight)
        nn.init.zeros_(self.mix[-1].bias)

    def forward(self, mpp: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Return one ``(scale, shift)`` pair per feature map."""
        octave = torch.log2(mpp.float() / _REFERENCE_MPP) / 4.0
        values = self.mix(torch.stack([octave, octave**2, torch.sin(octave * torch.pi)], dim=1))
        pairs = []
        for part in values.split([2 * width for width in self._widths], dim=1):
            scale, shift = part[..., None, None].chunk(2, dim=1)
            pairs.append((1.0 + scale, shift))
        return pairs


class FrozenQcNet(nn.Module):
    """Multi-label artifact segmentation network.

    ``forward`` returns ``(B, 14, H, W)`` logits: the artifact classes in taxonomy
    order, then the voids. Without a void head that last channel is constant.
    """

    def __init__(
        self,
        encoder: str,
        decoder: str,
        pretrained: bool = True,
        voidHead: bool = True,
        zoomConditioning: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if decoder not in _DECODERS:
            raise ConfigurationError(f"multilabel.decoder must be one of {sorted(_DECODERS)}.")
        base = _DECODERS[decoder](
            encoder_name=encoder, encoder_weights="imagenet" if pretrained else None, classes=1
        )
        self.encoder = base.encoder
        self.decoder = base.decoder
        width = base.segmentation_head[0].in_channels
        self.dropout = nn.Dropout2d(dropout)
        self.artifactHead = nn.Conv2d(width, CHANNEL_COUNT, 3, padding=1)
        self.voidHead = nn.Conv2d(width, 1, 3, padding=1) if voidHead else None
        self.zoom = (
            ZoomConditioning(self.encoder.out_channels[-1], width) if zoomConditioning else None
        )
        # Artifacts are rare per pixel; starting the outputs low avoids a first
        # epoch spent unlearning a 50% prior.
        nn.init.constant_(self.artifactHead.bias, -2.0)

    def forward(self, images: torch.Tensor, mpp: torch.Tensor) -> torch.Tensor:
        """Return the logits.

        Args:
            images: Standardised ``(B, 3, H, W)`` views.
            mpp: ``(B,)`` microns per pixel of each view.
        """
        features = list(self.encoder(images))
        conditions = self.zoom(mpp) if self.zoom is not None else None
        if conditions:
            features[-1] = features[-1] * conditions[0][0] + conditions[0][1]
        decoded = self.decoder(features)
        if conditions:
            decoded = decoded * conditions[1][0] + conditions[1][1]
        decoded = self.dropout(decoded)
        artifacts = self.artifactHead(decoded)
        if self.voidHead is None:
            blank = artifacts.new_full((artifacts.shape[0], 1, *artifacts.shape[2:]), -20.0)
            return torch.cat([artifacts, blank], dim=1)
        return torch.cat([artifacts, self.voidHead(decoded)], dim=1)

    def startFrom(self, weights: Path) -> int:
        """Start from another model: all of it, or encoder and decoder if the rest differs.

        Returns:
            The number of tensors taken over.

        Raises:
            ConfigurationError: If the file belongs to a different architecture.
        """
        payload = torch.load(weights, map_location="cpu", weights_only=True)
        state = payload.get("model", payload)
        own = self.state_dict()
        if set(state) == set(own) and all(own[k].shape == v.shape for k, v in state.items()):
            self.load_state_dict(state)
            return len(state)
        wanted = {
            key: value for key, value in state.items() if key.startswith(("encoder.", "decoder."))
        }
        if not wanted or any(k not in own or own[k].shape != v.shape for k, v in wanted.items()):
            raise ConfigurationError(f"{weights} does not match this encoder and decoder.")
        self.load_state_dict(wanted, strict=False)
        return len(wanted)
