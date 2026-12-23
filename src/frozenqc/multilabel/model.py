"""The FrozenQC network.

Purpose:
    An encoder-decoder with one independent output per artifact class, so classes may
    overlap, and a second head that outlines individual ice voids.

    The two heads are linked. Pale or sparsely cellular tissue looks like ice damage
    to a texture model but contains no voids, so the ice-crystal output receives the
    local frequency of the voids the network itself has found. The link is one-way:
    gradients from the ice field, whose boundary no expert has set, do not reach the
    void head, whose target is a measurable structure.

    Both the void head and the link can be switched off, which is how their effect
    is tested.
"""

from __future__ import annotations

from pathlib import Path

import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as functional
from torch import nn

from frozenqc.core.exceptions import ConfigurationError
from frozenqc.multilabel.taxonomy import CHANNEL_COUNT, ICE_CHANNEL

_DECODERS = {"unet": smp.Unet, "unetplusplus": smp.UnetPlusPlus}
# The void frequency varies over tens of microns, so it is computed at a quarter
# of the input resolution.
_COUPLING_STRIDE = 4
_COUPLING_MICRONS = (30.0, 60.0)


class VoidCoupling(nn.Module):
    """Turns a void probability map into a correction of the ice-crystal logit."""

    def __init__(self, mpp: float) -> None:
        super().__init__()
        pixel = mpp * _COUPLING_STRIDE
        self.windows = tuple(int(round(size / pixel)) | 1 for size in _COUPLING_MICRONS)
        self.mix = nn.Sequential(
            nn.Conv2d(len(self.windows), 8, 1), nn.ReLU(inplace=True), nn.Conv2d(8, 1, 1)
        )
        # Starts as no correction, so switching the link on cannot hurt at step 0.
        nn.init.zeros_(self.mix[-1].weight)
        nn.init.zeros_(self.mix[-1].bias)

    def forward(self, voidLogit: torch.Tensor) -> torch.Tensor:
        """Return the correction at input resolution."""
        voids = functional.avg_pool2d(torch.sigmoid(voidLogit.detach()), _COUPLING_STRIDE)
        frequency = [
            functional.avg_pool2d(voids, size, 1, size // 2, count_include_pad=False)
            for size in self.windows
        ]
        correction = self.mix(torch.cat(frequency, dim=1))
        return functional.interpolate(
            correction, scale_factor=_COUPLING_STRIDE, mode="bilinear", align_corners=False
        )


class FrozenQcNet(nn.Module):
    """Multi-label artifact segmentation network.

    ``forward`` returns ``(B, 14, H, W)`` logits: the artifact classes in taxonomy
    order, then the voids. Without a void head that last channel is constant.
    """

    def __init__(
        self,
        encoder: str,
        decoder: str,
        mpp: float,
        pretrained: bool = True,
        voidHead: bool = True,
        voidCoupling: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if decoder not in _DECODERS:
            raise ConfigurationError(f"multilabel.decoder must be one of {sorted(_DECODERS)}.")
        if voidCoupling and not voidHead:
            raise ConfigurationError("multilabel.voidCoupling needs multilabel.voidHead.")
        base = _DECODERS[decoder](
            encoder_name=encoder, encoder_weights="imagenet" if pretrained else None, classes=1
        )
        self.encoder = base.encoder
        self.decoder = base.decoder
        width = base.segmentation_head[0].in_channels
        self.dropout = nn.Dropout2d(dropout)
        self.artifactHead = nn.Conv2d(width, CHANNEL_COUNT, 3, padding=1)
        self.voidHead = nn.Conv2d(width, 1, 3, padding=1) if voidHead else None
        self.coupling = VoidCoupling(mpp) if voidCoupling else None
        # Artifacts are rare per pixel; starting the outputs low avoids a first
        # epoch spent unlearning a 50% prior.
        nn.init.constant_(self.artifactHead.bias, -2.0)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return the logits for a standardised ``(B, 3, H, W)`` batch."""
        features = self.dropout(self.decoder(self.encoder(images)))
        artifacts = self.artifactHead(features)
        if self.voidHead is None:
            blank = artifacts.new_full((artifacts.shape[0], 1, *artifacts.shape[2:]), -20.0)
            return torch.cat([artifacts, blank], dim=1)
        voids = self.voidHead(features)
        if self.coupling is not None:
            correction = torch.zeros_like(artifacts)
            correction[:, ICE_CHANNEL : ICE_CHANNEL + 1] = self.coupling(voids).to(artifacts.dtype)
            artifacts = artifacts + correction
        return torch.cat([artifacts, voids], dim=1)

    def loadBackbone(self, weights: Path) -> int:
        """Start encoder and decoder from the single-label baseline's weights.

        Returns:
            The number of tensors taken over.

        Raises:
            ConfigurationError: If the file belongs to a different architecture.
        """
        payload = torch.load(weights, map_location="cpu", weights_only=True)
        state = next(
            (payload[key] for key in ("model", "stateDict", "state_dict") if key in payload), payload
        )
        wanted = {
            key: value for key, value in state.items() if key.startswith(("encoder.", "decoder."))
        }
        own = self.state_dict()
        if not wanted or any(k not in own or own[k].shape != v.shape for k, v in wanted.items()):
            raise ConfigurationError(f"{weights} does not match this encoder and decoder.")
        self.load_state_dict(wanted, strict=False)
        return len(wanted)
