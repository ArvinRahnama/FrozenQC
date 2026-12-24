"""The FrozenQC network.

Purpose:
    An encoder-decoder with one independent output per artifact class, so classes may
    overlap, and a separate output that outlines single ice voids. Besides the picture
    it can be told three things a picture alone does not show:

    zoom
        How many microns a pixel covers. The same texture means different things close
        up and from afar.
    reference
        Five colours that sum up the slide's own tissue, so that "too pale" and "too
        dark" are judged against the slide and not against all slides.
    context
        What the network said about the same place in a wider view. A close view cannot
        show that it lies inside a fold; the wide view can tell it.

    Each of the three starts without effect and can be switched off, which is how its
    worth is measured.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import segmentation_models_pytorch as smp
import torch
from torch import nn

from frozenqc.artifactseg.training import IMAGENET_MEAN, IMAGENET_STD
from frozenqc.core.exceptions import ConfigurationError
from frozenqc.multilabel.reference import SHADES
from frozenqc.multilabel.taxonomy import CHANNEL_COUNT, TARGET_COUNT

_DECODERS = {"unet": smp.Unet, "unetplusplus": smp.UnetPlusPlus}
_REFERENCE_MPP = 0.5
# The wide answers for every output, and one map saying whether there are any.
CONTEXT_CHANNELS = TARGET_COUNT + 1
# Context is given at a quarter of the view's resolution.
CONTEXT_STRIDE = 4


class ZoomConditioning(nn.Module):
    """Scales and shifts feature maps according to zoom and slide colour."""

    def __init__(self, *widths: int, extra: int = 0) -> None:
        super().__init__()
        self._widths = widths
        self._extra = extra
        self.mix = nn.Sequential(nn.Linear(3 + extra, 32), nn.SiLU(), nn.Linear(32, 2 * sum(widths)))
        nn.init.zeros_(self.mix[-1].weight)
        nn.init.zeros_(self.mix[-1].bias)

    def forward(
        self, mpp: torch.Tensor, extra: torch.Tensor | None = None
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Return one ``(scale, shift)`` pair per feature map."""
        octave = torch.log2(mpp.float() / _REFERENCE_MPP) / 4.0
        known = torch.stack([octave, octave**2, torch.sin(octave * torch.pi)], dim=1)
        if self._extra:
            known = torch.cat([known, extra], dim=1)
        values = self.mix(known)
        pairs = []
        for part in values.split([2 * width for width in self._widths], dim=1):
            scale, shift = part[..., None, None].chunk(2, dim=1)
            pairs.append((1.0 + scale, shift))
        return pairs


class ColourComparison(nn.Module):
    """Adds to the picture how far each pixel is from the slide's middle shade."""

    def __init__(self) -> None:
        super().__init__()
        self.mix = nn.Conv2d(6, 3, 1)
        with torch.no_grad():
            self.mix.weight.zero_()
            self.mix.bias.zero_()
            self.mix.weight[:, :3, 0, 0] = torch.eye(3)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("deviation", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, images: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        """Return the picture, mixed with its distance in optical density."""
        light = (images * self.deviation + self.mean).clamp(0.0, 1.0)
        density = -torch.log(light + 1.0 / 255.0)
        usual = -torch.log(reference[:, SHADES // 2] + 1.0 / 255.0).view(-1, 3, 1, 1)
        return self.mix(torch.cat([images, density - usual], dim=1))


class ContextInput(nn.Module):
    """Feeds what a wider view found into the features of a closer one."""

    def __init__(self, middle: int, deepest: int, stride: int) -> None:
        super().__init__()
        self.read = nn.Sequential(nn.Conv2d(CONTEXT_CHANNELS, 48, 3, padding=1), nn.SiLU())
        self.middle = nn.Conv2d(48, middle, 1)
        self.shrink = nn.AvgPool2d(stride)
        self.deepest = nn.Conv2d(48, deepest, 1)
        for layer in (self.middle, self.deepest):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return what to add at a quarter of the resolution and at the deepest level."""
        read = self.read(context)
        return self.middle(read), self.deepest(self.shrink(read))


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
        decoderWidths: Sequence[int] = (256, 128, 64, 32, 16),
        attention: bool = False,
        slideReference: bool = False,
        sharedContext: bool = False,
    ) -> None:
        super().__init__()
        if decoder not in _DECODERS:
            raise ConfigurationError(f"multilabel.decoder must be one of {sorted(_DECODERS)}.")
        if slideReference and not zoomConditioning:
            raise ConfigurationError("multilabel.slideReference needs multilabel.zoomConditioning.")
        base = _DECODERS[decoder](
            encoder_name=encoder,
            encoder_weights="imagenet" if pretrained else None,
            classes=1,
            decoder_channels=tuple(decoderWidths),
            decoder_attention_type="scse" if attention else None,
        )
        self.encoder = base.encoder
        self.decoder = base.decoder
        width = base.segmentation_head[0].in_channels
        depths = self.encoder.out_channels
        self.dropout = nn.Dropout2d(dropout)
        self.artifactHead = nn.Conv2d(width, CHANNEL_COUNT, 3, padding=1)
        self.voidHead = nn.Conv2d(width, 1, 3, padding=1) if voidHead else None
        self.zoom = (
            ZoomConditioning(depths[-1], width, extra=3 * SHADES if slideReference else 0)
            if zoomConditioning
            else None
        )
        self.colour = ColourComparison() if slideReference else None
        self.context = ContextInput(depths[2], depths[-1], 32 // CONTEXT_STRIDE) if sharedContext else None
        # Artifacts are rare per pixel; starting the outputs low avoids a first
        # epoch spent unlearning a 50% prior.
        nn.init.constant_(self.artifactHead.bias, -2.0)

    def forward(
        self,
        images: torch.Tensor,
        mpp: torch.Tensor,
        reference: torch.Tensor | None = None,
        context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the logits.

        Args:
            images: Standardised ``(B, 3, H, W)`` views.
            mpp: ``(B,)`` microns per pixel of each view.
            reference: ``(B, 5, 3)`` shades of each slide, from 0 to 1. Needed if the
                network compares colours, ignored otherwise.
            context: ``(B, 15, H/4, W/4)`` answers of a wider view, or ``None``.
        """
        shades = None
        if self.colour is not None:
            images = self.colour(images, reference)
            shades = -torch.log(reference.flatten(1) + 1.0 / 255.0) - 0.4
        features = list(self.encoder(images))
        if self.context is not None and context is not None:
            middle, deepest = self.context(context)
            features[2] = features[2] + middle
            features[-1] = features[-1] + deepest
        conditions = self.zoom(mpp, shades) if self.zoom is not None else None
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
        """Take over every tensor another model shares with this one.

        Parts the other model lacks start without effect. So a model given further
        inputs first answers exactly as the one it continues.

        Returns:
            The number of tensors taken over.

        Raises:
            ConfigurationError: If encoder and decoder do not match.
        """
        payload = torch.load(weights, map_location="cpu", weights_only=True)
        state = payload.get("model", payload)
        own = self.state_dict()
        inputs = "zoom.mix.0.weight"
        if inputs in state and inputs in own and state[inputs].shape[1] < own[inputs].shape[1]:
            # The slide's colours come after the zoom; at first they count for nothing.
            wider = torch.zeros_like(own[inputs])
            wider[:, : state[inputs].shape[1]] = state[inputs]
            state = {**state, inputs: wider}
        shared = {key: value for key, value in state.items() if key in own and own[key].shape == value.shape}
        needed = [key for key in own if key.startswith(("encoder.", "decoder."))]
        if any(key not in shared for key in needed):
            raise ConfigurationError(f"{weights} does not match this encoder and decoder.")
        self.load_state_dict(shared, strict=False)
        return len(shared)


def buildFromSettings(settings: dict, pretrained: bool) -> FrozenQcNet:
    """Return the network a settings mapping describes.

    Settings that older records lack stand for parts those models did not have.
    """
    return FrozenQcNet(
        settings["encoder"],
        settings["decoder"],
        pretrained,
        settings["voidHead"],
        settings["zoomConditioning"],
        settings["dropout"],
        settings.get("decoderWidths", (256, 128, 64, 32, 16)),
        settings.get("attention", False),
        settings.get("slideReference", False),
        settings.get("sharedContext", False),
    )
