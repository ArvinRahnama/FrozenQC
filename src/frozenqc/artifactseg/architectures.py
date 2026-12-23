"""Segmentation architectures for the frozen-section artifact model.

Purpose:
    Build the candidate networks, and be the one place a new one is registered.

    **No architecture here is chosen in advance and none is initialised from any
    published quality-control checkpoint.** Encoders may start from ImageNet
    weights, which are generic natural-image features and carry no opinion about
    histology artifacts; the decoders start from scratch; and every parameter is
    then fitted on this project's own frozen sections. What the candidates are
    for is the comparison, and the comparison is decided on validation Dice, not
    on which model is newest.

    Why these six.

    ``unet-effnetb0`` is the smallest thing that could work, at about 6 M
    parameters, and it is the reference point everything else has to beat. On a
    training set measured in thousands of tiles, a small decoder over a strong
    encoder is a genuinely competitive answer, and if it wins it ships.

    ``unetplusplus-effnetb2`` tests whether denser skip connections recover the
    fine, sparse structures -- tears a few pixels wide, individual crystals --
    that a plain U-Net's single skip path tends to smooth away.

    ``deeplabv3plus-resnet50`` brings atrous spatial pyramid pooling, the
    classical answer to needing several receptive-field sizes at once, which is
    exactly the ice-crystal problem: the texture is fine and the decision is
    regional.

    ``segformer-mitb2`` is the transformer entry. Its hierarchical attention
    gives a large receptive field while keeping high-resolution features, and its
    all-MLP decoder is light enough not to overfit a small set. This is the
    candidate most likely to beat the baseline and the one most likely to need
    the most data.

    ``upernet-convnext`` covers the modern-convolution corner, in case the
    advantage of the transformer is its scale rather than its attention.

    **The pathology-foundation-model arm is not registered here yet.** UNI2 and
    Phikon are already cached in this project and asking whether their features
    beat an ImageNet encoder is a fair question, but none of them is a
    ``segmentation_models_pytorch`` encoder: a plain ViT emits one token grid at
    a single stride, so a decoder expecting a five-stage pyramid needs a custom
    adapter, and the encoder would have to stay frozen because fitting 630 M
    parameters on a few thousand tiles is an overfit rather than a comparison.
    That adapter is worth writing, and until it is written this file does not
    pretend the arm exists -- a registry entry that fell back to ImageNet would
    quietly answer the question with the wrong model.

Responsibilities:
    Construction and parameter counting. No training, no data, no selection.

Dependencies:
    torch and segmentation-models-pytorch (imported lazily), and the artifactseg
    layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from frozenqc.artifactseg.constants import CLASS_COUNT
from frozenqc.core.exceptions import ResearchPlatformError
from frozenqc.utils.logging import getLogger

_logger = getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ArchitectureSpec:
    """One candidate network.

    Attributes:
        name: Selector used in configuration and on the command line.
        decoder: The ``segmentation_models_pytorch`` class name.
        encoder: The encoder identifier that class expects.
        description: One line for the console and the experiment table.
        freezeEncoder: Whether the encoder is held fixed. True only for the
            foundation-model arm, where fitting it would be an overfit rather
            than a comparison.
    """

    name: str
    decoder: str
    encoder: str
    description: str
    freezeEncoder: bool = False


ARCHITECTURES: tuple[ArchitectureSpec, ...] = (
    ArchitectureSpec(
        name="unet-effnetb0",
        decoder="Unet",
        encoder="timm-efficientnet-b0",
        description=(
            "U-Net over EfficientNet-B0. The small baseline every other candidate "
            "must beat."
        ),
    ),
    ArchitectureSpec(
        name="unet-effnetb3",
        decoder="Unet",
        encoder="timm-efficientnet-b3",
        description="U-Net over EfficientNet-B3. Tests whether the baseline is encoder-limited.",
    ),
    ArchitectureSpec(
        name="unetplusplus-effnetb2",
        decoder="UnetPlusPlus",
        encoder="timm-efficientnet-b2",
        description="Dense skip connections, for fine sparse structures like tears and crystals.",
    ),
    ArchitectureSpec(
        name="deeplabv3plus-resnet50",
        decoder="DeepLabV3Plus",
        encoder="resnet50",
        description="Atrous spatial pyramid pooling: several receptive fields at once.",
    ),
    ArchitectureSpec(
        name="segformer-mitb2",
        decoder="Segformer",
        encoder="mit_b2",
        description="Hierarchical attention with a light all-MLP decoder. The transformer entry.",
    ),
    ArchitectureSpec(
        name="upernet-convnext",
        decoder="UPerNet",
        encoder="tu-convnext_tiny",
        description="Modern convolutions with a pyramid decoder.",
    ),
)

ARCHITECTURE_NAMES: tuple[str, ...] = tuple(spec.name for spec in ARCHITECTURES)

DEFAULT_ARCHITECTURE = "unet-effnetb0"


def specOf(name: str) -> ArchitectureSpec:
    """Return the specification of a named architecture.

    Raises:
        ResearchPlatformError: If the name is not registered.
    """
    for spec in ARCHITECTURES:
        if spec.name == name:
            return spec
    raise ResearchPlatformError(
        f"Unknown architecture {name!r}; registered: {', '.join(ARCHITECTURE_NAMES)}."
    )


def buildModel(
    name: str,
    classes: int = CLASS_COUNT,
    pretrained: bool = True,
    inChannels: int = 3,
) -> Any:
    """Construct one candidate network.

    Args:
        name: A registered architecture name.
        classes: Number of output channels.
        pretrained: Initialise the encoder from ImageNet. Falls back to random
            initialisation with a warning if the weights cannot be fetched, so a
            cold or offline machine still runs -- but the fallback is logged,
            because a run that silently trained from scratch is not comparable
            with one that did not.
        inChannels: Input channels.

    Returns:
        The constructed model, on CPU and in train mode.

    Raises:
        ResearchPlatformError: If the dependency is missing or the architecture
            cannot be built.
    """
    try:
        import segmentation_models_pytorch as smp
    except ImportError as error:  # pragma: no cover - dependency guard
        raise ResearchPlatformError(
            "segmentation-models-pytorch is required to build the artifact segmentation "
            "model; install the 'qc' optional dependency group."
        ) from error

    spec = specOf(name)
    decoder = getattr(smp, spec.decoder, None)
    if decoder is None:
        raise ResearchPlatformError(
            f"segmentation-models-pytorch {smp.__version__} has no {spec.decoder!r} "
            "architecture; the installed version may be too old."
        )
    weights = "imagenet" if pretrained else None
    try:
        model = decoder(
            encoder_name=spec.encoder,
            encoder_weights=weights,
            in_channels=inChannels,
            classes=classes,
        )
    except (RuntimeError, OSError, ValueError) as error:
        if not pretrained:
            raise ResearchPlatformError(
                f"Cannot build {name!r}: {error}."
            ) from error
        _logger.warning(
            "Could not load pretrained weights for %s (%s); building from scratch. "
            "This run is NOT comparable with pretrained runs.",
            name,
            error,
        )
        model = decoder(
            encoder_name=spec.encoder,
            encoder_weights=None,
            in_channels=inChannels,
            classes=classes,
        )
    if spec.freezeEncoder:
        for parameter in model.encoder.parameters():
            parameter.requires_grad = False
        _logger.info("Encoder of %s is frozen; only the decoder will be fitted.", name)
    _logger.info(
        "Built %s: %s, %.1f M parameters (%.1f M trainable).",
        name,
        spec.description,
        parameterCount(model) / 1e6,
        parameterCount(model, trainableOnly=True) / 1e6,
    )
    return model


def parameterCount(model: Any, trainableOnly: bool = False) -> int:
    """Return the number of parameters in a model."""
    parameters = model.parameters()
    if trainableOnly:
        return sum(p.numel() for p in parameters if p.requires_grad)
    return sum(p.numel() for p in parameters)


def describeArchitectures() -> tuple[dict[str, object], ...]:
    """Return the registry as records, for the console and the experiment table."""
    return tuple(
        {
            "name": spec.name,
            "decoder": spec.decoder,
            "encoder": spec.encoder,
            "description": spec.description,
            "freezeEncoder": spec.freezeEncoder,
        }
        for spec in ARCHITECTURES
    )
