"""The GrandQC U-Net: architecture, input preprocessing and tiled inference.

Purpose:
    Reproduce the published GrandQC inference path exactly, so the checkpoint is
    evaluated in the regime it was trained in. Everything here is dictated by
    the reference implementation (``cpath-ukk/grandqc``, directory
    ``01_WSI_inference_OPENSLIDE_QC``) rather than chosen by this project.

    The normalisation is the part that must not be improvised. GrandQC builds
    its encoder with ``segmentation_models_pytorch`` and preprocesses every tile
    through ``smp.encoders.get_preprocessing_fn("timm-efficientnet-b0",
    "imagenet")``, which scales to [0, 1] and then applies the ImageNet mean and
    standard deviation. Feeding the network a plain ``/255`` tile instead leaves
    every channel shifted by roughly two standard deviations, and the failure is
    not a graceful loss of accuracy: an unstandardised tile reads to a
    focus-sensitive model as blur, so it answers ``outOfFocus`` over almost the
    whole slide. Any measurement of this model taken without these constants is
    a measurement of a different model.

    The forward runs under fp16 autocast on CUDA, which is safe here for a
    reason specific to this use: only the arg-max of the output is read, so a
    reduced mantissa cannot change which class wins. The standardisation stays
    in fp32 and outside the autocast region -- it is where the input
    distribution is set, which is the one thing this model is sensitive to.

Responsibilities:
    Model construction, weight loading, input standardisation and batched tiled
    inference returning a class map. No slide access, no class-vocabulary
    mapping, no thresholding.

Dependencies:
    Standard library, NumPy, torch, segmentation-models-pytorch, and the core
    layer.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

import numpy as np

from frozenqc.core.exceptions import ArtifactError
from frozenqc.utils.logging import getLogger

_logger = getLogger(__name__)

# The architecture GrandQC publishes its checkpoints against, confirmed against
# the tensor shapes in the checkpoint itself.
ENCODER: Final[str] = "timm-efficientnet-b0"
ENCODER_WEIGHTS: Final[str] = "imagenet"
DECODER_CHANNELS: Final[tuple[int, ...]] = (256, 128, 64, 32, 16)
TILE: Final[int] = 512

_EIGHT_BIT_MAX: Final[float] = 255.0

# The ImageNet statistics ``get_preprocessing_fn(ENCODER, ENCODER_WEIGHTS)``
# resolves to. Hard-coded rather than looked up, so inference never depends on
# the encoder registry being reachable, and checked against it in the tests.
IMAGENET_MEAN: Final[tuple[float, float, float]] = (0.485, 0.456, 0.406)
IMAGENET_STD: Final[tuple[float, float, float]] = (0.229, 0.224, 0.225)

# Edge tiles are padded to white, not reflected: white reads as bare glass,
# which is what actually lies beyond a section, so the model sees a plausible
# scene rather than a mirrored one. This matches what the reference pipeline
# gets back from ``read_region`` past the slide bounds.
_PAD_VALUE: Final[int] = 255


def buildUnet(classes: int, weightsPath: Path | None = None, device: str = "cpu") -> Any:
    """Build the GrandQC U-Net, optionally loading weights into it.

    Args:
        classes: Number of output channels.
        weightsPath: State dictionary to load, or ``None`` for random weights.
        device: Torch device to place the model on.

    Returns:
        The constructed model in eval mode on ``device``.

    Raises:
        ArtifactError: If the dependency is missing or the weights do not match.
    """
    import torch

    try:
        import segmentation_models_pytorch as smp
    except ImportError as error:  # pragma: no cover - dependency guard
        raise ArtifactError(
            "segmentation-models-pytorch is required for artifact detection; "
            "install the 'qc' optional dependency group."
        ) from error
    model = smp.Unet(
        encoder_name=ENCODER,
        encoder_weights=None,
        in_channels=3,
        classes=classes,
        decoder_channels=DECODER_CHANNELS,
        activation="softmax",
    )
    if weightsPath is not None:
        stateDict = torch.load(weightsPath, map_location="cpu")
        missing, unexpected = model.load_state_dict(stateDict, strict=False)
        if missing or unexpected:
            raise ArtifactError(
                f"Weights at {weightsPath} do not match a {classes}-class U-Net: "
                f"{len(missing)} missing and {len(unexpected)} unexpected tensors."
            )
        _logger.info("Loaded %s into a %d-class U-Net.", weightsPath.name, classes)
    return model.eval().to(device)


class TiledSegmenter:
    """Runs the GrandQC U-Net over an image in fixed-size, non-overlapping tiles."""

    def __init__(self, model: Any, device: str, batchSize: int) -> None:
        """Initialise the segmenter.

        Args:
            model: A model mapping ``(B, 3, TILE, TILE)`` to per-class scores.
            device: Torch device the model lives on.
            batchSize: Tiles per forward pass.
        """
        import torch

        self._model = model
        self._device = device
        self._batchSize = max(1, batchSize)
        # Held as (1, 3, 1, 1) tensors so standardisation is one broadcast
        # subtract and divide on the device, rather than a NumPy pass per tile.
        shape = (1, 3, 1, 1)
        self._mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=device).view(shape)
        self._std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=device).view(shape)
        # Mixed precision for inference. This runs over every slide in the
        # cohort, and fp32 activations at 512 px crowd an 8 GB card badly enough
        # that the allocator starts spilling. Only the arg-max of the output is
        # used, so the reduced mantissa cannot change a class.
        #
        # The standardisation above stays in fp32 and happens outside the
        # autocast region: it is where the input distribution is set, the very
        # thing this model is sensitive to, and it costs two elementwise passes
        # against a whole U-Net forward. Autocast covers the forward only.
        self._useAmp = device.startswith("cuda") and torch.cuda.is_available()
        # Tiles pushed through the network since construction, for the runtime
        # comparison.
        self.tilesForwarded = 0

    def segment(self, image: np.ndarray) -> np.ndarray:
        """Return an ``(H, W)`` ``uint8`` class map for one RGB image.

        Args:
            image: An ``(H, W, 3)`` ``uint8`` RGB image at the model's own
                resolution.

        Returns:
            The per-pixel arg-max class indices, in the model's own vocabulary.

        Raises:
            ArtifactError: If ``image`` is not a 3-channel image.
        """
        return self._run(image, withConfidence=False)[0]

    def segmentWithConfidence(
        self,
        image: np.ndarray,
        includeTile: Callable[[int, int], bool] | None = None,
        fill: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the class map and the winning probability behind each pixel.

        The same forward and the same arg-max as :meth:`segment` -- the class map
        is bit-identical -- with the peak of the softmax the network already
        applies read off alongside it. The published pipeline discards that
        number; the unified map keeps it as provenance.

        Args:
            image: An ``(H, W, 3)`` ``uint8`` RGB image at the model's resolution.
            includeTile: Optional ``(x, y) -> bool`` over tile origins. A tile it
                rejects is not run. The tiles do not overlap, so every other
                tile's answer is exactly what it would have been.
            fill: The class a skipped tile reads as; its confidence is 0.

        Returns:
            ``(H, W)`` ``uint8`` class ids and ``(H, W)`` ``uint8`` confidence,
            the winning probability scaled to 0-255.
        """
        classes, confidence = self._run(image, True, includeTile, fill)
        assert confidence is not None
        return classes, confidence

    def _run(
        self,
        image: np.ndarray,
        withConfidence: bool,
        includeTile: Callable[[int, int], bool] | None = None,
        fill: int = 0,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Run the tiled forward, optionally keeping the winning probability."""
        import torch

        if image.ndim != 3 or image.shape[2] != 3:
            raise ArtifactError(f"Expected an (H, W, 3) RGB image, got shape {image.shape}.")
        height, width = image.shape[:2]
        output = np.full((height, width), fill, dtype=np.uint8)
        peaks = np.zeros((height, width), dtype=np.uint8) if withConfidence else None
        positions = [
            (y, x)
            for y in range(0, height, TILE)
            for x in range(0, width, TILE)
            if includeTile is None or includeTile(x, y)
        ]
        for start in range(0, len(positions), self._batchSize):
            chunk = positions[start : start + self._batchSize]
            tiles = np.stack([self._tile(image, y, x) for y, x in chunk])
            batch = torch.from_numpy(tiles).permute(0, 3, 1, 2).float().to(self._device)
            batch = batch.div_(_EIGHT_BIT_MAX).sub_(self._mean).div_(self._std)
            with (
                torch.no_grad(),
                torch.amp.autocast("cuda", dtype=torch.float16, enabled=self._useAmp),
            ):
                scores = self._model(batch)
                predicted = scores.argmax(dim=1).to(torch.uint8).cpu().numpy()
                peak = (
                    (scores.amax(dim=1).float() * _EIGHT_BIT_MAX)
                    .clamp_(0.0, _EIGHT_BIT_MAX)
                    .to(torch.uint8)
                    .cpu()
                    .numpy()
                    if peaks is not None
                    else None
                )
            self.tilesForwarded += len(chunk)
            for offset, (y, x) in enumerate(chunk):
                tileHeight = min(TILE, height - y)
                tileWidth = min(TILE, width - x)
                output[y : y + tileHeight, x : x + tileWidth] = predicted[offset][
                    :tileHeight, :tileWidth
                ]
                if peaks is not None and peak is not None:
                    peaks[y : y + tileHeight, x : x + tileWidth] = peak[offset][
                        :tileHeight, :tileWidth
                    ]
        return output, peaks

    @staticmethod
    def _tile(image: np.ndarray, y: int, x: int) -> np.ndarray:
        """Return one padded fixed-size tile with its top-left at ``(y, x)``."""
        tile = np.full((TILE, TILE, 3), _PAD_VALUE, dtype=np.uint8)
        crop = image[y : y + TILE, x : x + TILE]
        tile[: crop.shape[0], : crop.shape[1]] = crop
        return tile
