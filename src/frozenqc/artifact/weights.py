"""QC-model weight resolution, download and conversion.

Purpose:
    Get the artifact detectors' weights onto disk once and load them under this
    project's current PyTorch stack.

    GrandQC publishes its checkpoints as pickled ``nn.Module`` objects rather
    than state dictionaries, built against timm<1.0, segmentation-models-pytorch
    0.3.1 and torch 2.0.1. Unpickling one under a current stack resolves only
    after aliasing several modules timm has since moved, and the object that
    comes out still cannot run: its layers are old instances whose attributes
    the current forward code does not find (``DepthwiseSeparableConv`` has no
    ``conv_s2d``). Pinning the whole project back to torch 2.0.1 to accommodate
    a 25 MB checkpoint is the wrong trade.

    So the pickle is opened exactly once, its tensors are lifted out, and they
    are cached as a plain state dictionary. Everything afterwards rebuilds the
    architecture explicitly with the current library and loads those tensors,
    which round-trips with no missing or unexpected keys.

    Licence: the GrandQC checkpoints are CC BY-NC-SA 4.0. Non-commercial
    academic use only, attribution required (Weng et al., Nature Communications
    2024). The download records this alongside the weights.

Responsibilities:
    Locating, fetching and converting weight files. No model construction and no
    inference.

Dependencies:
    Standard library, torch, and the core/artifact layers.
"""

from __future__ import annotations

import importlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from frozenqc.artifact.constants import QC_MODEL_DIRNAME
from frozenqc.core.constants import TEXT_ENCODING
from frozenqc.core.exceptions import ArtifactError
from frozenqc.utils.logging import getLogger

_logger = getLogger(__name__)

# The MPP1.5 variant, which the authors recommend and which is the only one that
# behaved on this cohort. The MPP2 variant was tried, because 2.0 um/px is a
# native pyramid level here and would have made every read cheap, and it was
# degenerate on frozen sections, calling almost every field out of focus.
_GRANDQC_URL = "https://zenodo.org/api/records/14041538/files/GrandQC_MPP15.pth/content"
_GRANDQC_PICKLE = "GrandQC_MPP15.pth"
_GRANDQC_STATE_DICT = "GrandQC_MPP15.state_dict.pth"
_LICENCE_FILE = "LICENCE.md"
_LICENCE_TEXT = """# QC model weights

GrandQC checkpoints (`GrandQC_*.pth`) are redistributed by their authors under
Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International
(CC BY-NC-SA 4.0). Non-commercial academic use only; attribution required.

Weng et al., "GrandQC: A comprehensive solution to quality control problem in
digital pathology", Nature Communications, 2024.
https://doi.org/10.1038/s41467-024-54769-y

`*.state_dict.pth` files are this project's tensor-only conversions of those
checkpoints and carry the same licence.
"""

# timm before 1.0 exposed these under ``timm.models.<name>``; they now live at
# ``timm.models._<name>`` or ``timm.layers.<name>``. Resolving in this order
# reproduces the old import paths for the unpickler.
_TIMM_ALIAS_PATTERNS = (
    "timm.models._{name}",
    "timm.layers.{name}",
    "timm.layers._{name}",
)

# segmentation-models-pytorch renamed its U-Net decoder blocks after 0.3.
_SMP_DECODER_MODULE = "segmentation_models_pytorch.decoders.unet.decoder"
_SMP_RENAMES = (("DecoderBlock", "UnetDecoderBlock"), ("CenterBlock", "UnetCenterBlock"))

_MAX_ALIAS_ROUNDS = 64


def resolveModelDir(cacheDir: Path) -> Path:
    """Return the directory holding QC-model weights."""
    return cacheDir / QC_MODEL_DIRNAME


def grandQcStateDictPath(cacheDir: Path) -> Path:
    """Return the path of the converted, tensor-only GrandQC checkpoint."""
    return resolveModelDir(cacheDir) / _GRANDQC_STATE_DICT


def ensureGrandQcWeights(cacheDir: Path, offline: bool = False) -> Path:
    """Return a loadable GrandQC state dictionary, fetching and converting once.

    Args:
        cacheDir: Root cache directory.
        offline: Forbid network access; a missing checkpoint then raises rather
            than downloading.

    Returns:
        The path to the converted state dictionary.

    Raises:
        ArtifactError: If the checkpoint is absent and cannot be fetched, or if
            the published pickle cannot be converted.
    """
    stateDictPath = grandQcStateDictPath(cacheDir)
    if stateDictPath.is_file():
        return stateDictPath
    picklePath = resolveModelDir(cacheDir) / _GRANDQC_PICKLE
    if not picklePath.is_file():
        if offline:
            raise ArtifactError(
                f"GrandQC weights are not cached at {picklePath} and offline mode forbids "
                "downloading them. Run once with artifact.offline false to warm the cache."
            )
        _download(_GRANDQC_URL, picklePath)
    _writeLicence(resolveModelDir(cacheDir))
    return convertPickledCheckpoint(picklePath, stateDictPath)


def convertPickledCheckpoint(picklePath: Path, stateDictPath: Path) -> Path:
    """Lift the tensors out of a legacy pickled module into a state dictionary.

    Args:
        picklePath: The published ``nn.Module`` pickle.
        stateDictPath: Where to write the tensor-only conversion.

    Returns:
        The path written.

    Raises:
        ArtifactError: If the pickle cannot be opened even with legacy aliases.
    """
    import torch

    _installLegacyAliases()
    module: Any = None
    for _ in range(_MAX_ALIAS_ROUNDS):
        try:
            module = torch.load(picklePath, map_location="cpu", weights_only=False)
            break
        except ModuleNotFoundError as error:
            missing = _missingModuleName(error)
            if missing is None or not _aliasTimmModule(missing):
                raise ArtifactError(
                    f"Cannot open {picklePath}: it needs module {missing!r}, which this "
                    "environment does not provide under any known name."
                ) from error
    if module is None:
        raise ArtifactError(f"Cannot open {picklePath}: too many missing legacy modules.")
    stateDictPath.parent.mkdir(parents=True, exist_ok=True)
    torch.save(module.state_dict(), stateDictPath)
    _logger.info("Converted %s to a tensor-only checkpoint at %s.", picklePath.name, stateDictPath)
    return stateDictPath


def _installLegacyAliases() -> None:
    """Restore the class names the published pickles were built against."""
    try:
        decoder = importlib.import_module(_SMP_DECODER_MODULE)
    except ImportError as error:  # pragma: no cover - dependency guard
        raise ArtifactError(
            "segmentation-models-pytorch is required to load QC model weights; "
            "install the 'qc' optional dependency group."
        ) from error
    for legacy, current in _SMP_RENAMES:
        if not hasattr(decoder, legacy) and hasattr(decoder, current):
            setattr(decoder, legacy, getattr(decoder, current))


def _aliasTimmModule(missing: str) -> bool:
    """Point a pre-1.0 timm module path at its current location."""
    if not missing.startswith("timm."):
        return False
    name = missing.rsplit(".", 1)[-1]
    for pattern in _TIMM_ALIAS_PATTERNS:
        candidate = pattern.format(name=name)
        if candidate == missing:
            continue
        try:
            sys.modules[missing] = importlib.import_module(candidate)
        except ImportError:
            continue
        return True
    return False


def _missingModuleName(error: ModuleNotFoundError) -> str | None:
    """Return the module name a ModuleNotFoundError complained about."""
    if error.name:
        return error.name
    parts = str(error).split("'")
    return parts[1] if len(parts) > 1 else None


def _download(url: str, destination: Path) -> None:
    """Fetch a weight file, writing it only once complete."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    _logger.info("Downloading QC model weights from %s", url)
    try:
        urllib.request.urlretrieve(url, temporary)  # noqa: S310 - fixed https Zenodo URL
    except (urllib.error.URLError, OSError) as error:
        temporary.unlink(missing_ok=True)
        raise ArtifactError(f"Could not download QC model weights from {url}: {error}.") from error
    temporary.replace(destination)
    _logger.info("Saved QC model weights to %s", destination)


def _writeLicence(directory: Path) -> None:
    """Record the licence the downloaded weights carry, beside them."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / _LICENCE_FILE
    if not path.is_file():
        path.write_text(_LICENCE_TEXT, encoding=TEXT_ENCODING)


def readConversionMetadata(path: Path) -> dict[str, Any]:
    """Return any sidecar metadata recorded next to a converted checkpoint."""
    sidecar = path.with_suffix(".json")
    if not sidecar.is_file():
        return {}
    try:
        with sidecar.open("r", encoding=TEXT_ENCODING) as stream:
            payload: dict[str, Any] = json.load(stream)
    except (json.JSONDecodeError, OSError):
        return {}
    return payload
