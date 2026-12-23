"""Compute-device selection.

Purpose:
    Resolve the execution device automatically (CUDA when available, otherwise
    CPU) so that no module ever hardcodes ``cuda`` (see "Tensor Rules" and
    "Automatic Device Selection").

Responsibilities:
    Resolve and describe the device. Torch is imported lazily so that
    non-training commands stay lightweight.

Dependencies:
    Standard library; torch imported lazily.

Example:
    >>> resolveDevice("auto")  # doctest: +SKIP
    'cuda'
"""

from __future__ import annotations

from dataclasses import dataclass

_AUTO = "auto"
_CUDA = "cuda"
_CPU = "cpu"


@dataclass(frozen=True, slots=True)
class DeviceInfo:
    """Resolved device description.

    Attributes:
        deviceType: ``"cuda"`` or ``"cpu"``.
        deviceName: Human-readable device name (GPU model or ``"CPU"``).
        cudaAvailable: Whether a CUDA device is available in this environment.
    """

    deviceType: str
    deviceName: str
    cudaAvailable: bool


def resolveDevice(requested: str = _AUTO) -> DeviceInfo:
    """Resolve the compute device from a requested preference.

    Args:
        requested: ``"auto"``, ``"cuda"`` or ``"cpu"``.

    Returns:
        A :class:`DeviceInfo` describing the resolved device.

    Raises:
        ValueError: If ``requested`` is not a recognised value.
    """
    normalized = requested.strip().lower()
    if normalized not in {_AUTO, _CUDA, _CPU}:
        raise ValueError(f"Unknown device request: {requested!r}. Use auto, cuda or cpu.")

    import torch

    cudaAvailable = bool(torch.cuda.is_available())
    useCuda = cudaAvailable and normalized in {_AUTO, _CUDA}
    if useCuda:
        return DeviceInfo(_CUDA, torch.cuda.get_device_name(0), cudaAvailable)
    return DeviceInfo(_CPU, "CPU", cudaAvailable)
