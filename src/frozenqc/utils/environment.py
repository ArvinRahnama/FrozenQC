"""Environment snapshot capture.

Purpose:
    Record the hardware and software environment so that every experiment can be
    reproduced on a different machine (see "Environment Snapshot" and
    "Reproducibility Rules").

Responsibilities:
    Collect read-only environment metadata into an immutable dataclass and a
    plain dictionary suitable for JSON serialisation. Torch is imported lazily.

Dependencies:
    Standard library; torch imported lazily when present.

Example:
    >>> snapshot = captureEnvironment()
    >>> snapshot.pythonVersion.startswith("3.")
    True
"""

from __future__ import annotations

import platform
import subprocess
from dataclasses import asdict, dataclass
from typing import Any

_UNKNOWN_COMMIT = "unknown"


@dataclass(frozen=True, slots=True)
class EnvironmentSnapshot:
    """Immutable record of the runtime environment.

    Attributes:
        pythonVersion: CPython version string.
        platform: Operating-system platform description.
        processor: Processor identifier reported by the OS.
        torchVersion: Installed torch version or ``"not-installed"``.
        cudaVersion: CUDA toolkit version reported by torch, if any.
        gpuName: Name of the first CUDA device, if available.
    """

    pythonVersion: str
    platform: str
    processor: str
    torchVersion: str
    cudaVersion: str | None
    gpuName: str | None

    def toDict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dictionary representation."""
        return asdict(self)


def captureEnvironment(queryGpu: bool = True) -> EnvironmentSnapshot:
    """Capture the current runtime environment.

    Args:
        queryGpu: Ask CUDA which GPU is present. A CPU-only run passes
            ``False``: naming the device initialises CUDA in this process,
            which takes GPU memory another job on the machine may need.

    Returns:
        An :class:`EnvironmentSnapshot` populated from the standard library and,
        when available, from torch.
    """
    torchVersion, cudaVersion, gpuName = _captureTorchInfo(queryGpu)
    return EnvironmentSnapshot(
        pythonVersion=platform.python_version(),
        platform=platform.platform(),
        processor=platform.processor(),
        torchVersion=torchVersion,
        cudaVersion=cudaVersion,
        gpuName=gpuName,
    )


def captureGitCommit() -> str:
    """Return the current git commit hash, or ``"unknown"`` if unavailable.

    Every experiment records the commit it ran at so results are traceable to
    exact source (see "Experiment Awareness"). Failures (no git, not a
    repository, detached environment) degrade gracefully to a sentinel rather
    than raising.
    """
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return _UNKNOWN_COMMIT
    commit = completed.stdout.strip()
    return commit or _UNKNOWN_COMMIT


def _captureTorchInfo(queryGpu: bool = True) -> tuple[str, str | None, str | None]:
    """Return ``(torchVersion, cudaVersion, gpuName)`` if torch is present.

    A GPU that is hidden (``CUDA_VISIBLE_DEVICES=""``) or refuses the query is
    recorded as none, rather than failing the run the snapshot describes.
    """
    try:
        import torch
    except ImportError:
        return "not-installed", None, None
    if not queryGpu:
        return torch.__version__, None, None
    try:
        if not torch.cuda.is_available():
            return torch.__version__, None, None
        return torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)
    except (AssertionError, RuntimeError):
        return torch.__version__, None, None
