"""Importing reusable results from the project this work continues from.

Purpose:
    Bring over the small files that took hours to produce -- mined tile positions,
    weak region labels, the patient split, the graded benchmark and the baseline
    weights -- so nothing is recomputed. Slides are not copied, and the prior
    project is only ever read.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from frozenqc.config.models import AppConfig
from frozenqc.core.exceptions import ConfigurationError
from frozenqc.utils.logging import getLogger

_logger = getLogger(__name__)

# (path in the prior project, destination root in this one, path below that root)
_ITEMS: tuple[tuple[str, str, str], ...] = (
    ("cache/artifactseg/clean", "cacheDir", "artifactseg/clean"),
    ("cache/artifactseg/annotations", "cacheDir", "artifactseg/annotations"),
    ("cache/foundation_models/frozenseg/unet-effnetb0", "cacheDir", "foundation_models/frozenseg/unet-effnetb0"),
    ("cache/qc_models/GrandQC_MPP15.state_dict.pth", "cacheDir", "qc_models/GrandQC_MPP15.state_dict.pth"),
    ("cache/qc_models/LICENCE.md", "cacheDir", "qc_models/LICENCE.md"),
    ("outputs/artifactseg/split.json", "outputsDir", "artifactseg/split.json"),
    ("outputs/artifactseg/benchmark/blind-120", "outputsDir", "artifactseg/benchmark/blind-120"),
)


def importPrior(config: AppConfig) -> dict[str, int]:
    """Copy the reusable files and return how many were copied per item.

    Files that already exist here are left alone, so running it twice is safe.

    Raises:
        ConfigurationError: If ``paths.priorProjectDir`` is not set or missing.
    """
    source = config.paths.priorProjectDir
    if source is None or not source.is_dir():
        raise ConfigurationError("paths.priorProjectDir is not set to an existing directory.")
    copied: dict[str, int] = {}
    for relative, root, below in _ITEMS:
        origin = source / relative
        target = Path(getattr(config.paths, root)) / below
        if not origin.exists():
            _logger.warning("Not in the prior project, skipped: %s", relative)
            copied[relative] = 0
            continue
        files = [origin] if origin.is_file() else [p for p in origin.rglob("*") if p.is_file()]
        count = 0
        for path in files:
            destination = target if origin.is_file() else target / path.relative_to(origin)
            if destination.exists():
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
            count += 1
        copied[relative] = count
    return copied
