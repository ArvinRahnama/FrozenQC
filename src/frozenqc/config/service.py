"""Loading the configuration.

Purpose:
    Merge ``configs/default.yaml`` with the machine's own ``configs/paths.local.yaml``
    and any ``section.key=value`` overrides, and return a validated
    :class:`AppConfig`. An unknown key is an error: a misspelt setting that was
    silently ignored would run a different experiment from the one described.
"""

from __future__ import annotations

import types
import typing
from collections.abc import Mapping, Sequence
from dataclasses import MISSING, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

from frozenqc.config.models import AppConfig
from frozenqc.core.constants import TEXT_ENCODING
from frozenqc.core.exceptions import ConfigurationError

DEFAULT_CONFIG = Path("configs/default.yaml")
LOCAL_PATHS = Path("configs/paths.local.yaml")


def loadConfig(
    path: Path = DEFAULT_CONFIG,
    localPaths: Path | None = LOCAL_PATHS,
    overrides: Sequence[str] = (),
) -> AppConfig:
    """Return the validated configuration.

    Args:
        path: The committed configuration file.
        localPaths: Machine-specific file merged on top when it exists. It is not
            committed, because it holds the addresses of the slides.
        overrides: ``section.key=value`` strings; values are parsed as YAML.

    Raises:
        ConfigurationError: On a missing file, unknown key or invalid value.
    """
    data = _readYaml(path)
    if localPaths is not None and localPaths.is_file():
        data = _merge(data, _readYaml(localPaths))
    for override in overrides:
        key, separator, raw = override.partition("=")
        if not separator or not key.strip():
            raise ConfigurationError(f"Override {override!r} is not of the form section.key=value.")
        nested: Any = yaml.safe_load(raw)
        for part in reversed(key.strip().split(".")):
            nested = {part: nested}
        data = _merge(data, nested)
    return _build(AppConfig, data, "")


def _readYaml(path: Path) -> dict[str, Any]:
    """Read one YAML mapping."""
    if not path.is_file():
        raise ConfigurationError(f"Configuration file not found: {path}")
    loaded = yaml.safe_load(path.read_text(encoding=TEXT_ENCODING)) or {}
    if not isinstance(loaded, dict):
        raise ConfigurationError(f"{path} must contain a mapping.")
    return loaded


def _merge(base: Mapping[str, Any], extra: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``base`` with ``extra`` merged over it, mapping by mapping."""
    merged = dict(base)
    for key, value in extra.items():
        current = merged.get(key)
        if isinstance(current, Mapping) and isinstance(value, Mapping):
            merged[key] = _merge(current, value)
        else:
            merged[key] = value
    return merged


def _build(kind: Any, data: Any, where: str) -> Any:
    """Build one dataclass from a mapping, checking keys and types."""
    if not isinstance(data, Mapping):
        raise ConfigurationError(f"{where or 'configuration'} must be a mapping.")
    hints = typing.get_type_hints(kind)
    known = {item.name: item for item in fields(kind)}
    unknown = sorted(set(data) - set(known))
    if unknown:
        raise ConfigurationError(f"Unknown setting(s) in {where or 'the root'}: {', '.join(unknown)}.")
    values: dict[str, Any] = {}
    for name, item in known.items():
        label = f"{where}.{name}" if where else name
        if name in data:
            values[name] = _coerce(hints[name], data[name], label)
        elif item.default is MISSING and item.default_factory is MISSING:
            raise ConfigurationError(f"Missing setting: {label}.")
    return kind(**values)


def _coerce(hint: Any, value: Any, label: str) -> Any:
    """Convert a YAML value to the type a field declares."""
    origin = typing.get_origin(hint)
    if origin in (typing.Union, types.UnionType):
        if value is None:
            return None
        hint = next(arg for arg in typing.get_args(hint) if arg is not type(None))
        origin = typing.get_origin(hint)
    if is_dataclass(hint):
        return _build(hint, value, label)
    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise ConfigurationError(f"{label} must be a list.")
        inner = typing.get_args(hint)[0]
        return tuple(_coerce(inner, item, f"{label}[{i}]") for i, item in enumerate(value))
    if origin is dict:
        if not isinstance(value, Mapping):
            raise ConfigurationError(f"{label} must be a mapping.")
        inner = typing.get_args(hint)[1]
        return {str(key): _coerce(inner, item, f"{label}.{key}") for key, item in value.items()}
    if hint is Path:
        return Path(str(value))
    if hint is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if not isinstance(value, hint) or (hint is int and isinstance(value, bool)):
        raise ConfigurationError(f"{label} must be {hint.__name__}, got {value!r}.")
    return value
