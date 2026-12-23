"""Deterministic content hashing and fingerprinting.

Purpose:
    Produce stable SHA-256 fingerprints for configuration objects, dataset
    descriptors and file contents. These fingerprints uniquely identify
    experiments and back the cache-invalidation strategy (see "Dataset
    Fingerprint" / "Configuration Fingerprint" rules).

Responsibilities:
    Pure, side-effect-free hashing helpers. No I/O beyond optional file reading.

Dependencies:
    Standard library only.

Example:
    >>> hashMapping({"patchSize": 224, "model": "UNI2"})[:8]
    'd1c9...'  # doctest: +SKIP
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from frozenqc.core.constants import TEXT_ENCODING

_FILE_CHUNK_BYTES: int = 1 << 20  # 1 MiB streaming chunks


def hashText(text: str) -> str:
    """Return the hex SHA-256 digest of ``text``."""
    return hashlib.sha256(text.encode(TEXT_ENCODING)).hexdigest()


def hashMapping(mapping: Mapping[str, Any]) -> str:
    """Return a stable SHA-256 digest of a JSON-serialisable mapping.

    Keys are sorted so that logically identical mappings always hash to the same
    value regardless of insertion order.

    Args:
        mapping: A JSON-serialisable mapping.

    Returns:
        The hex SHA-256 digest.
    """
    canonical = json.dumps(mapping, sort_keys=True, separators=(",", ":"), default=str)
    return hashText(canonical)


def hashFile(path: Path) -> str:
    """Return the hex SHA-256 digest of a file's bytes, read in chunks.

    Args:
        path: Path to an existing file.

    Returns:
        The hex SHA-256 digest of the file content.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(_FILE_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()
