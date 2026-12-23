"""The artifact classes, read from ``configs/taxonomy.yaml``.

Purpose:
    One definition of every class for labels, model, reports and documentation. The
    file is checked against the inherited class indices, because the synthetic
    generators and the baseline model are numbered by those.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from frozenqc.artifactseg.constants import CLASS_COLOURS, CLASS_NAMES
from frozenqc.core.constants import TEXT_ENCODING
from frozenqc.core.exceptions import ConfigurationError

TAXONOMY_PATH = Path(__file__).resolve().parents[3] / "configs" / "taxonomy.yaml"

# The inherited vocabulary starts with background and tissue, which are not
# artifacts, so channel k of this model is class k + 2 of that one.
BASELINE_OFFSET = 2

FAMILIES = frozenset(
    {"freezing", "sectioning", "staining", "mounting", "scanning", "contamination"}
)
LAYERS = frozenset({"section", "above", "optics"})
ENCODINGS = frozenset({"field", "object"})


@dataclass(frozen=True, slots=True)
class ArtifactClass:
    """One class of the taxonomy; the YAML file documents each attribute."""

    id: int
    name: str
    label: str
    family: str
    encoding: str
    layer: str
    hides: bool
    scale: str
    definition: str
    confounders: tuple[str, ...]
    labels: tuple[str, ...]
    zoom: tuple[float, float]
    smallest: float

    @property
    def colour(self) -> tuple[int, int, int]:
        """Return the overlay colour, RGB."""
        return CLASS_COLOURS[self.name]


@lru_cache(maxsize=4)
def loadTaxonomy(path: Path = TAXONOMY_PATH) -> tuple[ArtifactClass, ...]:
    """Return the validated classes in channel order.

    Raises:
        ConfigurationError: If an entry is malformed or out of step with the
            inherited class indices.
    """
    entries = yaml.safe_load(path.read_text(encoding=TEXT_ENCODING))["classes"]
    classes = []
    for entry in entries:
        try:
            item = ArtifactClass(
                **{
                    **entry,
                    "confounders": tuple(entry["confounders"]),
                    "labels": tuple(entry["labels"]),
                    "zoom": tuple(float(edge) for edge in entry["zoom"]),
                }
            )
        except (TypeError, KeyError) as error:
            raise ConfigurationError(f"Malformed taxonomy entry {entry!r}: {error}") from error
        if (
            item.family not in FAMILIES
            or item.layer not in LAYERS
            or item.encoding not in ENCODINGS
        ):
            raise ConfigurationError(f"Unknown family, layer or encoding for {item.name!r}.")
        classes.append(item)
    expected = CLASS_NAMES[BASELINE_OFFSET:]
    if tuple(item.name for item in classes) != expected or [item.id for item in classes] != list(
        range(len(expected))
    ):
        raise ConfigurationError(f"The taxonomy must list {', '.join(expected)} with ids from 0.")
    return tuple(classes)


CLASSES = loadTaxonomy()
CHANNEL_NAMES: tuple[str, ...] = tuple(item.name for item in CLASSES)
CHANNEL_COUNT = len(CLASSES)
ICE_CHANNEL = CHANNEL_NAMES.index("iceCrystal")
# Individual ice voids are a measurable structure, not a fourteenth artifact.
# They travel beside the classes as one extra channel.
VOID_CHANNEL = CHANNEL_COUNT
TARGET_COUNT = CHANNEL_COUNT + 1


def bit(channel: int) -> int:
    """Return the bit of a channel in a packed ``uint16`` mask."""
    return 1 << channel


# Voids are a few microns wide and cannot be made out in wider views than this.
VOID_ZOOM = (0.25, 1.0)
# Views are drawn with some jitter around the nominal zoom.
_ZOOM_TOLERANCE = 1.3


def hiddenBits(mpp: float) -> int:
    """Return the bits of everything that cannot be recognised at a zoom."""
    ranges = [item.zoom for item in CLASSES] + [VOID_ZOOM]
    return sum(
        bit(channel)
        for channel, (finest, coarsest) in enumerate(ranges)
        if not finest / _ZOOM_TOLERANCE <= mpp <= coarsest * _ZOOM_TOLERANCE
    )


def bitsOf(*names: str) -> int:
    """Return the combined bits of several classes."""
    return sum(bit(CHANNEL_NAMES.index(name)) for name in names)
