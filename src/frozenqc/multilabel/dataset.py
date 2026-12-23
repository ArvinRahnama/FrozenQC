"""Tiles for the multi-label model, read from slides on demand."""

from __future__ import annotations

import numpy as np

from frozenqc.artifactseg.dataset import SlidePixelCache, TileSpec
from frozenqc.multilabel.targets import MultiLabelAugmenter, MultiLabelCompositor


class MultiLabelTiles:
    """A sequence of ``(image, targets, patientId)`` built from mined positions.

    Training tiles are composed afresh every epoch. Validation tiles depend only on
    their index, so every epoch and every model is scored on the same images.
    """

    def __init__(
        self,
        specs: tuple[TileSpec, ...],
        pixels: SlidePixelCache,
        compositor: MultiLabelCompositor,
        tileSize: int,
        mpp: float,
        seed: int,
        augmenter: MultiLabelAugmenter | None = None,
    ) -> None:
        self.specs = specs
        self._pixels = pixels
        self._compositor = compositor
        self._tileSize = tileSize
        self._mpp = mpp
        self._seed = seed
        self._augmenter = augmenter
        self.epoch = 0

    def __len__(self) -> int:
        """Return the number of tiles."""
        return len(self.specs)

    def __getitem__(self, key: int | tuple[int, int]) -> tuple[np.ndarray, np.ndarray, str]:
        """Return one tile.

        Args:
            key: An index, or ``(epoch, index)``. The sampler sends the epoch with
                every index because loader processes outlive an epoch and would
                otherwise keep composing the first one.
        """
        epoch, index = key if isinstance(key, tuple) else (0, key)
        spec = self.specs[index]
        image = self._pixels.read(spec.slideId, spec.x, spec.y, self._tileSize, self._mpp)
        rng = np.random.default_rng([self._seed, epoch, index])
        tile = self._compositor.composeTile(image, rng)
        pixels, targets = tile.image, tile.targets
        if self._augmenter is not None:
            pixels, targets = self._augmenter.apply(pixels, targets, rng)
        return np.ascontiguousarray(pixels), np.ascontiguousarray(targets), spec.patientId


class EpochSampler:
    """Draws a fixed number of tiles per epoch, mixing a window of slides at a time.

    Opening a slide is slow and holding it open is cheap, so tiles are shuffled
    within groups of slides rather than across the cohort. Yields ``(epoch, index)``.
    """

    def __init__(
        self, specs: tuple[TileSpec, ...], tilesPerEpoch: int, seed: int, slidesPerWindow: int = 16
    ) -> None:
        self._bySlide: dict[str, list[int]] = {}
        for index, spec in enumerate(specs):
            self._bySlide.setdefault(spec.slideId, []).append(index)
        self._count = min(tilesPerEpoch, len(specs)) if tilesPerEpoch > 0 else len(specs)
        self._total = len(specs)
        self._seed = seed
        self._window = slidesPerWindow
        self.epoch = 0

    def __len__(self) -> int:
        """Return how many tiles one epoch yields."""
        return self._count

    def __iter__(self):
        """Yield the epoch's tiles."""
        rng = np.random.default_rng([self._seed, self.epoch])
        chosen = rng.choice(self._total, self._count, replace=False)
        wanted = np.zeros(self._total, dtype=bool)
        wanted[chosen] = True
        slides = sorted(self._bySlide)
        rng.shuffle(slides)
        for start in range(0, len(slides), self._window):
            group = [
                index
                for slide in slides[start : start + self._window]
                for index in self._bySlide[slide]
                if wanted[index]
            ]
            rng.shuffle(group)
            yield from ((self.epoch, index) for index in group)


def collate(batch: list[tuple[np.ndarray, np.ndarray, str]]):
    """Stack a batch as compact integer tensors; widening happens on the GPU."""
    import torch

    images = torch.from_numpy(np.stack([item[0] for item in batch]))
    targets = torch.from_numpy(np.stack([item[1] for item in batch]).astype(np.int32))
    return images, targets, [item[2] for item in batch]
