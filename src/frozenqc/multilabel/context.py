"""Handing the answers of a wide view to a closer one.

Purpose:
    One definition, used in training, on test canvases and on slides, of how a map of
    wide answers is cut out and resized for a closer view. If the three differed, the
    network would meet something in use that it never met in training.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as functional

from frozenqc.multilabel.model import CONTEXT_CHANNELS, CONTEXT_STRIDE

LOGIT_LIMIT = 10.0
# Wide answers are kept no finer than this on slides, so nowhere are they used finer.
WIDE_MAP_MPP = 4.0


def coarsen(logits: torch.Tensor, mpp: float) -> tuple[torch.Tensor, float]:
    """Reduce ``(C, H, W)`` answers to the resolution they are kept at on slides."""
    factor = int(round(WIDE_MAP_MPP / mpp))
    if factor <= 1:
        return logits, mpp
    return functional.avg_pool2d(logits[None], factor)[0], mpp * factor


def contextFor(
    answers: torch.Tensor, top: float, left: float, extent: float, viewSize: int
) -> torch.Tensor:
    """Cut out the wide answers under one closer view.

    Args:
        answers: ``(14, H, W)`` logits of the wide view.
        top: Upper edge of the closer view, in pixels of the wide map.
        left: Its left edge.
        extent: Its side, in the same pixels.
        viewSize: Side of the closer view in its own pixels.

    Returns:
        A ``(15, viewSize/4, viewSize/4)`` tensor: the answers between -1 and 1, zero
        outside the map, and a map of ones where there was an answer.
    """
    size = viewSize // CONTEXT_STRIDE
    shrink = max(1, int(extent // size))
    margin = 2 * shrink + 1
    first = [max(0, int(math.floor(edge)) - margin) for edge in (top, left)]
    last = [
        min(limit, int(math.ceil(edge + extent)) + margin)
        for edge, limit in zip((top, left), answers.shape[1:], strict=True)
    ]
    if last[0] <= first[0] or last[1] <= first[1]:
        return torch.zeros((CONTEXT_CHANNELS, size, size), device=answers.device)
    answers = answers[:, first[0] : last[0], first[1] : last[1]]
    top, left = top - first[0], left - first[1]
    height, width = answers.shape[1:]
    steps = (torch.arange(size, device=answers.device, dtype=torch.float32) + 0.5) * extent / size
    rows, columns = top + steps, left + steps
    grid = torch.stack(
        torch.broadcast_tensors(columns[None, :] / width * 2 - 1, rows[:, None] / height * 2 - 1), dim=-1
    )[None]
    source = answers.float()
    if shrink > 1:
        # Averaging first keeps thin findings from falling between the samples.
        source = functional.avg_pool2d(source[None], shrink, ceil_mode=True, count_include_pad=False)[0]
        grid = grid.clone()
        grid[..., 0] = columns[None, :] / (source.shape[2] * shrink) * 2 - 1
        grid[..., 1] = rows[:, None] / (source.shape[1] * shrink) * 2 - 1
    whole = torch.cat([source / LOGIT_LIMIT, torch.ones_like(source[:1])])
    return functional.grid_sample(
        whole[None], grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )[0]


def noContext(count: int, viewSize: int, device: torch.device | str) -> torch.Tensor:
    """Return context that says nothing was seen from further away."""
    size = viewSize // CONTEXT_STRIDE
    return torch.zeros((count, CONTEXT_CHANNELS, size, size), device=device)
