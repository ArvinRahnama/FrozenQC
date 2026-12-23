"""Whole-slide-image (WSI) layer.

Purpose:
    Own all interaction with the slide file format. A WSI is a multi-resolution
    virtual microscope, never a plain image: this layer opens slides, exposes
    their metadata (dimensions, pyramid levels, MPP, magnification, vendor),
    reads regions and thumbnails, and provides the magnification/level geometry
    used by downstream tissue detection and patching.

Responsibilities:
    Slide reading and geometry only. Exactly one component (the OpenSlide
    adapter) talks to OpenSlide. No tissue detection, patching or normalisation
    happens here.

Dependencies:
    Standard library, OpenSlide, NumPy, Pillow; and the core/dataset layers.
"""

from __future__ import annotations
