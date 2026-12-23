"""Preprocessing layer.

Purpose:
    Prepare slides for patching by detecting tissue. Tissue detection is
    mandatory: patches are never extracted from an entire slide, only from
    regions the tissue mask marks as tissue.

Responsibilities:
    Tissue-mask computation (and, in later milestones, colour normalisation).
    Operates on images provided by the WSI layer; it never opens slides itself.

Dependencies:
    Standard library, NumPy, OpenCV, and the core/wsi layers.
"""

from __future__ import annotations
