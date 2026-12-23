"""Constants for the colour-normalization layer.

Purpose:
    Hold fixed values intrinsic to the stain-normalization algorithms. Tunable
    parameters (the selected method, Macenko thresholds, the Reinhard target)
    live in ``config.yaml``; only intrinsic, non-tunable identifiers live here.

Dependencies:
    Standard library only.
"""

from __future__ import annotations

from typing import Final

# Supported normalization methods (selected via ``normalization.method``).
METHOD_NONE: Final[str] = "none"
METHOD_MACENKO: Final[str] = "macenko"
METHOD_REINHARD: Final[str] = "reinhard"
METHOD_VAHADANE: Final[str] = "vahadane"

SUPPORTED_METHODS: Final[tuple[str, ...]] = (
    METHOD_NONE,
    METHOD_MACENKO,
    METHOD_REINHARD,
    METHOD_VAHADANE,
)

# 8-bit RGB dynamic range; the maximum intensity a normalised pixel can take.
MAX_INTENSITY: Final[float] = 255.0

# Canonical H&E reference stain matrix and maximum stain concentrations used as
# the Macenko normalization target (Macenko et al., 2009; the values are those of
# the widely used reference implementation). Columns are the haematoxylin and
# eosin optical-density vectors in RGB order.
MACENKO_REFERENCE_STAINS: Final[tuple[tuple[float, float], ...]] = (
    (0.5626, 0.2159),
    (0.7201, 0.8012),
    (0.4062, 0.5581),
)
MACENKO_REFERENCE_MAX_CONCENTRATION: Final[tuple[float, float]] = (1.9705, 1.0308)

# Percentile used when normalising Macenko stain concentrations (robust maximum).
MACENKO_CONCENTRATION_PERCENTILE: Final[float] = 99.0

# Minimum number of above-threshold optical-density pixels required to estimate a
# stain matrix; below this a patch is left unchanged (too little tissue to fit).
MACENKO_MIN_OD_PIXELS: Final[int] = 64

# Vahadane stain separation (sparse dictionary learning). The stain matrix has
# two atoms (haematoxylin, eosin); the fit is capped to a random subsample of
# tissue pixels and a bounded number of iterations to keep the per-patch cost
# tractable, since dictionary learning is heavier than Macenko's SVD geometry.
VAHADANE_STAIN_COUNT: Final[int] = 2
VAHADANE_MAX_FIT_PIXELS: Final[int] = 2048
VAHADANE_MAX_ITER: Final[int] = 100

# Iteration cap for the inner coordinate-descent sparse-coding step of the
# dictionary fit. scikit-learn pins that solver's duality-gap tolerance at 1e-8
# (see `_sparse_encode_precomputed`) and exposes only its iteration cap, so the cap
# is the sole lever on how close to that tolerance the fit gets. The scikit-learn
# default of 1000 is far too low: measured over real TCGA-GBM patches it leaves a
# stain matrix short of convergence on ~1.5% of patches — those with co-localised
# or faint stains, precisely the regime Vahadane is chosen for over Macenko — each
# emitting a ConvergenceWarning per unconverged pixel block. Raising the cap is a
# cap, not a target: a converged fit stops early, so on a 478-patch real-tissue
# sample the wall-clock was flat (23.2 s) from 1000 through 200000 iterations. At
# this value >99% of real patches reach the 1e-8 gap; the residual is handled by a
# scoped ConvergenceWarning suppression in ``VahadaneNormalizer.normalizeBatch``
# (there is no hard floor, but the co-localised tail is long and its effect on the
# reconstructed uint8 patch is <=2 grey levels, so chasing it with an ever-higher
# cap is neither necessary nor sufficient).
VAHADANE_TRANSFORM_MAX_ITER: Final[int] = 50000

# Conversion factors between OpenCV's 8-bit CIELAB encoding (L in [0, 255], a and
# b in [0, 255] centred on 128) and the standard CIELAB range (L in [0, 100],
# a and b in [-128, 127]), so the Reinhard target can be expressed in the
# familiar standard units.
LAB_L_SCALE: Final[float] = 100.0 / 255.0
LAB_AB_OFFSET: Final[float] = 128.0
