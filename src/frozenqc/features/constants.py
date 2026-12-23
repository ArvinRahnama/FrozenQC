"""Names shared by the exported-model bundles."""

from __future__ import annotations

from typing import Final

# Sub-directory of the cache that holds exported model bundles.
FOUNDATION_MODELS_DIRNAME: Final[str] = "foundation_models"

# Global average pooling over the deepest encoder stages, concatenated.
POOL_GAP_MULTISCALE: Final[str] = "gap_multiscale"
