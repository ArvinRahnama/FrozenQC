"""Where untouched slides may hold artifacts that nobody has labelled.

Purpose:
    Artifacts are drawn into real tissue, and whatever that tissue already had is
    called absent. For most artifacts nothing measures what it already had, so a real
    tear or a real blurred stripe teaches the network that such things are normal.

    An earlier model looks at the untouched slides first. Where it believes it sees
    one of those artifacts, the label becomes unknown. Its opinion is never a label:
    it can only take a claim away.

    For folds there is a measurement, so there the opinion is used differently: a
    fold seen where the tissue is not even dark is a mistake, and views are placed on
    such spots to practise.
"""

from __future__ import annotations

import numpy as np

from frozenqc.multilabel.taxonomy import CLASSES, bitsOf

MAP_MPP = 4.0
# Wide views only: a slide takes seconds, and single voids are measured anyway.
CLOSEST = 2.0
# Classes that no measurement on real tissue covers.
UNMEASURED_BITS = sum(bitsOf(item.name) for item in CLASSES if "measured" not in item.labels)
FOLD_BIT = bitsOf("fold")


def mistakenFolds(doubt: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Return where an earlier model saw folds in tissue that is not dark.

    Args:
        doubt: Packed claims of the earlier model, at :data:`MAP_MPP`.
        folds: The measured fold map, at twice that size per pixel or any other.

    Returns:
        A boolean map the size of ``folds``.
    """
    rows = ((np.arange(folds.shape[0]) + 0.5) * doubt.shape[0] / folds.shape[0]).astype(int)
    columns = ((np.arange(folds.shape[1]) + 0.5) * doubt.shape[1] / folds.shape[1]).astype(int)
    claimed = (doubt[np.ix_(rows, columns)] & FOLD_BIT) != 0
    return claimed & (folds == 0)
