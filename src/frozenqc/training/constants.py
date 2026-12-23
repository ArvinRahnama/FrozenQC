"""Training layer constants.

Purpose:
    Centralise the fixed strings and file names the training engine, its
    checkpoints and its metrics share, so they are declared exactly once.

Responsibilities:
    Hold immutable identifiers only. Tunables live in ``config.yaml``.

Dependencies:
    Standard library only.
"""

from __future__ import annotations

from typing import Final

# Output sub-directory for per-run training artifacts.
TRAINING_DIRNAME: Final[str] = "training"

# Checkpoint file names (TRAINING_ENGINE.md -> Checkpoints).
CHECKPOINT_LAST: Final[str] = "last.pt"
CHECKPOINT_BEST_AUC: Final[str] = "best_auc.pt"
CHECKPOINT_BEST_LOSS: Final[str] = "best_loss.pt"
CHECKPOINT_BEST_ACCURACY: Final[str] = "best_accuracy.pt"

# Metric keys (also the ``training.monitorMetric`` vocabulary).
METRIC_ACCURACY: Final[str] = "accuracy"
METRIC_BALANCED_ACCURACY: Final[str] = "balanced_accuracy"
METRIC_PRECISION: Final[str] = "precision"
METRIC_RECALL: Final[str] = "recall"
METRIC_SENSITIVITY: Final[str] = "sensitivity"
METRIC_SPECIFICITY: Final[str] = "specificity"
METRIC_F1: Final[str] = "f1"
METRIC_ROC_AUC: Final[str] = "roc_auc"
METRIC_PR_AUC: Final[str] = "pr_auc"
METRIC_MCC: Final[str] = "mcc"
METRIC_COHEN_KAPPA: Final[str] = "cohen_kappa"
# Brier is the only proper scoring rule in the panel: it penalises a
# confidently wrong probability far harder than a hedged one, which is
# exactly the failure a ranking metric such as AUC cannot see.
METRIC_BRIER: Final[str] = "brier"
METRIC_LOSS: Final[str] = "loss"

# Optimisation direction of the monitored quantity.
MODE_MAX: Final[str] = "max"
MODE_MIN: Final[str] = "min"


# Monitored quantities where a smaller number is a better model. Everything
# else in the panel is a score to maximise.
_MINIMISED_METRICS: Final[frozenset[str]] = frozenset({METRIC_LOSS, METRIC_BRIER})


def monitorMode(metric: str) -> str:
    """Return whether a monitored metric should be maximised or minimised."""
    return MODE_MIN if metric in _MINIMISED_METRICS else MODE_MAX
