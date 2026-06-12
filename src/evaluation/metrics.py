"""Shared classification metrics for FinSight AI.

Every model (baseline or deep) reports through this one function, so the
final comparison table in step 10 is guaranteed to be apples-to-apples.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.data.features import LABEL_MAP, LABEL_NAMES

# Fixed class order [0, 1, 2] = [DOWN, SIDEWAYS, UP] for every report.
CLASS_IDS = sorted(LABEL_NAMES)


def classification_metrics(y_true, y_pred) -> dict:
    """Compute the full metric set for a 3-class prediction.

    Returns a dict with scalar headline metrics first (easy to put in a
    table), then per-class detail and the confusion matrix.

    directional_accuracy = accuracy computed only on days whose TRUE label
    is UP or DOWN. It answers: "when the market actually moved, did the
    model call the right direction?" — sideways days are excluded.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASS_IDS, average="macro", zero_division=0
    )
    per_p, per_r, per_f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASS_IDS, average=None, zero_division=0
    )

    moved = np.isin(y_true, [LABEL_MAP["UP"], LABEL_MAP["DOWN"]])
    directional_acc = (
        accuracy_score(y_true[moved], y_pred[moved]) if moved.any() else float("nan")
    )

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "directional_accuracy": float(directional_acc),
        "per_class": {
            LABEL_NAMES[c]: {
                "precision": float(per_p[i]),
                "recall": float(per_r[i]),
                "f1": float(per_f1[i]),
                "support": int(support[i]),
            }
            for i, c in enumerate(CLASS_IDS)
        },
        # Rows = true class, columns = predicted class, order DOWN/SIDEWAYS/UP.
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=CLASS_IDS).tolist(),
    }


SCALAR_KEYS = [
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "directional_accuracy",
]


def scalar_metrics(metrics: dict) -> dict:
    """Just the headline numbers — handy for building comparison tables."""
    return {k: metrics[k] for k in SCALAR_KEYS}
