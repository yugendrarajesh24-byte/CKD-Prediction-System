import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score


def compute_metrics(y_true, y_pred, probabilities=None):
    metrics = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
    }

    try:
        metrics["precision"] = round(
    float(precision_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )),
    4
)
    except Exception:
        metrics["precision"] = 0.0

    try:
        metrics["recall"] = round(
    float(recall_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )),
    4
)
    except Exception:
        metrics["recall"] = 0.0

    try:
       metrics["f1"] = round(
    float(f1_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )),
    4
)
    except Exception:
        metrics["f1"] = 0.0

    if probabilities is not None and len(np.unique(y_true)) > 1:
        try:
            metrics["roc_auc"] = round(
                float(roc_auc_score(y_true, probabilities)), 4
            )
        except Exception:
            metrics["roc_auc"] = 0.0
    else:
        metrics["roc_auc"] = 0.0

    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred)

    return metrics