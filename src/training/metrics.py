from typing import Dict, List, Tuple
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def compute_classification_metrics(
    y_true: List[int] | np.ndarray,
    y_pred: List[int] | np.ndarray,
    num_classes: int = 12,
) -> Dict[str, float]:
    """
    Calculates Overall Accuracy, Macro-F1, and Weighted-F1 across active classes.
    """
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)

    present_labels = np.unique(y_t)

    oa = float(accuracy_score(y_t, y_p))
    macro_f1 = float(
        f1_score(y_t, y_p, labels=present_labels, average="macro", zero_division=0)
    )
    weighted_f1 = float(
        f1_score(y_t, y_p, labels=present_labels, average="weighted", zero_division=0)
    )

    return {
        "overall_accuracy": oa,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    }


def compute_normalized_confusion_matrix(
    y_true: List[int] | np.ndarray,
    y_pred: List[int] | np.ndarray,
    num_classes: int = 12,
) -> np.ndarray:
    """
    Generates a row-normalized (recall-based) confusion matrix of shape (num_classes, num_classes).
    """
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)

    all_labels = list(range(num_classes))
    cm = confusion_matrix(y_t, y_p, labels=all_labels).astype(np.float32)

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)
    return cm_norm