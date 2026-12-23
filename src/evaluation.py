"""Metrics for labelled data and agreement measures for unlabelled data."""
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)


def evaluate(y_true, y_pred, scores) -> dict:
    """Precision, recall, F1, ROC-AUC, PR-AUC, FPR, FNR and the confusion counts."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, scores),
        "pr_auc": average_precision_score(y_true, scores),
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "fnr": fn / (fn + tp) if fn + tp else 0.0,
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def agreement(predictions: pd.DataFrame) -> pd.DataFrame:
    """Jaccard overlap between the anomaly sets of each pair of models."""
    cols = predictions.columns
    out = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
    for a in cols:
        for b in cols:
            either = ((predictions[a] == 1) | (predictions[b] == 1)).sum()
            both = ((predictions[a] == 1) & (predictions[b] == 1)).sum()
            out.loc[a, b] = both / either if either else 1.0
    return out
