"""Data quality checks. Nothing here modifies the data."""
import re

import numpy as np
import pandas as pd
from pandas.api import types
from sklearn.metrics import roc_auc_score


def quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: type, missing, infinite, cardinality, dominance."""
    rows = []
    for col in df.columns:
        s = df[col]
        numeric = types.is_numeric_dtype(s)
        rows.append({
            "column": col, "dtype": str(s.dtype),
            "missing": int(s.isna().sum()),
            "missing_pct": round(100 * s.isna().mean(), 2),
            "infinite": int(np.isinf(s).sum()) if numeric else 0,
            "negative": int((s < 0).sum()) if numeric else 0,
            "unique": int(s.nunique()),
            "top_value_pct": round(100 * s.value_counts(normalize=True).max(), 2)
            if s.notna().any() else 100.0,
        })
    return pd.DataFrame(rows).set_index("column")


def id_columns(df: pd.DataFrame) -> list[str]:
    """Columns whose name marks them as identifiers (e.g. vm_id, ID)."""
    pattern = re.compile(r"(^|[_\s])id($|[_\s])", re.IGNORECASE)
    return [c for c in df.columns if pattern.search(c)]


def constant_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if df[c].nunique(dropna=False) <= 1]


def binarize_label(series: pd.Series) -> pd.Series:
    """Map a two-valued label to 0 (majority) and 1 (minority = anomaly).

    Works for 0/1, text labels and standardised labels.
    """
    counts = series.dropna().value_counts()
    if len(counts) != 2:
        raise ValueError(f"Label must have exactly 2 values, found {len(counts)}: "
                         f"{counts.head().to_dict()}")
    return series.map({counts.index[0]: 0, counts.index[1]: 1})


def leakage_scan(X: pd.DataFrame, y: pd.Series) -> pd.Series:
    """Single-feature ROC-AUC (direction-free) for every numeric column."""
    scores = {}
    for col in X.select_dtypes("number").columns:
        values = X[col].replace([np.inf, -np.inf], np.nan)
        values = values.fillna(values.median()).fillna(0)
        auc = roc_auc_score(y, values)
        scores[col] = max(auc, 1 - auc)
    return pd.Series(scores, dtype=float).sort_values(ascending=False)
