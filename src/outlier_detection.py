"""Univariate and multivariate outlier flags. Rows are flagged, never removed."""
import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.covariance import MinCovDet


def _check(df: pd.DataFrame) -> pd.DataFrame:
    num = df.select_dtypes("number")
    if num.empty:
        raise ValueError("No numeric columns available")
    return num


def iqr_flags(df: pd.DataFrame, k: float = 1.5) -> pd.DataFrame:
    """Outside [Q1 - k*IQR, Q3 + k*IQR]."""
    num = _check(df)
    q1, q3 = num.quantile(0.25), num.quantile(0.75)
    iqr = q3 - q1
    return ((num < q1 - k * iqr) | (num > q3 + k * iqr)) & (iqr > 0)


def zscore_flags(df: pd.DataFrame, threshold: float = 3.0) -> pd.DataFrame:
    """|x - mean| / std above the threshold."""
    num = _check(df)
    z = (num - num.mean()) / num.std(ddof=0).replace(0, np.nan)
    return z.abs() > threshold


def modified_zscore_flags(df: pd.DataFrame, threshold: float = 3.5) -> pd.DataFrame:
    """0.6745 * |x - median| / MAD above the threshold."""
    num = _check(df)
    med = num.median()
    mad = (num - med).abs().median().replace(0, np.nan)
    return (0.6745 * (num - med) / mad).abs() > threshold


def mahalanobis_flags(df: pd.DataFrame, quantile: float = 0.999,
                      sample: int = 10_000, seed: int = 42) -> pd.Series:
    """Robust Mahalanobis distance (MCD) against a chi-square cut-off."""
    num = _check(df)
    num = num.fillna(num.median())
    num = num.loc[:, num.std() > 0]
    mcd = MinCovDet(random_state=seed).fit(num.sample(min(sample, len(num)),
                                                      random_state=seed))
    return pd.Series(mcd.mahalanobis(num) > chi2.ppf(quantile, num.shape[1]),
                     index=num.index)


def compare_methods(df: pd.DataFrame) -> pd.DataFrame:
    """Count and percentage of flagged values per column and method."""
    methods = {"iqr": iqr_flags, "zscore": zscore_flags,
               "modified_z": modified_zscore_flags}
    parts = {}
    for name, fn in methods.items():
        flags = fn(df)
        parts[f"{name}_count"] = flags.sum()
        parts[f"{name}_pct"] = (100 * flags.mean()).round(2)
    return pd.DataFrame(parts)
