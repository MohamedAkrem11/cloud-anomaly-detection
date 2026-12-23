"""Leakage-safe feature engineering: all statistics come from training data."""
import numpy as np
import pandas as pd
from pandas.api import types
from sklearn.base import BaseEstimator, TransformerMixin

RATIOS = [("cpu_usage", "memory_usage"), ("network_traffic", "cpu_usage"),
          ("power_consumption", "cpu_usage"),
          ("num_executed_instructions", "execution_time")]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Add time parts, resource ratios and robust deviation indicators."""

    def fit(self, X: pd.DataFrame, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FeatureEngineer expects a pandas DataFrame")
        self.time_columns_ = [
            c for c in X.columns
            if not types.is_numeric_dtype(X[c])
            and ("time" in c.lower() or "date" in c.lower())
            and pd.to_datetime(X[c].dropna().head(100), errors="coerce",
                               format="mixed").notna().mean() > 0.9]
        num = X.select_dtypes("number").replace([np.inf, -np.inf], np.nan)
        self.numeric_ = list(num.columns)
        self.median_ = num.median()
        mad = (num - self.median_).abs().median()
        self.mad_ = mad.replace(0, np.nan)
        # Ratios are only meaningful for non-negative (unscaled) measurements.
        self.ratios_ = [(a, b) for a, b in RATIOS
                        if a in num and b in num
                        and num[a].min() >= 0 and num[b].min() >= 0]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        missing = set(self.numeric_) - set(X.columns)
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        out = X.copy()
        num = out[self.numeric_].replace([np.inf, -np.inf], np.nan)
        out[self.numeric_] = num
        if self.numeric_:
            z = (0.6745 * (num - self.median_) / self.mad_).abs()
            out["max_robust_z"] = z.max(axis=1).fillna(0)
            out["mean_robust_z"] = z.mean(axis=1).fillna(0)
            out["n_extreme_features"] = (z > 3.5).sum(axis=1)
        for a, b in self.ratios_:
            out[f"{a}_per_{b}"] = num[a] / num[b].where(num[b] > 1e-9)
        for col in self.time_columns_:
            t = pd.to_datetime(out.pop(col), errors="coerce", format="mixed")
            out[f"{col}_hour"] = t.dt.hour
            out[f"{col}_dayofweek"] = t.dt.dayofweek
        return out
