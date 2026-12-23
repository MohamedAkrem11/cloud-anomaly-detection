"""Cleaning, splitting and the reusable preprocessing pipeline."""
import logging

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src import config
from src.data_validation import binarize_label, constant_columns, id_columns
from src.feature_engineering import FeatureEngineer

log = logging.getLogger(__name__)


def clean(df: pd.DataFrame, label: str | None = config.LABEL_COLUMN):
    """Remove exact duplicates and unlabelled rows; report every removal.

    Extreme values are deliberately kept: they may be the anomalies.
    """
    audit = {"rows_in": len(df)}
    out = df.replace([np.inf, -np.inf], np.nan).drop_duplicates()
    audit["exact_duplicates_removed"] = len(df) - len(out)
    if label:
        if label not in out.columns:
            raise KeyError(f"Label '{label}' not found. Columns: {list(out.columns)}. "
                           "Edit LABEL_COLUMN in src/config.py.")
        before = len(out)
        out = out.dropna(subset=[label])
        audit["unlabelled_rows_removed"] = before - len(out)
    audit["rows_out"] = len(out)
    log.info("Cleaning audit: %s", audit)
    return out.reset_index(drop=True), audit


def split_data(df: pd.DataFrame, label: str | None = config.LABEL_COLUMN):
    """Return X_train, X_test, y_train, y_test and the dropped columns."""
    y = binarize_label(df[label]).astype(int) if label else None
    X = df.drop(columns=[label]) if label else df.copy()
    X_train, X_test = train_test_split(
        X, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y)
    dropped = sorted(set(id_columns(X_train)) | set(constant_columns(X_train))
                     | (set(config.EXCLUDE_COLUMNS) & set(X.columns)))
    y_train = y.loc[X_train.index] if label else None
    y_test = y.loc[X_test.index] if label else None
    return (X_train.drop(columns=dropped), X_test.drop(columns=dropped),
            y_train, y_test, dropped)


def build_preprocessor(scaler=None) -> Pipeline:
    """Feature engineering, imputation, encoding and scaling in one object."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", scaler or RobustScaler())])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 max_categories=20, sparse_output=False))])
    columns = ColumnTransformer([
        ("num", numeric, make_column_selector(dtype_include="number")),
        ("cat", categorical, make_column_selector(dtype_exclude="number")),
    ], verbose_feature_names_out=False).set_output(transform="pandas")
    return Pipeline([("features", FeatureEngineer()), ("columns", columns)])
