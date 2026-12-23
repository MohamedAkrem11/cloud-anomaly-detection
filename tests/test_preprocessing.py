import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import FeatureEngineer
from src.outlier_detection import compare_methods, iqr_flags
from src.preprocessing import build_preprocessor, clean, split_data


def test_duplicates_removed_and_counted(frame):
    doubled = pd.concat([frame, frame.iloc[:5]])
    out, audit = clean(doubled)
    assert audit["exact_duplicates_removed"] == 5
    assert len(out) == len(frame)


def test_missing_label_column_raises(frame):
    with pytest.raises(KeyError):
        clean(frame.drop(columns="Anomaly status"))


def test_preprocessing_output_is_finite(frame):
    X_train, X_test, _, _, dropped = split_data(clean(frame)[0])
    pre = build_preprocessor().fit(X_train)
    out = pre.transform(X_test)
    assert "vm_id" in dropped
    assert np.isfinite(out.to_numpy()).all()
    assert list(out.columns) == list(pre.transform(X_train).columns)


def test_feature_engineering(frame):
    X = frame.drop(columns=["Anomaly status", "vm_id"])
    out = FeatureEngineer().fit(X).transform(X)
    assert {"cpu_usage_per_memory_usage", "timestamp_hour", "max_robust_z"} <= set(out)


def test_outlier_functions():
    df = pd.DataFrame({"a": [1, 2, 3, 4, 5, 100]})
    assert iqr_flags(df)["a"].tolist() == [False] * 5 + [True]
    assert compare_methods(df).loc["a", "iqr_count"] == 1
