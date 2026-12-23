import pandas as pd
import pytest

from src.data_loader import find_dataset, load_data
from src.data_validation import binarize_label, id_columns, quality_report


def test_loading(tmp_path, frame):
    path = tmp_path / "Cloud_Anomaly_Dataset.csv"
    frame.to_csv(path, index=False)
    assert find_dataset(tmp_path) == path
    assert load_data(path).shape == frame.shape


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_data(tmp_path / "none.csv")


def test_quality_report(frame):
    report = quality_report(frame)
    assert report.loc["cpu_usage", "missing"] == 1
    assert report.loc["memory_usage", "infinite"] == 1
    assert id_columns(frame) == ["vm_id"]


def test_binarize_standardised_label():
    s = pd.Series([-0.25] * 9 + [3.96])
    assert binarize_label(s).sum() == 1
    with pytest.raises(ValueError):
        binarize_label(pd.Series([1, 2, 3]))
