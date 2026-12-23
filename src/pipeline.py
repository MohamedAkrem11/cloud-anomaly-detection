"""Shared steps used by the notebooks and by run_pipeline.py."""
import joblib

from src import config
from src.data_loader import load_data
from src.preprocessing import build_preprocessor, clean, split_data

SPLIT_FILE = config.PROCESSED_DIR / "split.joblib"


def prepare_data() -> dict:
    """Clean, split, fit the preprocessor on training data only, and save."""
    df, audit = clean(load_data())
    X_train, X_test, y_train, y_test, dropped = split_data(df)
    pre = build_preprocessor().fit(X_train)
    data = {"X_train_raw": X_train, "X_test_raw": X_test,
            "X_train": pre.transform(X_train), "X_test": pre.transform(X_test),
            "y_train": y_train, "y_test": y_test,
            "dropped": dropped, "audit": audit}
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(data, SPLIT_FILE)
    joblib.dump(pre, config.MODELS_DIR / "preprocessor.joblib")
    return data


def load_prepared() -> dict:
    return joblib.load(SPLIT_FILE) if SPLIT_FILE.exists() else prepare_data()
