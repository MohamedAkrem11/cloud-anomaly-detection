"""Locate and load the raw CSV file."""
import logging
from pathlib import Path

import pandas as pd

from src import config

log = logging.getLogger(__name__)
SKIP = {"processed", "reports", "models", "tests", ".venv", "venv", ".git"}


def find_dataset(root: Path = config.ROOT, stem: str = config.DATASET_STEM) -> Path:
    """Return the CSV matching ``stem``, or the only CSV found under ``root``."""
    files = [p for p in Path(root).rglob("*.csv")
             if not SKIP & set(p.relative_to(root).parts[:-1])]
    named = [p for p in files if p.stem.lower() == stem.lower()]
    if named:
        return sorted(named, key=lambda p: len(p.parts))[0]
    if len(files) == 1:
        return files[0]
    names = [str(p.relative_to(root)) for p in files]
    raise FileNotFoundError(
        f"Expected '{stem}.csv' under {root}. CSV files found: {names}. "
        "Set DATASET_STEM in src/config.py.")


def load_data(path: Path | None = None) -> pd.DataFrame:
    """Load the dataset, raising a clear error for a missing or empty file."""
    path = Path(path) if path else find_dataset()
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Dataset is empty: {path}")
    df.columns = df.columns.str.strip()
    log.info("Loaded %s with shape %s", path.name, df.shape)
    return df
