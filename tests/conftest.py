import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def frame() -> pd.DataFrame:
    """Small synthetic table used only for testing the code."""
    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame({
        "vm_id": [f"vm{i}" for i in range(n)],
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="h").astype(str),
        "cpu_usage": rng.uniform(1, 100, n),
        "memory_usage": rng.uniform(1, 100, n),
        "task_type": rng.choice(["io", "compute", "network"], n),
        "Anomaly status": (rng.random(n) < 0.1).astype(int),
    })
    df.loc[0, "cpu_usage"] = np.nan
    df.loc[1, "memory_usage"] = np.inf
    return df
