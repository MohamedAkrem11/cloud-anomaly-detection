import numpy as np
import pytest

from src.anomaly_detection import Detector
from src.evaluation import evaluate


@pytest.fixture
def X():
    data = np.random.default_rng(1).normal(size=(200, 3))
    data[0] = 15
    return data


@pytest.mark.parametrize("name", ["baseline", "isolation_forest", "lof", "ocsvm"])
def test_predictions_and_scores(name, X):
    det = Detector(name).fit(X)
    assert set(det.predict(X)) <= {0, 1}
    assert np.isfinite(det.score(X)).all()
    assert det.predict(X[:1])[0] == 1


def test_invalid_input():
    with pytest.raises(ValueError):
        Detector("unknown")
    with pytest.raises(ValueError):
        Detector("baseline").fit(np.array([[np.nan]]))


def test_metrics():
    m = evaluate([0, 0, 1, 1], [0, 1, 1, 1], [0.1, 0.6, 0.7, 0.9])
    assert m["recall"] == 1 and m["fpr"] == 0.5
