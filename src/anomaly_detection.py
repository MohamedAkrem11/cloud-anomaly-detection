"""Anomaly detectors with one convention: a higher score is more anomalous."""
import time

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.svm import OneClassSVM

from src import config


def _sample(X: np.ndarray, n: int, seed: int) -> np.ndarray:
    if len(X) <= n:
        return X
    return X[np.random.default_rng(seed).choice(len(X), n, replace=False)]


class Detector:
    """Wrap a scikit-learn estimator or the statistical baseline."""

    def __init__(self, name: str, contamination: float = config.CONTAMINATION,
                 seed: int = config.RANDOM_STATE):
        if name not in ("baseline", "isolation_forest", "lof", "ocsvm"):
            raise ValueError(f"Unknown detector: {name}")
        if not 0 < contamination < 0.5:
            raise ValueError("contamination must be between 0 and 0.5")
        self.name, self.contamination, self.seed = name, contamination, seed

    def fit(self, X):
        X = self._array(X)
        start = time.perf_counter()
        if self.name == "baseline":
            self.mean_, self.std_ = X.mean(0), X.std(0)
            self.std_[self.std_ == 0] = 1
        elif self.name == "isolation_forest":
            self.model_ = IsolationForest(n_estimators=200, random_state=self.seed,
                                          n_jobs=-1).fit(X)
        elif self.name == "lof":
            self.model_ = LocalOutlierFactor(n_neighbors=35, novelty=True, n_jobs=-1)
            self.model_.fit(_sample(X, config.MAX_FIT_ROWS, self.seed))
        else:
            self.model_ = OneClassSVM(nu=self.contamination, gamma="scale")
            self.model_.fit(_sample(X, config.MAX_SVM_ROWS, self.seed))
        self.train_scores_ = self.score(X)
        self.threshold_ = float(np.quantile(self.train_scores_, 1 - self.contamination))
        self.seconds_ = time.perf_counter() - start
        return self

    def score(self, X) -> np.ndarray:
        X = self._array(X)
        if self.name == "baseline":
            return np.abs((X - self.mean_) / self.std_).mean(axis=1)
        return -self.model_.score_samples(X)

    def predict(self, X) -> np.ndarray:
        """1 = anomaly, 0 = normal."""
        return (self.score(X) > self.threshold_).astype(int)

    @staticmethod
    def _array(X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or len(X) == 0:
            raise ValueError("Input must be a non-empty 2D table")
        if not np.isfinite(X).all():
            raise ValueError("Input contains NaN or infinite values")
        return X


def fit_all(X_train, contamination: float = config.CONTAMINATION) -> dict:
    names = ["baseline", "isolation_forest", "lof", "ocsvm"]
    return {n: Detector(n, contamination).fit(X_train) for n in names}


def dbscan_sample(X: pd.DataFrame, min_samples: int = 10, quantile: float = 0.95):
    """Exploratory DBSCAN on a sample; eps comes from the k-distance curve."""
    sample = X.sample(min(config.DBSCAN_ROWS, len(X)), random_state=config.RANDOM_STATE)
    dist = NearestNeighbors(n_neighbors=min_samples).fit(sample).kneighbors(sample)[0]
    eps = max(float(np.quantile(dist[:, -1], quantile)), 1e-6)
    labels = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit_predict(sample)
    return pd.Series((labels == -1).astype(int), index=sample.index), eps
