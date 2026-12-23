"""Run preprocessing, training and evaluation without Jupyter."""
import logging

import joblib
import pandas as pd

from src import config
from src.anomaly_detection import fit_all
from src.evaluation import evaluate
from src.pipeline import prepare_data

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def main() -> None:
    data = prepare_data()
    detectors = fit_all(data["X_train"])
    joblib.dump(detectors, config.MODELS_DIR / "detectors.joblib")
    rows = {}
    for name, det in detectors.items():
        scores, pred = det.score(data["X_test"]), det.predict(data["X_test"])
        if data["y_test"] is not None:
            rows[name] = evaluate(data["y_test"], pred, scores)
        else:
            rows[name] = {"flag_rate": pred.mean()}
    table = pd.DataFrame(rows).T
    config.REPORTS_DIR.mkdir(exist_ok=True)
    table.to_csv(config.REPORTS_DIR / "metrics.csv")
    print(table.round(4).to_string())


if __name__ == "__main__":
    main()
