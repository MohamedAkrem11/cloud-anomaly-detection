"""REST API that scores one cloud record with the trained Isolation Forest."""
# json converts text into Python dictionaries
import json

# logging writes messages that you can read in the server logs
import logging
# time measures how long a prediction takes
import time

# joblib loads the Python objects saved by run_pipeline.py
import joblib
# pandas holds the record as a table, e.g. one row with a cpu_usage column
import pandas as pd
# FastAPI creates the web service; HTTPException sends an error to the caller
from fastapi import FastAPI, HTTPException
# BaseModel describes what the request body must look like
from pydantic import BaseModel

# config knows where the project folders are
from src import config

# reuse the web server's logger, so messages appear next to its own
log = logging.getLogger("uvicorn.error")

# create the application; the title appears on the documentation page
app = FastAPI(title="Cloud Anomaly Detection API")


class Record(BaseModel):
    """Request body, e.g. {"features": {"cpu_usage": 80.5}}."""
    # a dictionary of column name -> value
    features: dict


def load_artifacts():
    """Return the preprocessor, the model and one example training row."""
    try:
        # the small file created by export_model.py
        return joblib.load(config.ROOT / "deploy" / "model_bundle.joblib")
    except FileNotFoundError:
        # 503 means "service not ready"
        raise HTTPException(503, "Model file missing. Run: python export_model.py")


# runs when someone opens /health
@app.get("/health")
def health():
    # a simple sign that the service is alive
    return {"status": "ok"}


# runs when someone opens /example
@app.get("/example")
def example():
    # keep only the third value returned: the training table
    _, _, train = load_artifacts()
    # take the first row as JSON text; empty values become null
    text = train.head(1).to_json(orient="records")
    # turn the text back into a dictionary, shaped as /predict expects
    return {"features": json.loads(text)[0]}


# runs when a record is sent to /predict
@app.post("/predict")
def predict(record: Record):
    # start the stopwatch
    start = time.perf_counter()
    pre, model, train = load_artifacts()
    # list the expected columns that the caller did not send
    missing = [c for c in train.columns if c not in record.features]
    if missing:
        # 422 means "the request content is not valid"
        raise HTTPException(422, f"Missing columns: {missing}")
    try:
        # build a one-row table in the training column order and types
        row = pd.DataFrame([record.features])[list(train.columns)].astype(train.dtypes.to_dict())
        # apply the same preparation as in training, then compute the score
        score = float(model.score(pre.transform(row))[0])
    except (ValueError, TypeError) as error:
        # e.g. the text "abc" sent where a number is expected
        raise HTTPException(422, f"Invalid value: {error}")
    # a higher score means more unusual; above the threshold means anomaly
    flagged = score > model.threshold_
    # write one line per prediction, e.g. "score=0.53 anomaly=False ms=21.4"
    log.info("prediction score=%.4f anomaly=%s ms=%.1f",
             score, flagged, 1000 * (time.perf_counter() - start))
    return {"anomaly_score": score, "threshold": model.threshold_, "is_anomaly": flagged}
