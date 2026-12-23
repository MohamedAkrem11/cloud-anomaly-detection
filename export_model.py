"""Pack only what the API needs into one small file: deploy/model_bundle.joblib."""
# joblib saves and loads Python objects
import joblib

# config knows where the project folders are
from src import config

# load the fitted preparation steps
pre = joblib.load(config.MODELS_DIR / "preprocessor.joblib")
# load the Isolation Forest only
model = joblib.load(config.MODELS_DIR / "detectors.joblib")["isolation_forest"]
# keep ONE training row, to know the column names and types
train = joblib.load(config.PROCESSED_DIR / "split.joblib")["X_train_raw"].head(1)
# the training scores are not needed for predictions, so drop them
del model.train_scores_

# create the deploy folder if it does not exist
(config.ROOT / "deploy").mkdir(exist_ok=True)
# the output file, compressed to keep it small
path = config.ROOT / "deploy" / "model_bundle.joblib"
joblib.dump((pre, model, train), path, compress=3)
# show the result and its size in megabytes
print(f"Saved {path} ({path.stat().st_size / 1e6:.1f} MB)")
