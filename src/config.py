"""Project settings. This is the only file that normally needs editing."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
FIGURES_DIR = ROOT / "reports" / "figures"
REPORTS_DIR = ROOT / "reports"
MODELS_DIR = ROOT / "models"

DATASET_STEM = "Cloud_Anomaly_Dataset"   # preferred CSV file name (without .csv)
LABEL_COLUMN = "Anomaly status"          # None if the data has no labels
EXCLUDE_COLUMNS: list[str] = []          # add columns found to leak the label

RANDOM_STATE = 42
TEST_SIZE = 0.2
CONTAMINATION = 0.05        # assumed anomaly fraction, not derived from labels
MAX_FIT_ROWS = 20_000       # cap for LOF
MAX_SVM_ROWS = 8_000        # cap for One-Class SVM
DBSCAN_ROWS = 8_000
