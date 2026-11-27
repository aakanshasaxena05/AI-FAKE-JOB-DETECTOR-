"""Central configuration so every module agrees on paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "jobs.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

RANDOM_STATE = 42
THRESHOLD = 0.50          # probability above which a posting is labelled FAKE
TARGET = "fraudulent"     # 1 = fake, 0 = genuine (same name as the Kaggle EMSCAD dataset)

TEXT_FIELDS = ["title", "company_profile", "description", "requirements", "benefits"]
