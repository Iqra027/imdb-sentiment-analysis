from pathlib import Path

# Project root is the parent of this src/ directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "IMDB Dataset.csv"
CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "imdb_reviews_clean.csv"

RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

RANDOM_STATE = 42
TEST_SIZE = 0.20
VALIDATION_SIZE_FROM_TRAIN = 0.1875  # 15% overall after the 20% test split

TEXT_COLUMN = "review"
TARGET_COLUMN = "sentiment"
LABELS = ["negative", "positive"]
