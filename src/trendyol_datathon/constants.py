from pathlib import Path

COMPETITION_SLUG = "trendyol-e-ticaret-yarismasi-2026-kaggle"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
SUBMISSIONS_DIR = PROJECT_ROOT / "submissions"

RAW_FILES = {
    "items": "items.csv",
    "terms": "terms.csv",
    "training_pairs": "training_pairs.csv",
    "submission_pairs": "submission_pairs.csv",
    "sample_submission": "sample_submission.csv",
}

EXPECTED_COLUMNS = {
    "items": [
        "item_id",
        "title",
        "category",
        "brand",
        "gender",
        "age_group",
        "attributes",
    ],
    "terms": ["term_id", "query"],
    "training_pairs": ["id", "term_id", "item_id", "label"],
    "submission_pairs": ["id", "term_id", "item_id"],
    "sample_submission": ["id", "prediction"],
}

TRAIN_JOIN_COLUMNS = [
    "id",
    "term_id",
    "item_id",
    "label",
    "query",
    "title",
    "category",
    "brand",
    "gender",
    "age_group",
    "attributes",
]

TEST_JOIN_COLUMNS = [
    "id",
    "term_id",
    "item_id",
    "query",
    "title",
    "category",
    "brand",
    "gender",
    "age_group",
    "attributes",
]

PRODUCT_TEXT_COLUMNS = [
    "title",
    "category",
    "brand",
    "gender",
    "age_group",
    "attributes",
]

DATA_READY_FLAG = "DATA_READY.flag"
