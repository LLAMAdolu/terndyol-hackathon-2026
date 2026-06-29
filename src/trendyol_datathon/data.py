from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from .constants import (
    DATA_READY_FLAG,
    EXPECTED_COLUMNS,
    PRODUCT_TEXT_COLUMNS,
    RAW_DIR,
    RAW_FILES,
)


class DataValidationError(RuntimeError):
    """Raised when the competition data or submission format is invalid."""


@dataclass(frozen=True)
class RawTables:
    items: pd.DataFrame
    terms: pd.DataFrame
    training_pairs: pd.DataFrame
    submission_pairs: pd.DataFrame
    sample_submission: pd.DataFrame


def missing_raw_files(data_dir: Path = RAW_DIR) -> list[str]:
    return [
        filename
        for filename in RAW_FILES.values()
        if not (Path(data_dir) / filename).exists()
    ]


def require_raw_files(data_dir: Path = RAW_DIR) -> None:
    missing = missing_raw_files(Path(data_dir))
    if missing:
        joined = ", ".join(missing)
        raise DataValidationError(
            "Missing required raw files under "
            f"{Path(data_dir).resolve()}: {joined}"
        )


def validate_columns(df: pd.DataFrame, expected: Iterable[str], name: str) -> None:
    expected = list(expected)
    missing = [col for col in expected if col not in df.columns]
    if missing:
        raise DataValidationError(
            f"{name} is missing required columns: {', '.join(missing)}"
        )


def read_csv_text(path: Path, required_columns: Iterable[str], name: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False, low_memory=False)
    validate_columns(df, required_columns, name)
    return df


def read_raw_tables(data_dir: Path = RAW_DIR) -> RawTables:
    data_dir = Path(data_dir)
    require_raw_files(data_dir)
    items = read_csv_text(data_dir / RAW_FILES["items"], EXPECTED_COLUMNS["items"], "items.csv")
    terms = read_csv_text(data_dir / RAW_FILES["terms"], EXPECTED_COLUMNS["terms"], "terms.csv")
    training_pairs = read_csv_text(
        data_dir / RAW_FILES["training_pairs"],
        EXPECTED_COLUMNS["training_pairs"],
        "training_pairs.csv",
    )
    submission_pairs = read_csv_text(
        data_dir / RAW_FILES["submission_pairs"],
        EXPECTED_COLUMNS["submission_pairs"],
        "submission_pairs.csv",
    )
    sample_submission = read_csv_text(
        data_dir / RAW_FILES["sample_submission"],
        EXPECTED_COLUMNS["sample_submission"],
        "sample_submission.csv",
    )
    validate_training_pairs(training_pairs)
    return RawTables(
        items=items,
        terms=terms,
        training_pairs=training_pairs,
        submission_pairs=submission_pairs,
        sample_submission=sample_submission,
    )


def validate_training_pairs(training_pairs: pd.DataFrame) -> None:
    labels = pd.to_numeric(training_pairs["label"], errors="coerce")
    if labels.isna().any():
        raise DataValidationError("training_pairs.csv has non-numeric label values.")
    invalid = sorted(set(labels.astype(int).unique()) - {1})
    if invalid:
        raise DataValidationError(
            "training_pairs.csv must contain only positive labels. "
            f"Unexpected labels: {invalid}"
        )


def _require_references(
    pairs: pd.DataFrame,
    terms: pd.DataFrame,
    items: pd.DataFrame,
    pair_name: str,
) -> None:
    missing_terms = int((~pairs["term_id"].isin(terms["term_id"])).sum())
    missing_items = int((~pairs["item_id"].isin(items["item_id"])).sum())
    problems = []
    if missing_terms:
        problems.append(f"{missing_terms} unknown term_id values")
    if missing_items:
        problems.append(f"{missing_items} unknown item_id values")
    if problems:
        raise DataValidationError(f"{pair_name} has invalid references: {', '.join(problems)}")


def normalize_missing_text(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    blank_cols = ["query", "title", "category", "brand", "attributes"]
    unknown_cols = ["gender", "age_group"]
    for col in blank_cols:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)
    for col in unknown_cols:
        if col in df.columns:
            df[col] = df[col].replace("", "unknown").fillna("unknown").astype(str)
    return df


def add_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_missing_text(df)
    for col in PRODUCT_TEXT_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df["product_text"] = (
        df["title"].astype(str)
        + " [CATEGORY] "
        + df["category"].astype(str)
        + " [BRAND] "
        + df["brand"].astype(str)
        + " [GENDER] "
        + df["gender"].astype(str)
        + " [AGE] "
        + df["age_group"].astype(str)
        + " [ATTRIBUTES] "
        + df["attributes"].astype(str)
    )
    if "query" in df.columns:
        df["cross_encoder_text"] = (
            "[QUERY] "
            + df["query"].astype(str)
            + " [TITLE] "
            + df["title"].astype(str)
            + " [CATEGORY] "
            + df["category"].astype(str)
            + " [BRAND] "
            + df["brand"].astype(str)
            + " [GENDER] "
            + df["gender"].astype(str)
            + " [AGE_GROUP] "
            + df["age_group"].astype(str)
            + " [ATTRIBUTES] "
            + df["attributes"].astype(str)
        )
    return df


def join_pairs(
    pairs: pd.DataFrame,
    terms: pd.DataFrame,
    items: pd.DataFrame,
    pair_name: str,
) -> pd.DataFrame:
    _require_references(pairs, terms, items, pair_name)
    joined = pairs.merge(terms, on="term_id", how="left", validate="many_to_one")
    joined = joined.merge(items, on="item_id", how="left", validate="many_to_one")
    return add_text_columns(joined)


def build_train_frame(tables: RawTables) -> pd.DataFrame:
    train = join_pairs(
        tables.training_pairs,
        tables.terms,
        tables.items,
        "training_pairs.csv",
    )
    train["label"] = 1
    return train


def build_test_frame(tables: RawTables) -> pd.DataFrame:
    return join_pairs(
        tables.submission_pairs,
        tables.terms,
        tables.items,
        "submission_pairs.csv",
    )


def iter_test_chunks(data_dir: Path = RAW_DIR, chunksize: int = 250_000):
    data_dir = Path(data_dir)
    require_raw_files(data_dir)
    terms = read_csv_text(data_dir / RAW_FILES["terms"], EXPECTED_COLUMNS["terms"], "terms.csv")
    items = read_csv_text(data_dir / RAW_FILES["items"], EXPECTED_COLUMNS["items"], "items.csv")
    pairs_path = data_dir / RAW_FILES["submission_pairs"]
    for chunk in pd.read_csv(
        pairs_path,
        dtype=str,
        keep_default_na=False,
        low_memory=False,
        chunksize=chunksize,
    ):
        validate_columns(chunk, EXPECTED_COLUMNS["submission_pairs"], "submission_pairs.csv")
        yield join_pairs(chunk, terms, items, "submission_pairs.csv chunk")


def csv_shape(path: Path, chunksize: int = 500_000) -> tuple[int, int]:
    header = pd.read_csv(path, nrows=0)
    rows = 0
    for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
        rows += len(chunk)
    return rows, len(header.columns)


def raw_file_report(data_dir: Path = RAW_DIR) -> list[tuple[str, int, int]]:
    require_raw_files(data_dir)
    report = []
    for filename in RAW_FILES.values():
        rows, cols = csv_shape(Path(data_dir) / filename)
        report.append((filename, rows, cols))
    return report


def mark_data_ready(data_dir: Path = RAW_DIR) -> Path:
    flag = Path(data_dir) / DATA_READY_FLAG
    flag.write_text("ready\n", encoding="utf-8")
    return flag


def validate_submission_frame(
    submission: pd.DataFrame,
    sample_submission: pd.DataFrame,
) -> pd.DataFrame:
    validate_columns(submission, ["id", "prediction"], "submission")
    validate_columns(sample_submission, ["id", "prediction"], "sample_submission.csv")

    if len(submission) != len(sample_submission):
        raise DataValidationError(
            "Submission row count mismatch: "
            f"{len(submission)} != {len(sample_submission)}"
        )
    if submission["id"].duplicated().any():
        raise DataValidationError("Submission contains duplicate id values.")
    if sample_submission["id"].duplicated().any():
        raise DataValidationError("sample_submission.csv contains duplicate id values.")

    submitted_ids = set(submission["id"])
    sample_ids = set(sample_submission["id"])
    if submitted_ids != sample_ids:
        missing = len(sample_ids - submitted_ids)
        extra = len(submitted_ids - sample_ids)
        raise DataValidationError(
            "Submission id set does not match sample_submission.csv "
            f"(missing={missing}, extra={extra})."
        )

    aligned = sample_submission[["id"]].merge(
        submission[["id", "prediction"]],
        on="id",
        how="left",
        validate="one_to_one",
    )
    if aligned["prediction"].isna().any():
        raise DataValidationError("Submission contains NaN predictions after alignment.")

    numeric = pd.to_numeric(aligned["prediction"], errors="coerce")
    if numeric.isna().any():
        raise DataValidationError("Submission prediction column contains non-numeric values.")
    if not numeric.isin([0, 1]).all():
        bad = sorted(set(numeric.dropna().unique()) - {0, 1})
        raise DataValidationError(f"Prediction must contain only 0/1. Bad values: {bad}")

    aligned["prediction"] = numeric.astype("int8")
    return aligned[["id", "prediction"]]


def write_submission_checked(
    submission: pd.DataFrame,
    sample_submission: pd.DataFrame,
    output_path: Path,
) -> Path:
    aligned = validate_submission_frame(submission, sample_submission)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    aligned.to_csv(output_path, index=False)
    return output_path
