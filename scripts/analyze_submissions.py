from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trendyol_datathon.constants import RAW_DIR, SUBMISSIONS_DIR


REFERENCE_FILES = [
    "full_balanced_char_global.csv",
    "w0_word_overlap.csv",
    "quick_tfidf.csv",
]


def _prediction_summary(df: pd.DataFrame) -> dict[str, Any]:
    numeric = pd.to_numeric(df["prediction"], errors="coerce")
    counts = numeric.value_counts(dropna=False).sort_index()
    valid_binary = bool(numeric.notna().all() and numeric.isin([0, 1]).all())
    positive_rate = float(numeric.mean()) if len(numeric) else 0.0
    unique_values = [str(value) for value in counts.index.tolist()]
    return {
        "valid_binary": valid_binary,
        "positive_rate": positive_rate,
        "prediction_counts": {str(key): int(value) for key, value in counts.items()},
        "unique_values": unique_values,
    }


def analyze_one(path: Path, sample: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    df = pd.read_csv(path, dtype={"id": str}, low_memory=False)
    stat = path.stat()
    result: dict[str, Any] = {
        "file": str(path.relative_to(ROOT)),
        "rows": int(len(df)),
        "size_bytes": int(stat.st_size),
        "modified_time": pd.Timestamp(stat.st_mtime, unit="s").isoformat(),
        "columns": list(df.columns),
        "first_5": df.head(5).to_dict(orient="records"),
    }
    has_required_cols = {"id", "prediction"}.issubset(df.columns)
    result["has_required_columns"] = has_required_cols
    if not has_required_cols:
        result.update(
            {
                "row_count_matches_sample": False,
                "id_set_matches_sample": False,
                "id_order_matches_sample": False,
                "valid_binary": False,
                "positive_rate": None,
                "prediction_counts": {},
                "unique_values": [],
            }
        )
        return result, df

    result["row_count_matches_sample"] = bool(len(df) == len(sample))
    result["id_set_matches_sample"] = bool(set(df["id"]) == set(sample["id"]))
    result["id_order_matches_sample"] = bool(df["id"].reset_index(drop=True).equals(sample["id"]))
    result.update(_prediction_summary(df))
    return result, df


def compute_agreements(named_frames: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    agreements: list[dict[str, Any]] = []
    names = sorted(named_frames)
    for i, left_name in enumerate(names):
        left = named_frames[left_name][["id", "prediction"]].copy()
        left["prediction"] = pd.to_numeric(left["prediction"], errors="coerce").astype("Int64")
        for right_name in names[i + 1 :]:
            right = named_frames[right_name][["id", "prediction"]].copy()
            right["prediction"] = pd.to_numeric(right["prediction"], errors="coerce").astype("Int64")
            merged = left.merge(right, on="id", how="inner", suffixes=("_left", "_right"))
            same = merged["prediction_left"].eq(merged["prediction_right"])
            agreements.append(
                {
                    "left": left_name,
                    "right": right_name,
                    "joined_rows": int(len(merged)),
                    "agreement_rate": float(same.mean()) if len(merged) else None,
                    "different_rows": int((~same).sum()),
                    "left_positive_rate": float(merged["prediction_left"].mean()),
                    "right_positive_rate": float(merged["prediction_right"].mean()),
                }
            )
    return agreements


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze Kaggle submission CSV files.")
    parser.add_argument("--sample", type=Path, default=RAW_DIR / "sample_submission.csv")
    parser.add_argument("--submissions-dir", type=Path, default=SUBMISSIONS_DIR)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "submission_analysis")
    args = parser.parse_args()

    sample = pd.read_csv(args.sample, dtype={"id": str}, low_memory=False)
    sample = sample[["id", "prediction"]].copy()
    sample["id"] = sample["id"].astype(str)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    reference_frames: dict[str, pd.DataFrame] = {}

    for path in sorted(args.submissions_dir.glob("*.csv")):
        result, frame = analyze_one(path, sample)
        rows.append(result)
        if path.name in REFERENCE_FILES:
            reference_frames[path.name] = frame[["id", "prediction"]].copy()
        print(
            f"{path.name}: rows={result['rows']:,}, "
            f"pos_rate={result.get('positive_rate')}, "
            f"id_order={result.get('id_order_matches_sample')}",
            flush=True,
        )

    summary_df = pd.DataFrame(
        [
            {
                key: value
                for key, value in row.items()
                if key not in {"first_5", "prediction_counts", "unique_values", "columns"}
            }
            for row in rows
        ]
    )
    summary_path = args.output_dir / "submission_summary.csv"
    detail_path = args.output_dir / "submission_details.json"
    agreements_path = args.output_dir / "reference_agreements.csv"

    summary_df.to_csv(summary_path, index=False)
    detail_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    agreements = compute_agreements(reference_frames)
    pd.DataFrame(agreements).to_csv(agreements_path, index=False)

    print(f"Summary written: {summary_path}")
    print(f"Details written: {detail_path}")
    print(f"Reference agreements written: {agreements_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
