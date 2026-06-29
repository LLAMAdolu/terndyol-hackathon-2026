from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from trendyol_datathon.constants import RAW_DIR, SUBMISSIONS_DIR
from trendyol_datathon.data import read_raw_tables, write_submission_checked
from predict import apply_prediction_strategy


def main() -> int:
    parser = argparse.ArgumentParser(description="Create ranked submissions from saved scores.")
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=SUBMISSIONS_DIR / "ranked_submission.csv")
    parser.add_argument(
        "--prediction-strategy",
        choices=["global", "top_k", "top_fraction", "threshold_bounds"],
        default="global",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--top-fraction", type=float, default=0.10)
    parser.add_argument("--min-k", type=int, default=0)
    parser.add_argument("--max-k", type=int, default=0)
    args = parser.parse_args()

    tables = read_raw_tables(args.data_dir)
    scored = pd.read_parquet(args.scores)
    submission = apply_prediction_strategy(
        scored,
        strategy=args.prediction_strategy,
        threshold=args.threshold,
        top_k=args.top_k,
        top_fraction=args.top_fraction,
        min_k=args.min_k,
        max_k=args.max_k,
    )
    output = write_submission_checked(submission, tables.sample_submission, args.output)
    print(f"Submission written: {output}")
    print(submission["prediction"].value_counts().sort_index().to_string())
    print(f"positive_rate={submission['prediction'].mean():.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
