from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trendyol_datathon.constants import PROCESSED_DIR, RAW_DIR, SUBMISSIONS_DIR
from trendyol_datathon.data import read_raw_tables, write_submission_checked


def build_submission(
    scored: pd.DataFrame,
    threshold_100: float,
    threshold_gt100: float,
) -> pd.DataFrame:
    threshold = np.where(
        scored["candidate_count"].to_numpy() > 100,
        threshold_gt100,
        threshold_100,
    )
    submission = scored[["id"]].copy()
    submission["prediction"] = (scored["score"].to_numpy() >= threshold).astype("int8")
    return submission


def main() -> int:
    parser = argparse.ArgumentParser(description="Create candidate-count-aware submissions from saved scores.")
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--scores", type=Path, default=PROCESSED_DIR / "full_balanced_char" / "test_scores.parquet")
    parser.add_argument("--output-dir", type=Path, default=SUBMISSIONS_DIR)
    parser.add_argument("--report", type=Path, default=ROOT / "reports" / "candidate_rank" / "candidate_count_submissions.json")
    parser.add_argument(
        "--configs",
        default="cc_t66_gt70:0.66:0.70,cc_t66_gt72:0.66:0.72,cc_t64_gt75:0.64:0.75,cc_t68_gt75:0.68:0.75",
        help="Comma separated name:threshold_100:threshold_gt100 configs.",
    )
    args = parser.parse_args()

    tables = read_raw_tables(args.data_dir)
    pairs = tables.submission_pairs[["id", "term_id"]].copy()
    scores = pd.read_parquet(args.scores)
    if not pairs["id"].reset_index(drop=True).equals(scores["id"].reset_index(drop=True)):
        scored = pairs.merge(scores[["id", "score"]], on="id", how="left", validate="one_to_one")
    else:
        scored = pairs.copy()
        scored["score"] = scores["score"].to_numpy(dtype=np.float32)
    scored["candidate_count"] = scored.groupby("term_id")["id"].transform("size").astype("int32")

    reference_path = args.output_dir / "full_balanced_char_global.csv"
    reference = None
    if reference_path.exists():
        reference = pd.read_csv(reference_path, dtype={"id": str}, low_memory=False)
        reference = reference[["id", "prediction"]].copy()
        reference["prediction"] = pd.to_numeric(reference["prediction"], errors="coerce").astype("int8")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    reports: list[dict[str, Any]] = []
    for config in [part.strip() for part in args.configs.split(",") if part.strip()]:
        name, threshold_100_raw, threshold_gt100_raw = config.split(":")
        threshold_100 = float(threshold_100_raw)
        threshold_gt100 = float(threshold_gt100_raw)
        submission = build_submission(scored, threshold_100, threshold_gt100)
        output_path = args.output_dir / f"submission_{name}.csv"
        output = write_submission_checked(submission, tables.sample_submission, output_path)
        row: dict[str, Any] = {
            "name": name,
            "path": str(output.relative_to(ROOT)),
            "threshold_100": threshold_100,
            "threshold_gt100": threshold_gt100,
            "rows": int(len(submission)),
            "positive_rate": float(submission["prediction"].mean()),
            "positive_rate_count_100": float(submission.loc[scored["candidate_count"].eq(100), "prediction"].mean()),
            "positive_rate_count_gt100": float(submission.loc[scored["candidate_count"].gt(100), "prediction"].mean()),
        }
        if reference is not None:
            merged = submission.merge(reference, on="id", suffixes=("", "_ref"), validate="one_to_one")
            same = merged["prediction"].eq(merged["prediction_ref"])
            row["agreement_with_full_balanced_char_global"] = float(same.mean())
            row["different_rows_vs_full_balanced_char_global"] = int((~same).sum())
        reports.append(row)
        print(
            f"{name}: positive_rate={row['positive_rate']:.6f}, "
            f"agreement={row.get('agreement_with_full_balanced_char_global')}",
            flush=True,
        )

    args.report.write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Report written: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
