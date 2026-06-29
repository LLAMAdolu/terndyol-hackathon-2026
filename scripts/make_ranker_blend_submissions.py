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

from trendyol_datathon.constants import RAW_DIR, SUBMISSIONS_DIR
from trendyol_datathon.data import read_raw_tables, write_submission_checked


def relpath(path: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def percentile_rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float32)
    ranks[order] = np.linspace(0.0, 1.0, len(values), dtype=np.float32)
    return ranks


def write_and_report(
    name: str,
    prediction: np.ndarray,
    ids: pd.Series,
    sample_submission: pd.DataFrame,
    output_dir: Path,
    reference: pd.DataFrame,
    score_frame: pd.DataFrame,
) -> dict[str, Any]:
    submission = pd.DataFrame({"id": ids.astype(str), "prediction": prediction.astype("int8")})
    output_path = output_dir / f"{name}.csv"
    output = write_submission_checked(submission, sample_submission, output_path)
    merged = submission.merge(reference, on="id", suffixes=("", "_ref"), validate="one_to_one")
    same = merged["prediction"].eq(merged["prediction_ref"])
    row: dict[str, Any] = {
        "name": name,
        "path": relpath(output),
        "rows": int(len(submission)),
        "positive_rate": float(submission["prediction"].mean()),
        "agreement_with_full_balanced_char_global": float(same.mean()),
        "different_rows_vs_full_balanced_char_global": int((~same).sum()),
        "new1_ref0": int(((merged["prediction"] == 1) & (merged["prediction_ref"] == 0)).sum()),
        "new0_ref1": int(((merged["prediction"] == 0) & (merged["prediction_ref"] == 1)).sum()),
    }
    diff_ids = merged.loc[~same, "id"]
    if len(diff_ids):
        diff_scores = score_frame.loc[score_frame["id"].isin(set(diff_ids)), "ranker_score"]
        row["different_rows_ranker_score_mean"] = float(diff_scores.mean())
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description="Create calibrated full_balanced/ranker blend submissions.")
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=SUBMISSIONS_DIR)
    parser.add_argument("--reference", type=Path, default=SUBMISSIONS_DIR / "full_balanced_char_global.csv")
    parser.add_argument(
        "--full-scores",
        type=Path,
        default=ROOT / "data" / "processed" / "full_balanced_char" / "test_scores.parquet",
    )
    parser.add_argument(
        "--ranker-scores",
        type=Path,
        default=ROOT / "data" / "processed" / "retrieval_ranker_v1_nomissed" / "test_scores.parquet",
    )
    parser.add_argument("--report", type=Path, default=ROOT / "reports" / "ranker_blends" / "ranker_blend_report.json")
    parser.add_argument("--ranker-add-threshold", type=float, default=0.65)
    parser.add_argument("--name-prefix", default="")
    parser.add_argument("--target-posrates", default="0.18,0.20,0.21,0.22")
    parser.add_argument("--rankavg-target-posrates", default="0.18,0.20,0.22")
    args = parser.parse_args()

    tables = read_raw_tables(args.data_dir)
    reference = pd.read_csv(args.reference, dtype={"id": str}, low_memory=False)[["id", "prediction"]].copy()
    reference["prediction"] = pd.to_numeric(reference["prediction"], errors="coerce").astype("int8")
    ranker = pd.read_parquet(args.ranker_scores, columns=["id", "score"])
    ranker = ranker.rename(columns={"score": "ranker_score"})
    score_frame = reference.merge(ranker, on="id", how="left", validate="one_to_one")
    if score_frame["ranker_score"].isna().any():
        raise RuntimeError("Ranker score alignment failed: missing score values.")
    ids = score_frame["id"]
    ref_pred = score_frame["prediction"].to_numpy(dtype=np.int8)
    ranker_score = score_frame["ranker_score"].to_numpy(dtype=np.float32)
    ranker_high = ranker_score >= args.ranker_add_threshold

    reports: list[dict[str, Any]] = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    threshold_tag = f"t{int(round(args.ranker_add_threshold * 100)):03d}"

    reports.append(
        write_and_report(
            f"{args.name_prefix}submission_ranker_union_ref_{threshold_tag}",
            np.maximum(ref_pred, ranker_high.astype(np.int8)),
            ids,
            tables.sample_submission,
            args.output_dir,
            reference,
            score_frame,
        )
    )

    ref_positive_scores = ranker_score[ref_pred == 1]
    for raw_target in [part.strip() for part in args.target_posrates.split(",") if part.strip()]:
        target_posrate = float(raw_target)
        target_count = int(round(target_posrate * len(score_frame)))
        add_count = int(((ref_pred == 0) & ranker_high).sum())
        keep_ref_count = max(0, min(int(ref_pred.sum()), target_count - add_count))
        if keep_ref_count <= 0:
            threshold = float("inf")
        else:
            kth = max(0, len(ref_positive_scores) - keep_ref_count)
            threshold = float(np.partition(ref_positive_scores, kth)[kth])
        pred = ((ref_pred == 1) & (ranker_score >= threshold)) | ((ref_pred == 0) & ranker_high)
        name = f"submission_ref_filter_ranker_pos{int(target_posrate * 1000):03d}"
        name = f"{args.name_prefix}{name}"
        row = write_and_report(
            name,
            pred.astype(np.int8),
            ids,
            tables.sample_submission,
            args.output_dir,
            reference,
            score_frame,
        )
        row["target_positive_rate"] = target_posrate
        row["ref_positive_ranker_threshold"] = threshold
        row["ranker_add_threshold"] = args.ranker_add_threshold
        reports.append(row)

    ranker_rank = percentile_rank(ranker_score)
    if args.full_scores.exists() and args.full_scores.stat().st_size > 0:
        full_scores = pd.read_parquet(args.full_scores)
        if "score" in full_scores.columns:
            full_scores = full_scores[["id", "score"]].rename(columns={"score": "full_score"})
            score_frame = score_frame.merge(full_scores, on="id", how="left", validate="one_to_one")
            if score_frame["full_score"].isna().any():
                raise RuntimeError("Full balanced score alignment failed: missing score values.")
            full_rank = percentile_rank(score_frame["full_score"].to_numpy(dtype=np.float32))
        else:
            full_rank = ref_pred.astype(np.float32)
    else:
        full_rank = ref_pred.astype(np.float32)
    blend_rank = (0.65 * full_rank + 0.35 * ranker_rank).astype(np.float32)
    for raw_target in [part.strip() for part in args.rankavg_target_posrates.split(",") if part.strip()]:
        target_posrate = float(raw_target)
        target_count = int(round(target_posrate * len(score_frame)))
        if target_count <= 0:
            pred = np.zeros(len(score_frame), dtype=np.int8)
            threshold = float("inf")
        else:
            kth = max(0, len(blend_rank) - target_count)
            threshold = float(np.partition(blend_rank, kth)[kth])
            pred = (blend_rank >= threshold).astype(np.int8)
        name = f"submission_rankavg_char65_ranker35_pos{int(target_posrate * 1000):03d}"
        name = f"{args.name_prefix}{name}"
        row = write_and_report(
            name,
            pred,
            ids,
            tables.sample_submission,
            args.output_dir,
            reference,
            score_frame.rename(columns={"ranker_score": "ranker_score"}),
        )
        row["target_positive_rate"] = target_posrate
        row["blend_threshold"] = threshold
        row["blend"] = "0.65 full_balanced rank + 0.35 ranker rank"
        reports.append(row)

    args.report.write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(reports, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
