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

from trendyol_datathon.constants import PROCESSED_DIR, RAW_DIR


def describe(values: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values)
    if values.size == 0:
        return {
            "count": 0,
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "p10": 0.0,
            "p25": 0.0,
            "p50": 0.0,
            "p75": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0.0,
        }
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "p10": float(np.quantile(values, 0.10)),
        "p25": float(np.quantile(values, 0.25)),
        "p50": float(np.quantile(values, 0.50)),
        "p75": float(np.quantile(values, 0.75)),
        "p90": float(np.quantile(values, 0.90)),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
        "max": float(np.max(values)),
    }


def spearman_per_term(df: pd.DataFrame, min_candidates: int = 20) -> dict[str, Any]:
    correlations: list[float] = []
    for _, group in df.groupby("term_id", sort=False):
        if len(group) < min_candidates:
            continue
        rank = group["candidate_rank"].to_numpy(dtype=np.float64)
        score = group["score"].to_numpy(dtype=np.float64)
        if np.std(score) <= 1e-12:
            continue
        score_rank = pd.Series(score).rank(method="average").to_numpy(dtype=np.float64)
        corr = np.corrcoef(rank, score_rank)[0, 1]
        if np.isfinite(corr):
            correlations.append(float(corr))
    arr = np.asarray(correlations, dtype=np.float32)
    return describe(arr)


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze candidate order/rank signal in test set.")
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument(
        "--scores",
        type=Path,
        default=PROCESSED_DIR / "full_balanced_char" / "test_scores.parquet",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "candidate_rank")
    parser.add_argument("--thresholds", default="0.64,0.66,0.68,0.70,0.72")
    args = parser.parse_args()

    thresholds = [float(value) for value in args.thresholds.split(",") if value.strip()]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    pairs = pd.read_csv(
        args.data_dir / "submission_pairs.csv",
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )
    scores = pd.read_parquet(args.scores)
    if len(pairs) != len(scores):
        raise RuntimeError(f"Row count mismatch: pairs={len(pairs)}, scores={len(scores)}")
    if not pairs["id"].astype(str).reset_index(drop=True).equals(scores["id"].astype(str).reset_index(drop=True)):
        merged = pairs[["id", "term_id", "item_id"]].merge(scores[["id", "score"]], on="id", how="left", validate="one_to_one")
    else:
        merged = pairs[["id", "term_id", "item_id"]].copy()
        merged["score"] = scores["score"].to_numpy(dtype=np.float32)

    merged["row_position"] = np.arange(len(merged), dtype=np.int64)
    merged["candidate_rank"] = merged.groupby("term_id", sort=False).cumcount().astype("int32") + 1
    merged["candidate_count"] = merged.groupby("term_id", sort=False)["id"].transform("size").astype("int32")
    merged["candidate_rank_pct"] = (
        (merged["candidate_rank"] - 1) / np.maximum(merged["candidate_count"] - 1, 1)
    ).astype("float32")
    merged["model_rank"] = merged.groupby("term_id")["score"].rank(method="first", ascending=False).astype("int32")
    merged["model_rank_pct"] = (
        (merged["model_rank"] - 1) / np.maximum(merged["candidate_count"] - 1, 1)
    ).astype("float32")

    rank_summary = (
        merged.groupby("candidate_rank", as_index=False)
        .agg(
            rows=("id", "size"),
            mean_score=("score", "mean"),
            median_score=("score", "median"),
            mean_candidate_count=("candidate_count", "mean"),
            mean_model_rank=("model_rank", "mean"),
            top1_model_rate=("model_rank", lambda s: float(np.mean(np.asarray(s) == 1))),
            top5_model_rate=("model_rank", lambda s: float(np.mean(np.asarray(s) <= 5))),
            top10_model_rate=("model_rank", lambda s: float(np.mean(np.asarray(s) <= 10))),
        )
        .sort_values("candidate_rank")
    )
    for threshold in thresholds:
        col = f"pos_rate_thr_{threshold:.2f}".replace(".", "_")
        rank_summary[col] = (
            merged.assign(_pred=(merged["score"] >= threshold).astype("int8"))
            .groupby("candidate_rank")["_pred"]
            .mean()
            .reindex(rank_summary["candidate_rank"])
            .to_numpy()
        )

    count_summary = (
        merged.groupby("candidate_count", as_index=False)
        .agg(
            terms=("term_id", "nunique"),
            rows=("id", "size"),
            mean_score=("score", "mean"),
        )
        .sort_values("candidate_count")
    )

    bins = [0, 5, 10, 20, 50, 100, 200, 500, 10_000]
    merged["rank_bin"] = pd.cut(merged["candidate_rank"], bins=bins, right=True, include_lowest=True)
    bin_summary = (
        merged.groupby("rank_bin", observed=True)
        .agg(
            rows=("id", "size"),
            mean_score=("score", "mean"),
            median_score=("score", "median"),
            mean_model_rank=("model_rank", "mean"),
            top10_model_rate=("model_rank", lambda s: float(np.mean(np.asarray(s) <= 10))),
        )
        .reset_index()
    )
    bin_summary["rank_bin"] = bin_summary["rank_bin"].astype(str)

    report = {
        "rows": int(len(merged)),
        "unique_terms": int(merged["term_id"].nunique()),
        "unique_items": int(merged["item_id"].nunique()),
        "score": describe(merged["score"].to_numpy(dtype=np.float32)),
        "candidate_count": describe(merged.groupby("term_id").size().to_numpy(dtype=np.int32)),
        "candidate_rank_spearman_vs_score_rank_per_term": spearman_per_term(merged),
        "global_candidate_rank_score_corr": float(
            np.corrcoef(
                merged["candidate_rank"].to_numpy(dtype=np.float64),
                merged["score"].to_numpy(dtype=np.float64),
            )[0, 1]
        ),
        "global_candidate_rank_pct_score_corr": float(
            np.corrcoef(
                merged["candidate_rank_pct"].to_numpy(dtype=np.float64),
                merged["score"].to_numpy(dtype=np.float64),
            )[0, 1]
        ),
        "thresholds": thresholds,
    }

    rank_summary.to_csv(args.output_dir / "rank_summary.csv", index=False)
    count_summary.to_csv(args.output_dir / "candidate_count_summary.csv", index=False)
    bin_summary.to_csv(args.output_dir / "rank_bin_summary.csv", index=False)
    merged[["id", "term_id", "item_id", "row_position", "candidate_rank", "candidate_count", "candidate_rank_pct", "model_rank", "model_rank_pct", "score"]].to_parquet(
        args.output_dir / "test_rank_features.parquet",
        index=False,
    )
    (args.output_dir / "candidate_rank_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Rank summary written: {args.output_dir / 'rank_summary.csv'}")
    print(f"Rank features written: {args.output_dir / 'test_rank_features.parquet'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
