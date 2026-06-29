from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trendyol_datathon.constants import PROCESSED_DIR, RAW_DIR
from trendyol_datathon.data import join_pairs, read_raw_tables
from trendyol_datathon.negative_sampling_v2 import (
    HardNegativeConfig,
    HardNegativeSampler,
    save_negative_report,
)
from trendyol_datathon.text import tokenize


def describe_numeric(values: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values)
    if values.size == 0:
        return {
            "count": 0,
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "p25": 0.0,
            "p50": 0.0,
            "p75": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "max": 0.0,
        }
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "p25": float(np.quantile(values, 0.25)),
        "p50": float(np.quantile(values, 0.50)),
        "p75": float(np.quantile(values, 0.75)),
        "p90": float(np.quantile(values, 0.90)),
        "p95": float(np.quantile(values, 0.95)),
        "max": float(np.max(values)),
    }


def pair_overlap_distribution(pairs: pd.DataFrame, terms: pd.DataFrame, items: pd.DataFrame) -> dict[str, Any]:
    joined = join_pairs(
        pairs[["id", "term_id", "item_id", "label"]],
        terms,
        items,
        "training_v2_summary_pairs",
    )
    overlap = np.fromiter(
        (
            len(tokenize(row.query) & tokenize(row.product_text))
            for row in joined[["query", "product_text"]].itertuples(index=False)
        ),
        dtype=np.float32,
        count=len(joined),
    )
    category_counter = Counter(joined["category"].fillna("").astype(str).tolist())
    return {
        "query_product_token_overlap": describe_numeric(overlap),
        "top_categories": [
            {"category": key, "count": int(value)}
            for key, value in category_counter.most_common(25)
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build hard/test-like v2 training pairs.")
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DIR / "max_score_v2_ratio4")
    parser.add_argument("--negatives-per-positive", type=int, default=4)
    parser.add_argument("--max-positives", type=int, default=0)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--max-items-per-token", type=int, default=30_000)
    args = parser.parse_args()

    tables = read_raw_tables(args.data_dir)
    positives = tables.training_pairs.copy()
    positives["label"] = 1
    positives["negative_type"] = "positive"
    if args.max_positives > 0 and args.max_positives < len(positives):
        positives = positives.sample(n=args.max_positives, random_state=args.random_state).reset_index(drop=True)
        print(f"Sampled positives for explicit diagnostic run: {len(positives):,}", flush=True)

    config = HardNegativeConfig(
        negatives_per_positive=args.negatives_per_positive,
        random_state=args.random_state,
        max_items_per_token=args.max_items_per_token,
    )
    print(
        "Building v2 hard negatives: "
        f"positives={len(positives):,}, negatives_per_positive={args.negatives_per_positive}",
        flush=True,
    )
    sampler = HardNegativeSampler(
        items=tables.items,
        terms=tables.terms,
        positive_pairs=positives,
        config=config,
    )
    negatives, negative_report = sampler.generate(positives)
    print(f"Generated v2 negatives: {len(negatives):,}", flush=True)

    pair_cols = ["id", "term_id", "item_id", "label", "negative_type"]
    train_pairs = pd.concat([positives[pair_cols], negatives[pair_cols]], ignore_index=True)
    duplicate_rows = int(train_pairs.duplicated(["term_id", "item_id"]).sum())
    if duplicate_rows:
        before = len(train_pairs)
        train_pairs = train_pairs.drop_duplicates(["term_id", "item_id"], keep="first")
        print(f"Dropped duplicate term-item pairs: {before - len(train_pairs):,}", flush=True)

    label_counts = train_pairs["label"].astype(int).value_counts().sort_index().to_dict()
    negative_type_counts = train_pairs["negative_type"].value_counts().to_dict()
    summary = {
        "rows": int(len(train_pairs)),
        "positive_rows": int(label_counts.get(1, 0)),
        "negative_rows": int(label_counts.get(0, 0)),
        "positive_rate": float(train_pairs["label"].astype(int).mean()),
        "unique_term_id": int(train_pairs["term_id"].nunique()),
        "unique_item_id": int(train_pairs["item_id"].nunique()),
        "negative_type_counts": {str(key): int(value) for key, value in negative_type_counts.items()},
        "duplicate_rows_removed": duplicate_rows,
        "negative_sampling_report": negative_report.__dict__,
    }
    summary.update(pair_overlap_distribution(train_pairs, tables.terms, tables.items))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.output_dir / "train_pairs.parquet"
    summary_path = args.output_dir / "train_pairs_summary.json"
    negative_report_path = args.output_dir / "negative_sampling_report.json"
    train_pairs.to_parquet(train_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    save_negative_report(negative_report, negative_report_path)

    print(f"Training pairs written: {train_path}")
    print(f"Summary written: {summary_path}")
    print(f"Negative report written: {negative_report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
