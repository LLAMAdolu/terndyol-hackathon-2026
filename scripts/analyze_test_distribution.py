from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trendyol_datathon.constants import RAW_DIR
from trendyol_datathon.data import add_text_columns, read_raw_tables
from trendyol_datathon.text import tokenize


def describe_numeric(values: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values)
    if values.size == 0:
        return {
            "count": 0,
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "p01": 0.0,
            "p05": 0.0,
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
        "p01": float(np.quantile(values, 0.01)),
        "p05": float(np.quantile(values, 0.05)),
        "p10": float(np.quantile(values, 0.10)),
        "p25": float(np.quantile(values, 0.25)),
        "p50": float(np.quantile(values, 0.50)),
        "p75": float(np.quantile(values, 0.75)),
        "p90": float(np.quantile(values, 0.90)),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
        "max": float(np.max(values)),
    }


def token_stats(query: object, title: object, product_text: object) -> tuple[int, int, int, float, float]:
    q_tokens = tokenize(query)
    title_tokens = tokenize(title)
    product_tokens = tokenize(product_text)
    q_len = len(q_tokens)
    title_overlap = len(q_tokens & title_tokens)
    product_overlap = len(q_tokens & product_tokens)
    title_coverage = title_overlap / q_len if q_len else 0.0
    product_coverage = product_overlap / q_len if q_len else 0.0
    return q_len, title_overlap, product_overlap, title_coverage, product_coverage


def update_counter(counter: Counter[str], series: pd.Series) -> None:
    counter.update(series.fillna("").astype(str).tolist())


def top_counter(counter: Counter[str], n: int = 30) -> list[dict[str, Any]]:
    total = sum(counter.values())
    return [
        {"value": key, "count": int(count), "share": float(count / total) if total else 0.0}
        for key, count in counter.most_common(n)
    ]


def load_submission_positive_rates(report_path: Path) -> dict[str, float]:
    if not report_path.exists():
        return {}
    df = pd.read_csv(report_path)
    rates = {}
    for row in df.itertuples(index=False):
        name = Path(str(row.file)).name
        rates[name] = float(row.positive_rate)
    return rates


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze raw test candidate distribution.")
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--chunksize", type=int, default=200_000)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "test_distribution")
    args = parser.parse_args()

    tables = read_raw_tables(args.data_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_pairs = tables.training_pairs.copy()
    test_pairs = tables.submission_pairs.copy()
    items = tables.items.copy()
    terms = tables.terms.copy()

    term_candidate_counts = test_pairs.groupby("term_id").size().astype("int32")
    item_term_counts = test_pairs.groupby("item_id").size().astype("int32")

    train_items = train_pairs[["item_id"]].merge(
        items[["item_id", "category", "brand"]],
        on="item_id",
        how="left",
        validate="many_to_one",
    )
    train_categories = set(train_items["category"].fillna("").astype(str))
    train_brands = set(train_items["brand"].fillna("").astype(str))

    test_terms = set(test_pairs["term_id"].astype(str))
    train_terms = set(train_pairs["term_id"].astype(str))
    test_items = set(test_pairs["item_id"].astype(str))
    train_item_ids = set(train_pairs["item_id"].astype(str))

    category_counter: Counter[str] = Counter()
    brand_counter: Counter[str] = Counter()
    gender_counter: Counter[str] = Counter()
    age_counter: Counter[str] = Counter()
    per_term_category_counts: dict[str, Counter[str]] = defaultdict(Counter)
    per_term_brand_counts: dict[str, Counter[str]] = defaultdict(Counter)
    query_token_lengths: list[np.ndarray] = []
    title_overlaps: list[np.ndarray] = []
    product_overlaps: list[np.ndarray] = []
    title_coverages: list[np.ndarray] = []
    product_coverages: list[np.ndarray] = []

    item_cols = ["item_id", "title", "category", "brand", "gender", "age_group", "attributes"]
    term_cols = ["term_id", "query"]
    item_lookup = items[item_cols]
    term_lookup = terms[term_cols]

    for chunk_no, chunk in enumerate(
        pd.read_csv(
            args.data_dir / "submission_pairs.csv",
            dtype=str,
            keep_default_na=False,
            low_memory=False,
            chunksize=args.chunksize,
        ),
        start=1,
    ):
        joined = chunk.merge(term_lookup, on="term_id", how="left", validate="many_to_one")
        joined = joined.merge(item_lookup, on="item_id", how="left", validate="many_to_one")
        joined = add_text_columns(joined)

        update_counter(category_counter, joined["category"])
        update_counter(brand_counter, joined["brand"])
        update_counter(gender_counter, joined["gender"])
        update_counter(age_counter, joined["age_group"])

        for row in joined[["term_id", "category", "brand"]].itertuples(index=False):
            term_id = str(row.term_id)
            per_term_category_counts[term_id][str(row.category)] += 1
            per_term_brand_counts[term_id][str(row.brand)] += 1

        stats = np.fromiter(
            (
                value
                for row in joined[["query", "title", "product_text"]].itertuples(index=False)
                for value in token_stats(row.query, row.title, row.product_text)
            ),
            dtype=np.float32,
            count=len(joined) * 5,
        ).reshape(len(joined), 5)
        query_token_lengths.append(stats[:, 0].astype(np.int16))
        title_overlaps.append(stats[:, 1].astype(np.int16))
        product_overlaps.append(stats[:, 2].astype(np.int16))
        title_coverages.append(stats[:, 3].astype(np.float32))
        product_coverages.append(stats[:, 4].astype(np.float32))
        print(f"Processed test distribution chunk {chunk_no}: rows={len(joined):,}", flush=True)

    query_token_lengths_arr = np.concatenate(query_token_lengths)
    title_overlaps_arr = np.concatenate(title_overlaps)
    product_overlaps_arr = np.concatenate(product_overlaps)
    title_coverages_arr = np.concatenate(title_coverages)
    product_coverages_arr = np.concatenate(product_coverages)

    test_categories = set(category_counter)
    test_brands = set(brand_counter)
    category_nunique = np.asarray([len(counter) for counter in per_term_category_counts.values()])
    brand_nunique = np.asarray([len(counter) for counter in per_term_brand_counts.values()])
    category_top_share = np.asarray(
        [
            max(counter.values()) / sum(counter.values()) if counter else 0.0
            for counter in per_term_category_counts.values()
        ],
        dtype=np.float32,
    )
    brand_top_share = np.asarray(
        [
            max(counter.values()) / sum(counter.values()) if counter else 0.0
            for counter in per_term_brand_counts.values()
        ],
        dtype=np.float32,
    )

    submission_rates = load_submission_positive_rates(
        ROOT / "reports" / "submission_analysis" / "submission_summary.csv"
    )

    report = {
        "raw_rows": {
            "items": int(len(items)),
            "terms": int(len(terms)),
            "training_pairs": int(len(train_pairs)),
            "submission_pairs": int(len(test_pairs)),
            "sample_submission": int(len(tables.sample_submission)),
        },
        "test_pairs": {
            "rows": int(len(test_pairs)),
            "unique_term_id": int(test_pairs["term_id"].nunique()),
            "unique_item_id": int(test_pairs["item_id"].nunique()),
        },
        "candidate_items_per_term": describe_numeric(term_candidate_counts.to_numpy()),
        "terms_per_item": describe_numeric(item_term_counts.to_numpy()),
        "query_token_length_weighted_by_pair": describe_numeric(query_token_lengths_arr),
        "query_title_token_overlap": describe_numeric(title_overlaps_arr),
        "query_product_token_overlap": describe_numeric(product_overlaps_arr),
        "query_title_token_coverage": describe_numeric(title_coverages_arr),
        "query_product_token_coverage": describe_numeric(product_coverages_arr),
        "w0_word_overlap_positive_rate_from_distribution": float((product_overlaps_arr > 0).mean()),
        "train_test_overlap": {
            "term_id_count": int(len(train_terms & test_terms)),
            "term_id_rate_vs_train": float(len(train_terms & test_terms) / len(train_terms)),
            "term_id_rate_vs_test": float(len(train_terms & test_terms) / len(test_terms)),
            "item_id_count": int(len(train_item_ids & test_items)),
            "item_id_rate_vs_train": float(len(train_item_ids & test_items) / len(train_item_ids)),
            "item_id_rate_vs_test": float(len(train_item_ids & test_items) / len(test_items)),
            "category_count": int(len(train_categories & test_categories)),
            "category_rate_vs_train": float(len(train_categories & test_categories) / len(train_categories)),
            "category_rate_vs_test": float(len(train_categories & test_categories) / len(test_categories)),
            "brand_count": int(len(train_brands & test_brands)),
            "brand_rate_vs_train": float(len(train_brands & test_brands) / len(train_brands)),
            "brand_rate_vs_test": float(len(train_brands & test_brands) / len(test_brands)),
        },
        "category_distribution_top30": top_counter(category_counter, 30),
        "brand_distribution_top30": top_counter(brand_counter, 30),
        "gender_distribution": top_counter(gender_counter, 20),
        "age_group_distribution": top_counter(age_counter, 20),
        "category_diversity_per_term": {
            "unique_categories_per_term": describe_numeric(category_nunique),
            "top_category_share_per_term": describe_numeric(category_top_share),
        },
        "brand_diversity_per_term": {
            "unique_brands_per_term": describe_numeric(brand_nunique),
            "top_brand_share_per_term": describe_numeric(brand_top_share),
        },
        "submission_positive_rates": {
            key: submission_rates[key]
            for key in sorted(submission_rates)
            if key
            in {
                "full_balanced_char_global.csv",
                "w0_word_overlap.csv",
                "quick_tfidf.csv",
                "full_lgb_cat_fast.csv",
                "full_lgb_cat_fast_rescore_global.csv",
            }
        },
    }

    report_path = args.output_dir / "test_distribution_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    pd.DataFrame(
        {
            "term_id": term_candidate_counts.index.astype(str),
            "candidate_count": term_candidate_counts.to_numpy(),
        }
    ).to_csv(args.output_dir / "term_candidate_counts.csv", index=False)
    pd.DataFrame(top_counter(category_counter, 200)).to_csv(
        args.output_dir / "top_categories.csv",
        index=False,
    )
    pd.DataFrame(top_counter(brand_counter, 200)).to_csv(
        args.output_dir / "top_brands.csv",
        index=False,
    )

    print(f"Report written: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
