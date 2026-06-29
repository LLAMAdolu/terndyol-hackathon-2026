from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trendyol_datathon.constants import PROCESSED_DIR, RAW_DIR
from trendyol_datathon.data import add_text_columns, join_pairs, read_raw_tables
from trendyol_datathon.negative_sampling import (
    NegativeSamplingConfig,
    generate_negative_pairs,
)
from trendyol_datathon.text import tokenize


def category_parent(category: object) -> str:
    parts = [part.strip() for part in str(category or "").split("/") if part.strip()]
    if len(parts) <= 1:
        return parts[0] if parts else ""
    return "/".join(parts[:-1])


def describe_numeric(values: np.ndarray) -> dict[str, float | int]:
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


def split_positive_pairs(
    positives: pd.DataFrame,
    group_column: str,
    val_size: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=random_state)
    y = np.ones(len(positives), dtype=np.int8)
    groups = positives[group_column].astype(str).to_numpy()
    train_idx, val_idx = next(splitter.split(positives, y, groups=groups))
    return (
        positives.iloc[train_idx].reset_index(drop=True),
        positives.iloc[val_idx].reset_index(drop=True),
    )


def existing_or_generated_negatives(
    positives: pd.DataFrame,
    items: pd.DataFrame,
    terms: pd.DataFrame,
    processed_dir: Path,
    random_state: int,
) -> pd.DataFrame:
    candidate = processed_dir / "full_balanced_char" / "synthetic_negatives.parquet"
    if candidate.exists():
        negatives = pd.read_parquet(candidate)
        if {"term_id", "item_id", "label"}.issubset(negatives.columns):
            return negatives

    config = NegativeSamplingConfig(
        random_per_positive=1,
        same_category_per_positive=1,
        sibling_category_per_positive=1,
        attribute_conflict_per_positive=1,
        tfidf_per_term=0,
        random_state=random_state,
    )
    return generate_negative_pairs(positives, items, terms, config)


def add_negative_type(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "negative_strategy" in df.columns and "negative_type" not in df.columns:
        df["negative_type"] = df["negative_strategy"]
    if "negative_type" not in df.columns:
        df["negative_type"] = np.where(df["label"].astype(int).eq(1), "positive", "unknown")
    df.loc[df["label"].astype(int).eq(1), "negative_type"] = "positive"
    return df


class CandidateSampler:
    def __init__(
        self,
        items: pd.DataFrame,
        positives: pd.DataFrame,
        terms: pd.DataFrame,
        validation_term_ids: set[str],
        random_state: int,
        max_items_per_token: int,
    ) -> None:
        self.rng = np.random.default_rng(random_state)
        self.items = add_text_columns(items).copy()
        self.items["category_parent"] = self.items["category"].map(category_parent)
        self.items["item_id"] = self.items["item_id"].astype(str)
        self.items_by_id = self.items.set_index("item_id", drop=False)
        self.all_item_ids = self.items["item_id"].to_numpy(dtype=str)
        self.by_category = self._build_group_arrays("category")
        self.by_parent = self._build_group_arrays("category_parent")
        self.product_tokens = {
            str(row.item_id): tokenize(row.product_text)
            for row in self.items[["item_id", "product_text"]].itertuples(index=False)
        }
        self.terms_by_id = terms.set_index("term_id")["query"].astype(str).to_dict()
        self.positive_lookup = (
            positives.groupby("term_id")["item_id"].apply(lambda s: set(s.astype(str))).to_dict()
        )
        positive_joined = positives[["term_id", "item_id"]].merge(
            self.items[["item_id", "category", "brand"]],
            on="item_id",
            how="left",
            validate="many_to_one",
        )
        self.positive_categories = (
            positive_joined.groupby("term_id")["category"].apply(lambda s: set(s.astype(str))).to_dict()
        )
        self.positive_brands = (
            positive_joined.groupby("term_id")["brand"].apply(lambda s: set(s.astype(str))).to_dict()
        )
        self.term_positive_items = {
            term_id: list(items_for_term)
            for term_id, items_for_term in self.positive_lookup.items()
        }
        self.token_to_items = self._build_limited_token_index(validation_term_ids, max_items_per_token)
        self.filtered_false_negative_risk = 0

    def _build_group_arrays(self, column: str) -> dict[str, np.ndarray]:
        return {
            str(group_key): group["item_id"].astype(str).to_numpy()
            for group_key, group in self.items.groupby(column, dropna=False)
        }

    def _build_limited_token_index(
        self,
        validation_term_ids: set[str],
        max_items_per_token: int,
    ) -> dict[str, list[str]]:
        query_vocab: set[str] = set()
        for term_id in validation_term_ids:
            query_vocab.update(tokenize(self.terms_by_id.get(term_id, "")))
        token_to_items: dict[str, list[str]] = {token: [] for token in query_vocab}
        if not query_vocab:
            return token_to_items
        for row in self.items[["item_id", "product_text"]].itertuples(index=False):
            item_id = str(row.item_id)
            for token in tokenize(row.product_text) & query_vocab:
                bucket = token_to_items[token]
                if len(bucket) < max_items_per_token:
                    bucket.append(item_id)
        return token_to_items

    def _positive_seed_items(self, term_id: str) -> list[pd.Series]:
        seed_ids = self.term_positive_items.get(term_id, [])
        seeds = []
        for item_id in seed_ids:
            if item_id in self.items_by_id.index:
                seeds.append(self.items_by_id.loc[item_id])
        return seeds

    def _sample_pool(self, pool: np.ndarray | list[str], count: int) -> list[str]:
        if count <= 0 or len(pool) == 0:
            return []
        pool_array = np.asarray(pool, dtype=str)
        replace = len(pool_array) < count
        size = min(max(count * 4, count), len(pool_array) if not replace else count * 4)
        picks = self.rng.choice(pool_array, size=size, replace=replace)
        return [str(item_id) for item_id in picks]

    def _lexical_pool(self, term_id: str, count: int) -> list[str]:
        tokens = tokenize(self.terms_by_id.get(term_id, ""))
        candidates: list[str] = []
        for token in tokens:
            bucket = self.token_to_items.get(token, [])
            if not bucket:
                continue
            candidates.extend(self._sample_pool(bucket, max(count, 20)))
        if not candidates:
            return []
        unique = list(dict.fromkeys(candidates))
        query_tokens = tokens
        scored = []
        for item_id in unique:
            overlap = len(query_tokens & self.product_tokens.get(item_id, set()))
            if overlap > 0:
                scored.append((overlap, item_id))
        scored.sort(reverse=True)
        return [item_id for _, item_id in scored[: max(count * 3, count)]]

    def _is_false_negative_risk(self, term_id: str, item_id: str) -> bool:
        query_tokens = tokenize(self.terms_by_id.get(term_id, ""))
        if not query_tokens:
            return False
        item_tokens = self.product_tokens.get(item_id, set())
        coverage = len(query_tokens & item_tokens) / len(query_tokens)
        if coverage < 1.0:
            return False
        if item_id not in self.items_by_id.index:
            return False
        item = self.items_by_id.loc[item_id]
        category_match = str(item.get("category", "")) in self.positive_categories.get(term_id, set())
        brand_match = str(item.get("brand", "")) in self.positive_brands.get(term_id, set())
        return bool(category_match and brand_match)

    def add_candidate(
        self,
        records: list[dict[str, Any]],
        seen: set[tuple[str, str]],
        term_id: str,
        item_id: str,
        negative_type: str,
    ) -> bool:
        key = (term_id, item_id)
        if key in seen:
            return False
        if item_id in self.positive_lookup.get(term_id, set()):
            return False
        if self._is_false_negative_risk(term_id, item_id):
            self.filtered_false_negative_risk += 1
            return False
        seen.add(key)
        records.append(
            {
                "id": f"VAL_NEG_{negative_type}_{len(records)}",
                "term_id": term_id,
                "item_id": item_id,
                "label": 0,
                "negative_type": negative_type,
            }
        )
        return True

    def sample_for_term(
        self,
        term_id: str,
        target_negatives: int,
        include_lexical: bool = True,
    ) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        seeds = self._positive_seed_items(term_id)

        if include_lexical:
            for item_id in self._lexical_pool(term_id, max(target_negatives // 2, 1)):
                self.add_candidate(records, seen, term_id, item_id, "lexical_hard")
                if len(records) >= target_negatives:
                    return records

        for seed in seeds:
            category = str(seed.get("category", ""))
            parent = str(seed.get("category_parent", ""))
            for item_id in self._sample_pool(self.by_category.get(category, []), 16):
                self.add_candidate(records, seen, term_id, item_id, "same_category")
                if len(records) >= target_negatives:
                    return records
            for item_id in self._sample_pool(self.by_parent.get(parent, []), 16):
                self.add_candidate(records, seen, term_id, item_id, "sibling_category")
                if len(records) >= target_negatives:
                    return records

        for item_id in self._sample_pool(self.all_item_ids, target_negatives * 3):
            self.add_candidate(records, seen, term_id, item_id, "random_backfill")
            if len(records) >= target_negatives:
                return records
        return records


def hard_validation_negatives(
    val_positives: pd.DataFrame,
    sampler: CandidateSampler,
    negatives_per_positive: int,
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    term_counts = val_positives.groupby("term_id").size().to_dict()
    for term_no, (term_id, positive_count) in enumerate(term_counts.items(), start=1):
        target = int(positive_count) * negatives_per_positive
        records.extend(sampler.sample_for_term(str(term_id), target, include_lexical=True))
        if term_no % 500 == 0:
            print(f"Hard validation negatives: processed terms={term_no:,}", flush=True)
    return pd.DataFrame.from_records(records)


def test_like_validation(
    val_positives: pd.DataFrame,
    sampler: CandidateSampler,
    test_candidate_counts: pd.Series,
    max_candidates_per_term: int,
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    seen_terms = val_positives.groupby("term_id")["item_id"].apply(list)
    candidate_count_values = test_candidate_counts.to_numpy()
    for term_no, (term_id, positive_items) in enumerate(seen_terms.items(), start=1):
        term_id = str(term_id)
        positives_for_term = [
            {
                "id": f"VAL_POS_test_like_{term_id}_{idx}",
                "term_id": term_id,
                "item_id": str(item_id),
                "label": 1,
                "negative_type": "positive",
            }
            for idx, item_id in enumerate(positive_items)
        ]
        drawn_target = int(sampler.rng.choice(candidate_count_values))
        target_rows = min(max(drawn_target, len(positives_for_term) + 1), max_candidates_per_term)
        target_negatives = max(target_rows - len(positives_for_term), 0)
        negatives = sampler.sample_for_term(term_id, target_negatives, include_lexical=True)
        records.extend(positives_for_term)
        records.extend(negatives)
        if term_no % 500 == 0:
            print(f"Test-like validation: processed terms={term_no:,}", flush=True)
    return pd.DataFrame.from_records(records)


def summarize_pairs(
    name: str,
    pairs: pd.DataFrame,
    terms: pd.DataFrame,
    items: pd.DataFrame,
    false_negative_filtered: int = 0,
) -> dict[str, Any]:
    pairs = add_negative_type(pairs)
    joined = join_pairs(
        pairs[["id", "term_id", "item_id", "label"]],
        terms,
        items,
        f"{name} validation pairs",
    )
    labels = joined["label"].astype(int)
    counts_by_term = pairs.groupby("term_id").size().to_numpy()
    category_counts = joined["category"].fillna("").astype(str).value_counts().head(20)
    negative_counts = pairs["negative_type"].fillna("unknown").astype(str).value_counts()
    overlap_values = np.fromiter(
        (
            len(tokenize(row.query) & tokenize(row.product_text))
            for row in joined[["query", "product_text"]].itertuples(index=False)
        ),
        dtype=np.float32,
        count=len(joined),
    )
    return {
        "name": name,
        "rows": int(len(pairs)),
        "positive_rows": int(labels.sum()),
        "negative_rows": int((1 - labels).sum()),
        "positive_rate": float(labels.mean()) if len(labels) else 0.0,
        "unique_term_id": int(pairs["term_id"].nunique()),
        "unique_item_id": int(pairs["item_id"].nunique()),
        "rows_per_term": describe_numeric(counts_by_term),
        "negative_type_counts": {str(key): int(value) for key, value in negative_counts.items()},
        "top_categories": [
            {"category": str(key), "count": int(value)}
            for key, value in category_counts.items()
        ],
        "query_product_token_overlap": describe_numeric(overlap_values),
        "false_negative_risk_filtered": int(false_negative_filtered),
    }


def save_split(df: pd.DataFrame, path: Path) -> Path:
    df = add_negative_type(df)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="Build stronger validation split datasets.")
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DIR / "validation")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports" / "validation")
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--hard-negatives-per-positive", type=int, default=4)
    parser.add_argument("--max-test-like-candidates-per-term", type=int, default=120)
    parser.add_argument("--max-items-per-token", type=int, default=20_000)
    args = parser.parse_args()

    tables = read_raw_tables(args.data_dir)
    positives = tables.training_pairs.copy()
    positives["label"] = 1
    positives["negative_type"] = "positive"

    term_train_pos, term_val_pos = split_positive_pairs(
        positives,
        "term_id",
        args.val_size,
        args.random_state,
    )
    _, item_val_pos = split_positive_pairs(
        positives,
        "item_id",
        args.val_size,
        args.random_state,
    )

    existing_negatives = existing_or_generated_negatives(
        positives,
        tables.items,
        tables.terms,
        args.processed_dir,
        args.random_state,
    )
    existing_negatives = add_negative_type(existing_negatives)
    synthetic_pairs = pd.concat(
        [
            positives[["id", "term_id", "item_id", "label", "negative_type"]],
            existing_negatives[["id", "term_id", "item_id", "label", "negative_type"]],
        ],
        ignore_index=True,
    ).drop_duplicates(["term_id", "item_id"], keep="first")
    _, synthetic_val = split_positive_pairs(
        synthetic_pairs,
        "term_id",
        args.val_size,
        args.random_state,
    )

    base_neg_config = NegativeSamplingConfig(
        random_per_positive=1,
        same_category_per_positive=1,
        sibling_category_per_positive=1,
        attribute_conflict_per_positive=1,
        tfidf_per_term=0,
        random_state=args.random_state,
    )
    term_val_neg = generate_negative_pairs(term_val_pos, tables.items, tables.terms, base_neg_config)
    item_val_neg = generate_negative_pairs(item_val_pos, tables.items, tables.terms, base_neg_config)
    term_group_val = pd.concat(
        [
            term_val_pos[["id", "term_id", "item_id", "label", "negative_type"]],
            add_negative_type(term_val_neg)[["id", "term_id", "item_id", "label", "negative_type"]],
        ],
        ignore_index=True,
    )
    item_group_val = pd.concat(
        [
            item_val_pos[["id", "term_id", "item_id", "label", "negative_type"]],
            add_negative_type(item_val_neg)[["id", "term_id", "item_id", "label", "negative_type"]],
        ],
        ignore_index=True,
    )

    validation_terms = set(term_val_pos["term_id"].astype(str))
    print("Building lexical token index for hard/test-like validation...", flush=True)
    sampler = CandidateSampler(
        items=tables.items,
        positives=positives,
        terms=tables.terms,
        validation_term_ids=validation_terms,
        random_state=args.random_state,
        max_items_per_token=args.max_items_per_token,
    )

    print("Building hard validation negatives...", flush=True)
    hard_neg = hard_validation_negatives(
        term_val_pos,
        sampler,
        negatives_per_positive=args.hard_negatives_per_positive,
    )
    hard_val = pd.concat(
        [
            term_val_pos[["id", "term_id", "item_id", "label", "negative_type"]],
            hard_neg[["id", "term_id", "item_id", "label", "negative_type"]],
        ],
        ignore_index=True,
    )

    print("Building test-like validation candidates...", flush=True)
    test_candidate_counts = tables.submission_pairs.groupby("term_id").size().astype("int32")
    test_like_val = test_like_validation(
        term_val_pos,
        sampler,
        test_candidate_counts,
        max_candidates_per_term=args.max_test_like_candidates_per_term,
    )

    splits = {
        "synthetic_val": synthetic_val,
        "term_group_val": term_group_val,
        "item_group_val": item_group_val,
        "hard_val": hard_val,
        "test_like_val": test_like_val,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    output_paths = {}
    summaries = []
    false_negative_filtered = sampler.filtered_false_negative_risk
    for name, df in splits.items():
        output_path = save_split(df, args.output_dir / f"{name}.parquet")
        output_paths[name] = str(output_path.relative_to(ROOT))
        summaries.append(
            summarize_pairs(
                name,
                df,
                tables.terms,
                tables.items,
                false_negative_filtered=false_negative_filtered
                if name in {"hard_val", "test_like_val"}
                else 0,
            )
        )
        print(f"Saved {name}: rows={len(df):,} -> {output_path}", flush=True)

    report = {
        "config": {
            "val_size": args.val_size,
            "random_state": args.random_state,
            "hard_negatives_per_positive": args.hard_negatives_per_positive,
            "max_test_like_candidates_per_term": args.max_test_like_candidates_per_term,
            "max_items_per_token": args.max_items_per_token,
        },
        "paths": output_paths,
        "summaries": summaries,
    }
    report_path = args.report_dir / "validation_splits_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(summaries).to_csv(args.report_dir / "validation_splits_summary.csv", index=False)
    print(f"Validation report written: {report_path}")
    print(f"False-negative-risk filtered candidates: {false_negative_filtered:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
