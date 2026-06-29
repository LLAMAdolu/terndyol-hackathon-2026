from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trendyol_datathon.constants import PROCESSED_DIR, RAW_DIR
from trendyol_datathon.data import add_text_columns, iter_test_chunks, read_raw_tables
from trendyol_datathon.text import tokenize


WORD_WEIGHT = 0.45
CHAR_WEIGHT = 0.55


def product_text(items: pd.DataFrame) -> pd.Series:
    items = add_text_columns(items)
    return items["product_text"].fillna("").astype(str)


def query_text(terms: pd.DataFrame) -> pd.Series:
    return terms["query"].fillna("").astype(str)


def fit_retrieval_index(
    item_text: pd.Series,
    word_max_features: int,
    char_max_features: int,
    min_df: int,
) -> tuple[TfidfVectorizer, TfidfVectorizer, sparse.csr_matrix]:
    word = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=min_df,
        max_features=word_max_features,
        token_pattern=r"(?u)\b\w\w+\b",
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32,
    )
    char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=min_df,
        max_features=char_max_features,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32,
    )
    print("Fitting word retrieval vectorizer...", flush=True)
    item_word = word.fit_transform(item_text)
    print("Fitting char retrieval vectorizer...", flush=True)
    item_char = char.fit_transform(item_text)
    item_matrix = sparse.hstack([item_word * WORD_WEIGHT, item_char * CHAR_WEIGHT], format="csr")
    return word, char, item_matrix


def transform_queries(
    queries: pd.Series,
    word: TfidfVectorizer,
    char: TfidfVectorizer,
) -> sparse.csr_matrix:
    query_word = word.transform(queries)
    query_char = char.transform(queries)
    return sparse.hstack([query_word * WORD_WEIGHT, query_char * CHAR_WEIGHT], format="csr")


def rowwise_cosine(
    vectorizer: TfidfVectorizer,
    left: pd.Series,
    right: pd.Series,
) -> np.ndarray:
    left_matrix = vectorizer.transform(left.fillna("").astype(str))
    right_matrix = vectorizer.transform(right.fillna("").astype(str))
    return np.asarray(left_matrix.multiply(right_matrix).sum(axis=1)).ravel().astype("float32")


class StreamingParquetWriter:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.writer: pq.ParquetWriter | None = None
        self.rows = 0

    def write_frame(self, frame: pd.DataFrame) -> None:
        if frame.empty:
            return
        table = pa.Table.from_pandas(frame, preserve_index=False)
        if self.writer is None:
            if self.path.exists():
                self.path.unlink()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.writer = pq.ParquetWriter(self.path, table.schema, compression="zstd")
        self.writer.write_table(table)
        self.rows += len(frame)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
            self.writer = None


def top_k_from_sparse_row(row: sparse.csr_matrix, k: int) -> tuple[np.ndarray, np.ndarray]:
    if row.nnz == 0:
        return np.array([], dtype=np.int32), np.array([], dtype=np.float32)
    data = row.data
    indices = row.indices
    if len(data) > k:
        top_pos = np.argpartition(data, -k)[-k:]
        order = top_pos[np.argsort(data[top_pos])[::-1]]
    else:
        order = np.argsort(data)[::-1]
    return indices[order].astype(np.int32), data[order].astype(np.float32)


def build_known_positive_maps(training_pairs: pd.DataFrame, items: pd.DataFrame) -> tuple[dict[str, set[str]], dict[tuple[str, str], str], dict[str, set[str]], dict[str, set[str]]]:
    positive_lookup = (
        training_pairs.groupby("term_id")["item_id"].apply(lambda s: set(s.astype(str))).to_dict()
    )
    id_lookup = {
        (str(row.term_id), str(row.item_id)): str(row.id)
        for row in training_pairs[["id", "term_id", "item_id"]].itertuples(index=False)
    }
    joined = training_pairs[["term_id", "item_id"]].merge(
        items[["item_id", "category", "brand"]],
        on="item_id",
        how="left",
        validate="many_to_one",
    )
    categories = joined.groupby("term_id")["category"].apply(lambda s: set(s.fillna("").astype(str))).to_dict()
    brands = joined.groupby("term_id")["brand"].apply(lambda s: set(s.fillna("").astype(str))).to_dict()
    return positive_lookup, id_lookup, categories, brands


def is_false_negative_risk(
    term_id: str,
    item_id: str,
    query: str,
    item_token_cache: dict[str, set[str]],
    item_meta: pd.DataFrame,
    positive_categories: dict[str, set[str]],
    positive_brands: dict[str, set[str]],
) -> bool:
    query_tokens = tokenize(query)
    if not query_tokens:
        return False
    if item_id not in item_meta.index:
        return False
    row = item_meta.loc[item_id]
    tokens = item_token_cache.get(item_id)
    if tokens is None:
        tokens = tokenize(row.get("product_text", ""))
        item_token_cache[item_id] = tokens
    if len(query_tokens & tokens) / len(query_tokens) < 1.0:
        return False
    category_match = str(row.get("category", "")) in positive_categories.get(term_id, set())
    brand_match = str(row.get("brand", "")) in positive_brands.get(term_id, set())
    return bool(category_match or brand_match)


def write_test_pair_retrieval_features(
    data_dir: Path,
    output_path: Path,
    word: TfidfVectorizer,
    char: TfidfVectorizer,
    test_chunksize: int,
) -> dict[str, Any]:
    print("Building test pair retrieval feature cache...", flush=True)
    tables = read_raw_tables(data_dir)
    candidate_counts = tables.submission_pairs.groupby("term_id").size().astype("int32")
    term_offsets: Counter[str] = Counter()
    writer = StreamingParquetWriter(output_path)
    started = time.time()
    chunk_index = 0

    for chunk in iter_test_chunks(data_dir, chunksize=test_chunksize):
        chunk_index += 1
        term_ids = chunk["term_id"].astype(str)
        local_rank = chunk.groupby("term_id").cumcount().astype("int32") + 1
        offsets = term_ids.map(lambda term_id: term_offsets[str(term_id)]).astype("int32")
        candidate_rank = (local_rank + offsets).astype("int32")
        counts_in_chunk = term_ids.value_counts()
        for term_id, count in counts_in_chunk.items():
            term_offsets[str(term_id)] += int(count)

        candidate_count = term_ids.map(candidate_counts).astype("int32")
        word_score = rowwise_cosine(word, chunk["query"], chunk["product_text"])
        char_score = rowwise_cosine(char, chunk["query"], chunk["product_text"])
        pair_score = (
            word_score * (WORD_WEIGHT * WORD_WEIGHT)
            + char_score * (CHAR_WEIGHT * CHAR_WEIGHT)
        ).astype("float32")
        feature_frame = pd.DataFrame(
            {
                "id": chunk["id"].astype(str).to_numpy(),
                "term_id": term_ids.to_numpy(),
                "item_id": chunk["item_id"].astype(str).to_numpy(),
                "retrieval_pair_score": pair_score,
                "retrieval_word_score": word_score,
                "retrieval_char_score": char_score,
                "test_candidate_rank": candidate_rank.to_numpy(dtype=np.int32),
                "test_candidate_count": candidate_count.to_numpy(dtype=np.int32),
                "test_candidate_rank_pct": (
                    candidate_rank.to_numpy(dtype=np.float32)
                    / np.maximum(candidate_count.to_numpy(dtype=np.float32), 1.0)
                ).astype("float32"),
            }
        )
        writer.write_frame(feature_frame)
        if chunk_index % 5 == 0:
            print(
                f"Test retrieval feature chunks={chunk_index:,}, rows={writer.rows:,}",
                flush=True,
            )

    writer.close()
    return {
        "test_pair_feature_path": str(output_path),
        "test_pair_feature_rows": int(writer.rows),
        "test_pair_feature_elapsed_seconds": float(time.time() - started),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build train top-N retrieval candidate dataset.")
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DIR / "retrieval_candidates_top100")
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--word-max-features", type=int, default=300_000)
    parser.add_argument("--char-max-features", type=int, default=300_000)
    parser.add_argument("--min-df", type=int, default=2)
    parser.add_argument("--skip-false-negative-risk", action="store_true")
    parser.add_argument("--flush-rows", type=int, default=250_000)
    parser.add_argument("--write-test-pair-features", action="store_true")
    parser.add_argument("--test-chunksize", type=int, default=200_000)
    args = parser.parse_args()

    start = time.time()
    tables = read_raw_tables(args.data_dir)
    items = add_text_columns(tables.items)
    terms_with_positives = (
        tables.training_pairs["term_id"].astype(str).drop_duplicates().reset_index(drop=True)
    )
    term_frame = tables.terms[tables.terms["term_id"].astype(str).isin(set(terms_with_positives))].copy()
    term_frame = term_frame.set_index("term_id").loc[terms_with_positives].reset_index()
    item_ids = items["item_id"].astype(str).to_numpy()
    item_text = product_text(items)
    positive_lookup, id_lookup, positive_categories, positive_brands = build_known_positive_maps(
        tables.training_pairs,
        items,
    )
    item_meta = items.set_index("item_id", drop=False)
    item_token_cache: dict[str, set[str]] = {}

    word, char, item_matrix = fit_retrieval_index(
        item_text,
        word_max_features=args.word_max_features,
        char_max_features=args.char_max_features,
        min_df=args.min_df,
    )
    print(f"Item retrieval matrix shape={item_matrix.shape}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    vectorizer_path = args.output_dir / "retrieval_vectorizers.joblib"
    joblib.dump(
        {
            "word": word,
            "char": char,
            "word_weight": WORD_WEIGHT,
            "char_weight": CHAR_WEIGHT,
            "word_max_features": args.word_max_features,
            "char_max_features": args.char_max_features,
            "min_df": args.min_df,
        },
        vectorizer_path,
    )

    records: list[dict[str, Any]] = []
    output_path = args.output_dir / "train_retrieval_candidates.parquet"
    train_writer = StreamingParquetWriter(output_path)
    label_counts: Counter[int] = Counter()
    negative_type_counts: Counter[str] = Counter()
    unique_terms: set[str] = set()
    unique_items: set[str] = set()
    filtered_false_negative_risk = 0
    missed_positive_added = 0
    topk_positive_hits = 0
    query_values = query_text(term_frame).to_numpy()
    term_ids = term_frame["term_id"].astype(str).to_numpy()

    def flush_train_records() -> None:
        if not records:
            return
        frame = pd.DataFrame.from_records(records)
        label_counts.update(frame["label"].astype(int).tolist())
        negative_type_counts.update(frame["negative_type"].astype(str).tolist())
        unique_terms.update(frame["term_id"].astype(str).unique().tolist())
        unique_items.update(frame["item_id"].astype(str).unique().tolist())
        train_writer.write_frame(frame)
        records.clear()

    for start_idx in range(0, len(term_frame), args.batch_size):
        stop_idx = min(start_idx + args.batch_size, len(term_frame))
        q_matrix = transform_queries(
            pd.Series(query_values[start_idx:stop_idx]),
            word,
            char,
        )
        similarities = q_matrix @ item_matrix.T
        for local_idx, term_id in enumerate(term_ids[start_idx:stop_idx]):
            query = str(query_values[start_idx + local_idx])
            positives = positive_lookup.get(str(term_id), set())
            row = similarities.getrow(local_idx)
            candidate_indices, candidate_scores = top_k_from_sparse_row(row, args.top_k)
            seen_items: set[str] = set()
            rank = 1
            for item_index, score in zip(candidate_indices, candidate_scores):
                item_id = str(item_ids[item_index])
                if item_id in seen_items:
                    continue
                label = int(item_id in positives)
                if label:
                    topk_positive_hits += 1
                elif not args.skip_false_negative_risk and is_false_negative_risk(
                    str(term_id),
                    item_id,
                    query,
                    item_token_cache,
                    item_meta,
                    positive_categories,
                    positive_brands,
                ):
                    filtered_false_negative_risk += 1
                    continue
                seen_items.add(item_id)
                records.append(
                    {
                        "id": id_lookup.get((str(term_id), item_id), f"RET_{term_id}_{rank}"),
                        "term_id": str(term_id),
                        "item_id": item_id,
                        "label": label,
                        "negative_type": "retrieval_topk" if not label else "positive",
                        "retrieval_rank": rank,
                        "retrieval_score": float(score),
                    }
                )
                rank += 1
                if rank > args.top_k:
                    break
            for item_id in positives - seen_items:
                records.append(
                    {
                        "id": id_lookup.get((str(term_id), item_id), f"RET_POS_{term_id}_{item_id}"),
                        "term_id": str(term_id),
                        "item_id": item_id,
                        "label": 1,
                        "negative_type": "positive_missed_by_topk",
                        "retrieval_rank": args.top_k + 1,
                        "retrieval_score": 0.0,
                    }
                )
                missed_positive_added += 1
            if len(records) >= args.flush_rows:
                flush_train_records()
        if (start_idx // args.batch_size + 1) % 25 == 0:
            print(f"Processed retrieval batches={start_idx // args.batch_size + 1:,}", flush=True)

    flush_train_records()
    train_writer.close()

    summary = {
        "rows": int(train_writer.rows),
        "positive_rows": int(label_counts.get(1, 0)),
        "negative_rows": int(label_counts.get(0, 0)),
        "positive_rate": float(label_counts.get(1, 0) / train_writer.rows) if train_writer.rows else 0.0,
        "unique_term_id": int(len(unique_terms)),
        "unique_item_id": int(len(unique_items)),
        "negative_type_counts": {str(key): int(value) for key, value in negative_type_counts.items()},
        "top_k": args.top_k,
        "batch_size": args.batch_size,
        "word_max_features": args.word_max_features,
        "char_max_features": args.char_max_features,
        "vectorizer_path": str(vectorizer_path),
        "duplicate_count_removed": 0,
        "duplicate_policy": "per-term seen_items prevents duplicates during generation",
        "topk_positive_hits": int(topk_positive_hits),
        "missed_positive_added": int(missed_positive_added),
        "filtered_false_negative_risk": int(filtered_false_negative_risk),
        "elapsed_seconds": float(time.time() - start),
    }
    if args.write_test_pair_features:
        summary.update(
            write_test_pair_retrieval_features(
                data_dir=args.data_dir,
                output_path=args.output_dir / "test_pair_retrieval_features.parquet",
                word=word,
                char=char,
                test_chunksize=args.test_chunksize,
            )
        )
        summary["elapsed_seconds"] = float(time.time() - start)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Retrieval candidates written: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
