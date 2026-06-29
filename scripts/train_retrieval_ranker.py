from __future__ import annotations

import argparse
import json
import re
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
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trendyol_datathon.constants import ARTIFACTS_DIR, PROCESSED_DIR, RAW_DIR, SUBMISSIONS_DIR
from trendyol_datathon.data import add_text_columns, iter_test_chunks, read_raw_tables, write_submission_checked
from trendyol_datathon.models import best_macro_f1_threshold, predict_proba_positive
from trendyol_datathon.text import normalize_text, tokenize


NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
GENDER_INTENT = {
    "kadin": {"kadin", "kadın", "bayan"},
    "erkek": {"erkek", "bay"},
    "cocuk": {"cocuk", "çocuk", "kiz", "kız", "oglan", "oğlan"},
    "bebek": {"bebek"},
}


def relpath(path: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def gpu_name() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        return "unavailable"
    return "unavailable"


def numbers(value: object) -> set[str]:
    return {match.group(0).replace(",", ".") for match in NUMBER_RE.finditer(normalize_text(value))}


def category_parts(value: object) -> list[str]:
    return [part.strip() for part in str(value or "").split("/") if part.strip()]


def contains_normalized(haystack: object, needle: object) -> float:
    haystack_norm = normalize_text(haystack)
    needle_norm = normalize_text(needle).strip()
    if not haystack_norm or not needle_norm:
        return 0.0
    return float(needle_norm in haystack_norm)


def query_gender_intents(query_tokens: set[str]) -> set[str]:
    found: set[str] = set()
    for intent, variants in GENDER_INTENT.items():
        if query_tokens & variants:
            found.add(intent)
    return found


def product_gender_tokens(gender: object, age_group: object) -> set[str]:
    tokens = tokenize(str(gender) + " " + str(age_group))
    mapped: set[str] = set()
    for intent, variants in GENDER_INTENT.items():
        if tokens & variants:
            mapped.add(intent)
    return mapped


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


def parquet_batches(path: Path, batch_size: int):
    parquet_file = pq.ParquetFile(path)
    for batch in parquet_file.iter_batches(batch_size=batch_size):
        yield batch.to_pandas()


def load_term_stats(path: Path, score_col: str) -> pd.DataFrame:
    raw = pd.read_parquet(path, columns=["term_id", score_col])
    raw["term_id"] = raw["term_id"].astype(str)
    stats = raw.groupby("term_id")[score_col].agg(["count", "mean", "std", "min", "max"]).reset_index()
    stats.columns = [
        "term_id",
        "candidate_count",
        "term_score_mean",
        "term_score_std",
        "term_score_min",
        "term_score_max",
    ]
    stats["term_score_std"] = stats["term_score_std"].fillna(0.0)
    return stats


def prepare_lookup_tables(tables: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
    terms = tables.terms[["term_id", "query"]].copy()
    terms["term_id"] = terms["term_id"].astype(str)
    items = add_text_columns(tables.items.copy())
    items = items[
        [
            "item_id",
            "title",
            "category",
            "brand",
            "gender",
            "age_group",
            "attributes",
            "product_text",
        ]
    ].copy()
    items["item_id"] = items["item_id"].astype(str)
    return terms, items


def join_candidate_frame(
    pairs: pd.DataFrame,
    terms: pd.DataFrame,
    items: pd.DataFrame,
    term_stats: pd.DataFrame,
    score_col: str,
    rank_col: str,
) -> pd.DataFrame:
    frame = pairs.copy()
    frame["term_id"] = frame["term_id"].astype(str)
    frame["item_id"] = frame["item_id"].astype(str)
    if score_col != "retrieval_score":
        frame["retrieval_score"] = pd.to_numeric(frame[score_col], errors="coerce").fillna(0.0).astype("float32")
    else:
        frame["retrieval_score"] = pd.to_numeric(frame["retrieval_score"], errors="coerce").fillna(0.0).astype("float32")
    if rank_col != "retrieval_rank":
        frame["retrieval_rank"] = pd.to_numeric(frame[rank_col], errors="coerce").fillna(0).astype("int32")
    else:
        frame["retrieval_rank"] = pd.to_numeric(frame["retrieval_rank"], errors="coerce").fillna(0).astype("int32")

    frame = frame.merge(terms, on="term_id", how="left", validate="many_to_one")
    frame = frame.merge(items, on="item_id", how="left", validate="many_to_one")
    frame = frame.merge(term_stats, on="term_id", how="left", validate="many_to_one")
    frame["candidate_count"] = frame["candidate_count"].fillna(frame.groupby("term_id")["item_id"].transform("size"))
    frame["candidate_count"] = frame["candidate_count"].astype("float32")
    frame["retrieval_rank_pct"] = (
        frame["retrieval_rank"].astype("float32") / np.maximum(frame["candidate_count"].to_numpy(dtype=np.float32), 1.0)
    )
    for col in ["term_score_mean", "term_score_std", "term_score_min", "term_score_max"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce").fillna(0.0).astype("float32")
    return frame


def make_rank_features(frame: pd.DataFrame) -> pd.DataFrame:
    n = len(frame)
    rows: dict[str, np.ndarray] = {
        "retrieval_score": frame["retrieval_score"].to_numpy(dtype=np.float32),
        "retrieval_rank": frame["retrieval_rank"].to_numpy(dtype=np.float32),
        "retrieval_log_rank": np.log1p(frame["retrieval_rank"].to_numpy(dtype=np.float32)),
        "retrieval_rank_pct": frame["retrieval_rank_pct"].to_numpy(dtype=np.float32),
        "candidate_count": frame["candidate_count"].to_numpy(dtype=np.float32),
        "term_score_mean": frame["term_score_mean"].to_numpy(dtype=np.float32),
        "term_score_std": frame["term_score_std"].to_numpy(dtype=np.float32),
        "term_score_max": frame["term_score_max"].to_numpy(dtype=np.float32),
        "term_score_min": frame["term_score_min"].to_numpy(dtype=np.float32),
        "score_delta_max": (
            frame["term_score_max"].to_numpy(dtype=np.float32) - frame["retrieval_score"].to_numpy(dtype=np.float32)
        ),
        "score_delta_mean": (
            frame["retrieval_score"].to_numpy(dtype=np.float32) - frame["term_score_mean"].to_numpy(dtype=np.float32)
        ),
        "score_z": (
            (frame["retrieval_score"].to_numpy(dtype=np.float32) - frame["term_score_mean"].to_numpy(dtype=np.float32))
            / np.maximum(frame["term_score_std"].to_numpy(dtype=np.float32), 1e-4)
        ),
        "query_char_len": np.zeros(n, dtype=np.float32),
        "title_char_len": np.zeros(n, dtype=np.float32),
        "product_char_len": np.zeros(n, dtype=np.float32),
        "query_token_len": np.zeros(n, dtype=np.float32),
        "title_token_len": np.zeros(n, dtype=np.float32),
        "category_token_len": np.zeros(n, dtype=np.float32),
        "attributes_token_len": np.zeros(n, dtype=np.float32),
        "product_token_len": np.zeros(n, dtype=np.float32),
        "title_overlap": np.zeros(n, dtype=np.float32),
        "category_overlap": np.zeros(n, dtype=np.float32),
        "brand_overlap": np.zeros(n, dtype=np.float32),
        "attributes_overlap": np.zeros(n, dtype=np.float32),
        "product_overlap": np.zeros(n, dtype=np.float32),
        "title_coverage": np.zeros(n, dtype=np.float32),
        "category_coverage": np.zeros(n, dtype=np.float32),
        "attributes_coverage": np.zeros(n, dtype=np.float32),
        "product_coverage": np.zeros(n, dtype=np.float32),
        "title_jaccard": np.zeros(n, dtype=np.float32),
        "product_jaccard": np.zeros(n, dtype=np.float32),
        "exact_query_in_title": np.zeros(n, dtype=np.float32),
        "exact_query_in_product": np.zeros(n, dtype=np.float32),
        "brand_in_query": np.zeros(n, dtype=np.float32),
        "number_overlap": np.zeros(n, dtype=np.float32),
        "number_conflict": np.zeros(n, dtype=np.float32),
        "category_depth": np.zeros(n, dtype=np.float32),
        "category_l1_overlap": np.zeros(n, dtype=np.float32),
        "category_leaf_overlap": np.zeros(n, dtype=np.float32),
        "gender_match": np.zeros(n, dtype=np.float32),
        "gender_conflict": np.zeros(n, dtype=np.float32),
    }
    columns = ["query", "title", "category", "brand", "gender", "age_group", "attributes", "product_text"]
    iterator = frame[columns].fillna("").itertuples(index=False)
    for i, row in enumerate(iterator):
        query = row.query
        title = row.title
        category = row.category
        brand = row.brand
        gender = row.gender
        age_group = row.age_group
        attributes = row.attributes
        product_text = row.product_text

        q_tokens = tokenize(query)
        title_tokens = tokenize(title)
        category_tokens = tokenize(category)
        brand_tokens = tokenize(brand)
        attr_tokens = tokenize(attributes)
        product_tokens = tokenize(product_text)
        q_len = len(q_tokens)

        rows["query_char_len"][i] = len(str(query))
        rows["title_char_len"][i] = len(str(title))
        rows["product_char_len"][i] = len(str(product_text))
        rows["query_token_len"][i] = q_len
        rows["title_token_len"][i] = len(title_tokens)
        rows["category_token_len"][i] = len(category_tokens)
        rows["attributes_token_len"][i] = len(attr_tokens)
        rows["product_token_len"][i] = len(product_tokens)

        title_overlap = len(q_tokens & title_tokens)
        category_overlap = len(q_tokens & category_tokens)
        brand_overlap = len(q_tokens & brand_tokens)
        attr_overlap = len(q_tokens & attr_tokens)
        product_overlap = len(q_tokens & product_tokens)
        title_union = len(q_tokens | title_tokens)
        product_union = len(q_tokens | product_tokens)

        rows["title_overlap"][i] = title_overlap
        rows["category_overlap"][i] = category_overlap
        rows["brand_overlap"][i] = brand_overlap
        rows["attributes_overlap"][i] = attr_overlap
        rows["product_overlap"][i] = product_overlap
        rows["title_coverage"][i] = title_overlap / q_len if q_len else 0.0
        rows["category_coverage"][i] = category_overlap / q_len if q_len else 0.0
        rows["attributes_coverage"][i] = attr_overlap / q_len if q_len else 0.0
        rows["product_coverage"][i] = product_overlap / q_len if q_len else 0.0
        rows["title_jaccard"][i] = title_overlap / title_union if title_union else 0.0
        rows["product_jaccard"][i] = product_overlap / product_union if product_union else 0.0
        rows["exact_query_in_title"][i] = contains_normalized(title, query)
        rows["exact_query_in_product"][i] = contains_normalized(product_text, query)
        rows["brand_in_query"][i] = float(bool(brand_tokens & q_tokens))

        q_numbers = numbers(query)
        product_numbers = numbers(product_text)
        rows["number_overlap"][i] = len(q_numbers & product_numbers)
        rows["number_conflict"][i] = float(bool(q_numbers and product_numbers and not (q_numbers & product_numbers)))

        parts = category_parts(category)
        rows["category_depth"][i] = len(parts)
        if parts:
            rows["category_l1_overlap"][i] = len(q_tokens & tokenize(parts[0]))
            rows["category_leaf_overlap"][i] = len(q_tokens & tokenize(parts[-1]))

        intents = query_gender_intents(q_tokens)
        product_intents = product_gender_tokens(gender, age_group)
        rows["gender_match"][i] = float(bool(intents and product_intents and intents & product_intents))
        rows["gender_conflict"][i] = float(bool(intents and product_intents and not (intents & product_intents)))

    return pd.DataFrame(rows).astype("float32")


def write_feature_cache(
    input_path: Path,
    output_path: Path,
    tables: Any,
    score_col: str,
    rank_col: str,
    batch_size: int,
    include_label: bool,
    include_missed_positives: bool,
) -> dict[str, Any]:
    terms, items = prepare_lookup_tables(tables)
    term_stats = load_term_stats(input_path, score_col)
    writer = StreamingParquetWriter(output_path)
    label_counts: Counter[int] = Counter()
    feature_columns: list[str] | None = None
    excluded_missed_positives = 0
    started = time.time()
    for chunk_no, pairs in enumerate(parquet_batches(input_path, batch_size=batch_size), start=1):
        if not include_missed_positives and "negative_type" in pairs.columns:
            keep_mask = ~pairs["negative_type"].astype(str).eq("positive_missed_by_topk")
            excluded_missed_positives += int((~keep_mask).sum())
            pairs = pairs.loc[keep_mask].reset_index(drop=True)
            if pairs.empty:
                continue
        joined = join_candidate_frame(pairs, terms, items, term_stats, score_col=score_col, rank_col=rank_col)
        features = make_rank_features(joined)
        if feature_columns is None:
            feature_columns = list(features.columns)
        output = joined[["id", "term_id", "item_id"]].copy()
        if include_label:
            output["label"] = pd.to_numeric(joined["label"], errors="coerce").fillna(0).astype("int8")
            label_counts.update(output["label"].astype(int).tolist())
        output = pd.concat([output.reset_index(drop=True), features.reset_index(drop=True)], axis=1)
        writer.write_frame(output)
        if chunk_no % 5 == 0:
            print(f"Feature cache chunks={chunk_no:,}, rows={writer.rows:,}", flush=True)
    writer.close()
    metadata = {
        "path": str(output_path),
        "rows": int(writer.rows),
        "feature_columns": feature_columns or [],
        "label_counts": {str(key): int(value) for key, value in label_counts.items()},
        "include_missed_positives": bool(include_missed_positives),
        "excluded_missed_positives": int(excluded_missed_positives),
        "elapsed_seconds": float(time.time() - started),
    }
    return metadata


def build_test_feature_cache(
    retrieval_features_path: Path,
    output_path: Path,
    data_dir: Path,
    tables: Any,
    batch_size: int,
) -> dict[str, Any]:
    terms, items = prepare_lookup_tables(tables)
    term_stats = load_term_stats(retrieval_features_path, "retrieval_pair_score")
    writer = StreamingParquetWriter(output_path)
    feature_columns: list[str] | None = None
    started = time.time()
    retrieval_batches = parquet_batches(retrieval_features_path, batch_size=batch_size)
    for chunk_no, (raw_chunk, retrieval_chunk) in enumerate(
        zip(iter_test_chunks(data_dir, chunksize=batch_size), retrieval_batches),
        start=1,
    ):
        if not raw_chunk["id"].reset_index(drop=True).equals(retrieval_chunk["id"].reset_index(drop=True)):
            raise RuntimeError(f"Test feature id alignment failed at chunk {chunk_no}.")
        pairs = retrieval_chunk[
            [
                "id",
                "term_id",
                "item_id",
                "retrieval_pair_score",
                "test_candidate_rank",
                "test_candidate_count",
            ]
        ].copy()
        joined = join_candidate_frame(
            pairs,
            terms,
            items,
            term_stats,
            score_col="retrieval_pair_score",
            rank_col="test_candidate_rank",
        )
        joined["candidate_count"] = pd.to_numeric(pairs["test_candidate_count"], errors="coerce").astype("float32")
        joined["retrieval_rank_pct"] = (
            joined["retrieval_rank"].astype("float32")
            / np.maximum(joined["candidate_count"].to_numpy(dtype=np.float32), 1.0)
        )
        features = make_rank_features(joined)
        if feature_columns is None:
            feature_columns = list(features.columns)
        output = joined[["id", "term_id", "item_id"]].copy()
        output = pd.concat([output.reset_index(drop=True), features.reset_index(drop=True)], axis=1)
        writer.write_frame(output)
        if chunk_no % 5 == 0:
            print(f"Test feature cache chunks={chunk_no:,}, rows={writer.rows:,}", flush=True)
    writer.close()
    return {
        "path": str(output_path),
        "rows": int(writer.rows),
        "feature_columns": feature_columns or [],
        "elapsed_seconds": float(time.time() - started),
    }


def load_feature_frame(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    frame["term_id"] = frame["term_id"].astype(str)
    return frame


def feature_columns(frame: pd.DataFrame) -> list[str]:
    blocked = {"id", "term_id", "item_id", "label"}
    return [col for col in frame.columns if col not in blocked]


def validation_terms_from_file(path: Path, train_terms: pd.Series, fraction: float, random_state: int) -> set[str]:
    if path.exists():
        terms = set(pd.read_parquet(path, columns=["term_id"])["term_id"].astype(str))
        terms &= set(train_terms.astype(str).unique())
        if terms:
            return terms
    rng = np.random.default_rng(random_state)
    unique_terms = np.array(sorted(train_terms.astype(str).unique()))
    val_size = max(1, int(len(unique_terms) * fraction))
    return set(rng.choice(unique_terms, size=val_size, replace=False).tolist())


def fit_lightgbm(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    random_state: int,
) -> Any:
    from lightgbm import LGBMClassifier, early_stopping, log_evaluation

    scale_pos_weight = float(max((len(y_train) - y_train.sum()) / max(y_train.sum(), 1), 1.0))
    params = dict(
        objective="binary",
        n_estimators=6000,
        learning_rate=0.015,
        num_leaves=96,
        max_depth=-1,
        min_child_samples=80,
        subsample=0.88,
        colsample_bytree=0.92,
        reg_alpha=0.05,
        reg_lambda=0.25,
        scale_pos_weight=scale_pos_weight,
        random_state=random_state,
        n_jobs=-1,
        device_type="gpu",
        verbosity=-1,
    )
    model = LGBMClassifier(**params)
    try:
        model.fit(
            x_train,
            y_train,
            eval_set=[(x_val, y_val)],
            eval_metric="binary_logloss",
            callbacks=[early_stopping(250), log_evaluation(100)],
        )
        model._trendyol_device_type = "gpu"
    except Exception as exc:
        print(f"LightGBM GPU failed, falling back to CPU: {type(exc).__name__}: {exc}", flush=True)
        params["device_type"] = "cpu"
        model = LGBMClassifier(**params)
        model.fit(
            x_train,
            y_train,
            eval_set=[(x_val, y_val)],
            eval_metric="binary_logloss",
            callbacks=[early_stopping(250), log_evaluation(100)],
        )
        model._trendyol_device_type = "cpu"
    return model


def fit_catboost(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    random_state: int,
) -> Any:
    from catboost import CatBoostClassifier, Pool

    params = dict(
        loss_function="Logloss",
        eval_metric="F1",
        iterations=5000,
        learning_rate=0.025,
        depth=8,
        l2_leaf_reg=6.0,
        random_seed=random_state,
        auto_class_weights="Balanced",
        verbose=200,
        allow_writing_files=False,
        task_type="GPU",
        devices="0",
    )
    train_pool = Pool(x_train, y_train)
    val_pool = Pool(x_val, y_val)
    model = CatBoostClassifier(**params)
    try:
        model.fit(train_pool, eval_set=val_pool, use_best_model=True)
        model._trendyol_device_type = "gpu"
    except Exception as exc:
        print(f"CatBoost GPU failed, falling back to CPU: {type(exc).__name__}: {exc}", flush=True)
        params.pop("task_type", None)
        params.pop("devices", None)
        model = CatBoostClassifier(**params)
        model.fit(train_pool, eval_set=val_pool, use_best_model=True)
        model._trendyol_device_type = "cpu"
    return model


def evaluate_scores(y_true: np.ndarray, scores: dict[str, np.ndarray]) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for name, values in scores.items():
        threshold, macro_f1 = best_macro_f1_threshold(y_true, values)
        pred = (values >= threshold).astype("int8")
        report[name] = {
            "best_threshold": float(threshold),
            "best_macro_f1": float(macro_f1),
            "positive_rate": float(pred.mean()),
            "score_mean": float(np.mean(values)),
            "score_p50": float(np.quantile(values, 0.50)),
            "score_p90": float(np.quantile(values, 0.90)),
            "binary_f1": float(f1_score(y_true, pred)),
        }
    return report


def train_validation_models(
    features: pd.DataFrame,
    artifact_dir: Path,
    model_names: list[str],
    validation_terms: set[str],
    random_state: int,
) -> tuple[list[tuple[str, str, Any]], dict[str, Any], float]:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    cols = feature_columns(features)
    is_val = features["term_id"].astype(str).isin(validation_terms).to_numpy()
    train_frame = features.loc[~is_val].reset_index(drop=True)
    val_frame = features.loc[is_val].reset_index(drop=True)
    if val_frame.empty or train_frame.empty:
        raise RuntimeError("Retrieval ranker validation split is empty.")
    x_train = train_frame[cols]
    y_train = train_frame["label"].astype(int).to_numpy()
    x_val = val_frame[cols]
    y_val = val_frame["label"].astype(int).to_numpy()
    print(
        f"Ranker validation fit rows={len(train_frame):,}, val_rows={len(val_frame):,}, "
        f"val_positive_rate={y_val.mean():.6f}, GPU={gpu_name()}",
        flush=True,
    )
    fitted: list[tuple[str, str, Any]] = []
    val_scores: dict[str, np.ndarray] = {}
    if "lightgbm" in model_names:
        model = fit_lightgbm(x_train, y_train, x_val, y_val, random_state)
        joblib.dump(model, artifact_dir / "lightgbm_ranker.joblib")
        fitted.append(("lightgbm", "lightgbm", model))
        val_scores["lightgbm"] = predict_proba_positive(model, x_val, "lightgbm")
        print(f"LightGBM ranker complete on {getattr(model, '_trendyol_device_type', 'unknown')}", flush=True)
    if "catboost" in model_names:
        model = fit_catboost(x_train, y_train, x_val, y_val, random_state)
        model.save_model(artifact_dir / "catboost_ranker.cbm")
        fitted.append(("catboost", "catboost", model))
        val_scores["catboost"] = predict_proba_positive(model, x_val, "catboost")
        print(f"CatBoost ranker complete on {getattr(model, '_trendyol_device_type', 'unknown')}", flush=True)
    if not val_scores:
        raise RuntimeError("No ranker models were trained.")
    val_scores["ensemble"] = np.mean(np.vstack(list(val_scores.values())), axis=0).astype("float32")
    report = {
        "feature_columns": cols,
        "train_rows": int(len(train_frame)),
        "validation_rows": int(len(val_frame)),
        "train_positive_rate": float(y_train.mean()),
        "validation_positive_rate": float(y_val.mean()),
        "models": evaluate_scores(y_val, val_scores),
    }
    threshold = float(report["models"]["ensemble"]["best_threshold"])
    score_frame = val_frame[["id", "term_id", "item_id", "label"]].copy()
    for name, score in val_scores.items():
        score_frame[f"score_{name}"] = score.astype("float32")
    score_frame.to_parquet(artifact_dir / "validation_scores.parquet", index=False)
    return fitted, report, threshold


def train_final_models(
    features: pd.DataFrame,
    artifact_dir: Path,
    model_names: list[str],
    random_state: int,
) -> list[tuple[str, str, Any]]:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    cols = feature_columns(features)
    y = features["label"].astype(int).to_numpy()
    x = features[cols]
    rng = np.random.default_rng(random_state)
    val_indices = rng.choice(np.arange(len(features)), size=max(1, int(len(features) * 0.08)), replace=False)
    train_mask = np.ones(len(features), dtype=bool)
    train_mask[val_indices] = False
    fitted: list[tuple[str, str, Any]] = []
    if "lightgbm" in model_names:
        model = fit_lightgbm(x.loc[train_mask], y[train_mask], x.loc[~train_mask], y[~train_mask], random_state)
        joblib.dump(model, artifact_dir / "lightgbm_ranker.joblib")
        fitted.append(("lightgbm", "lightgbm", model))
    if "catboost" in model_names:
        model = fit_catboost(x.loc[train_mask], y[train_mask], x.loc[~train_mask], y[~train_mask], random_state)
        model.save_model(artifact_dir / "catboost_ranker.cbm")
        fitted.append(("catboost", "catboost", model))
    return fitted


def predict_test_scores(
    test_features_path: Path,
    fitted: list[tuple[str, str, Any]],
    score_path: Path,
    batch_size: int,
) -> pd.DataFrame:
    writer = StreamingParquetWriter(score_path)
    all_parts: list[pd.DataFrame] = []
    for chunk_no, frame in enumerate(parquet_batches(test_features_path, batch_size=batch_size), start=1):
        cols = feature_columns(frame)
        x = frame[cols]
        scores: dict[str, np.ndarray] = {}
        for name, model_type, model in fitted:
            scores[name] = predict_proba_positive(model, x, model_type)
        ensemble = np.mean(np.vstack(list(scores.values())), axis=0).astype("float32")
        out = frame[["id", "term_id", "item_id"]].copy()
        out["score"] = ensemble
        for name, score in scores.items():
            out[f"score_{name}"] = score.astype("float32")
        writer.write_frame(out)
        all_parts.append(out[["id", "score"]].copy())
        if chunk_no % 5 == 0:
            print(f"Ranker inference chunks={chunk_no:,}, rows={writer.rows:,}", flush=True)
    writer.close()
    return pd.concat(all_parts, ignore_index=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train retrieval-candidate-aware ranker.")
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument(
        "--train-candidates",
        type=Path,
        default=PROCESSED_DIR / "retrieval_candidates_top100" / "train_retrieval_candidates.parquet",
    )
    parser.add_argument(
        "--test-retrieval-features",
        type=Path,
        default=PROCESSED_DIR / "retrieval_candidates_top100" / "test_pair_retrieval_features.parquet",
    )
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR / "retrieval_ranker_v1")
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR / "retrieval_ranker_v1")
    parser.add_argument("--output", type=Path, default=SUBMISSIONS_DIR / "submission_retrieval_ranker_v1.csv")
    parser.add_argument("--validation-terms-from", type=Path, default=PROCESSED_DIR / "validation" / "test_like_val.parquet")
    parser.add_argument("--models", default="lightgbm")
    parser.add_argument("--feature-batch-size", type=int, default=200_000)
    parser.add_argument("--predict-batch-size", type=int, default=300_000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    parser.add_argument("--rebuild-train-features", action="store_true")
    parser.add_argument("--rebuild-test-features", action="store_true")
    parser.add_argument("--include-missed-positives", action="store_true")
    parser.add_argument("--skip-final", action="store_true")
    parser.add_argument("--refit-full", action="store_true")
    args = parser.parse_args()

    started = time.time()
    model_names = [part.strip() for part in args.models.split(",") if part.strip()]
    tables = read_raw_tables(args.data_dir)
    args.processed_dir.mkdir(parents=True, exist_ok=True)
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    train_feature_path = args.processed_dir / "train_features.parquet"
    test_feature_path = args.processed_dir / "test_features.parquet"

    manifest: dict[str, Any] = {
        "train_candidates": relpath(args.train_candidates),
        "test_retrieval_features": relpath(args.test_retrieval_features),
        "models": model_names,
        "gpu": gpu_name(),
    }
    if args.rebuild_train_features or not train_feature_path.exists():
        manifest["train_feature_cache"] = write_feature_cache(
            input_path=args.train_candidates,
            output_path=train_feature_path,
            tables=tables,
            score_col="retrieval_score",
            rank_col="retrieval_rank",
            batch_size=args.feature_batch_size,
            include_label=True,
            include_missed_positives=args.include_missed_positives,
        )
    else:
        manifest["train_feature_cache"] = {"path": relpath(train_feature_path), "reused": True}

    features = load_feature_frame(train_feature_path)
    validation_terms = validation_terms_from_file(
        args.validation_terms_from,
        features["term_id"],
        args.validation_fraction,
        args.random_state,
    )
    _, validation_report, threshold = train_validation_models(
        features=features,
        artifact_dir=args.artifacts_dir / "validation_model",
        model_names=model_names,
        validation_terms=validation_terms,
        random_state=args.random_state,
    )
    manifest["validation_terms_count"] = int(len(validation_terms))
    manifest["validation_report"] = validation_report
    manifest["chosen_threshold"] = float(threshold)

    if args.skip_final:
        manifest["final_skipped"] = True
        manifest["elapsed_seconds"] = float(time.time() - started)
        manifest_path = args.artifacts_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Ranker final skipped. Manifest={manifest_path}", flush=True)
        return 0

    if args.rebuild_test_features or not test_feature_path.exists():
        manifest["test_feature_cache"] = build_test_feature_cache(
            retrieval_features_path=args.test_retrieval_features,
            output_path=test_feature_path,
            data_dir=args.data_dir,
            tables=tables,
            batch_size=args.feature_batch_size,
        )
    else:
        manifest["test_feature_cache"] = {"path": relpath(test_feature_path), "reused": True}

    if args.refit_full:
        fitted = train_final_models(
            features=features,
            artifact_dir=args.artifacts_dir / "final_model",
            model_names=model_names,
            random_state=args.random_state,
        )
        manifest["final_training"] = "refit_full_with_internal_early_stopping_split"
    else:
        fitted = []
        for name in model_names:
            if name == "lightgbm":
                model = joblib.load(args.artifacts_dir / "validation_model" / "lightgbm_ranker.joblib")
                fitted.append(("lightgbm", "lightgbm", model))
            elif name == "catboost":
                from catboost import CatBoostClassifier

                model = CatBoostClassifier()
                model.load_model(args.artifacts_dir / "validation_model" / "catboost_ranker.cbm")
                fitted.append(("catboost", "catboost", model))
        manifest["final_training"] = "validation_model_used_for_test"

    score_path = args.processed_dir / "test_scores.parquet"
    scored = predict_test_scores(
        test_features_path=test_feature_path,
        fitted=fitted,
        score_path=score_path,
        batch_size=args.predict_batch_size,
    )
    submission = scored[["id"]].copy()
    submission["prediction"] = (scored["score"] >= threshold).astype("int8")
    output = write_submission_checked(submission, tables.sample_submission, args.output)
    manifest.update(
        {
            "score_path": relpath(score_path),
            "submission_path": relpath(output),
            "submission_rows": int(len(submission)),
            "submission_positive_rate": float(submission["prediction"].mean()),
            "elapsed_seconds": float(time.time() - started),
        }
    )
    manifest_path = args.artifacts_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Ranker submission written: {output}", flush=True)
    print(
        f"positive_rate={manifest['submission_positive_rate']:.6f}, threshold={threshold:.3f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
