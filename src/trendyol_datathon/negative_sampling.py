from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import add_text_columns


@dataclass(frozen=True)
class NegativeSamplingConfig:
    random_per_positive: int = 1
    same_category_per_positive: int = 1
    sibling_category_per_positive: int = 1
    tfidf_per_term: int = 2
    attribute_conflict_per_positive: int = 1
    random_state: int = 42
    tfidf_batch_size: int = 512
    tfidf_search_multiplier: int = 20


def _category_parent(category: object) -> str:
    parts = [p.strip() for p in str(category or "").split("/") if p.strip()]
    if len(parts) <= 1:
        return parts[0] if parts else ""
    return "/".join(parts[:-1])


def _append_negative(
    records: list[dict[str, object]],
    seen: set[tuple[str, str]],
    positive_lookup: dict[str, set[str]],
    term_id: str,
    item_id: str,
    strategy: str,
) -> bool:
    key = (term_id, item_id)
    if item_id in positive_lookup.get(term_id, set()) or key in seen:
        return False
    seen.add(key)
    records.append(
        {
            "id": f"NEG_{strategy}_{len(records)}",
            "term_id": term_id,
            "item_id": item_id,
            "label": 0,
            "negative_strategy": strategy,
        }
    )
    return True


def _sample_from_pool(
    pool: np.ndarray,
    rng: np.random.Generator,
    positive_items: set[str],
    count: int,
) -> list[str]:
    if len(pool) == 0 or count <= 0:
        return []
    picked: list[str] = []
    attempts = 0
    max_attempts = max(50, count * 50)
    while len(picked) < count and attempts < max_attempts:
        candidate = str(pool[int(rng.integers(0, len(pool)))])
        attempts += 1
        if candidate in positive_items or candidate in picked:
            continue
        picked.append(candidate)
    return picked


def _build_group_arrays(items: pd.DataFrame, key: str) -> dict[str, np.ndarray]:
    return {
        str(group_key): group["item_id"].astype(str).to_numpy()
        for group_key, group in items.groupby(key, dropna=False)
    }


def generate_negative_pairs(
    positive_pairs: pd.DataFrame,
    items: pd.DataFrame,
    terms: pd.DataFrame,
    config: NegativeSamplingConfig = NegativeSamplingConfig(),
) -> pd.DataFrame:
    """Generate synthetic negatives without colliding with known positives."""

    required_positive_cols = {"term_id", "item_id"}
    missing = required_positive_cols - set(positive_pairs.columns)
    if missing:
        raise ValueError(f"positive_pairs missing columns: {sorted(missing)}")

    rng = np.random.default_rng(config.random_state)
    items = add_text_columns(items)
    items = items.copy()
    items["category_parent"] = items["category"].map(_category_parent)
    items_by_id = items.set_index("item_id", drop=False)
    all_items = items["item_id"].astype(str).to_numpy()
    by_category = _build_group_arrays(items, "category")
    by_parent = _build_group_arrays(items, "category_parent")
    category_indices = {
        str(group_key): group.index.to_numpy()
        for group_key, group in items.groupby("category", dropna=False)
    }
    item_ids_array = items["item_id"].astype(str).to_numpy()
    gender_array = items["gender"].astype(str).to_numpy()
    age_array = items["age_group"].astype(str).to_numpy()
    conflict_cache: dict[tuple[str, str, str], np.ndarray] = {}

    positive_lookup = (
        positive_pairs.groupby("term_id")["item_id"].apply(lambda s: set(s.astype(str))).to_dict()
    )
    seen: set[tuple[str, str]] = set()
    records: list[dict[str, object]] = []

    for row in positive_pairs[["term_id", "item_id"]].itertuples(index=False):
        term_id = str(row.term_id)
        pos_item_id = str(row.item_id)
        positives_for_term = positive_lookup.get(term_id, set())
        if pos_item_id not in items_by_id.index:
            continue
        pos_item = items_by_id.loc[pos_item_id]

        for item_id in _sample_from_pool(
            all_items,
            rng,
            positives_for_term,
            config.random_per_positive,
        ):
            _append_negative(records, seen, positive_lookup, term_id, item_id, "random")

        same_pool = by_category.get(str(pos_item.get("category", "")), np.array([], dtype=str))
        for item_id in _sample_from_pool(
            same_pool,
            rng,
            positives_for_term,
            config.same_category_per_positive,
        ):
            _append_negative(records, seen, positive_lookup, term_id, item_id, "same_category")

        sibling_pool = by_parent.get(str(pos_item.get("category_parent", "")), np.array([], dtype=str))
        for item_id in _sample_from_pool(
            sibling_pool,
            rng,
            positives_for_term,
            config.sibling_category_per_positive,
        ):
            _append_negative(records, seen, positive_lookup, term_id, item_id, "sibling_category")

        conflict_pool = _attribute_conflict_pool(
            pos_item,
            category_indices,
            item_ids_array,
            gender_array,
            age_array,
            conflict_cache,
        )
        for item_id in _sample_from_pool(
            conflict_pool,
            rng,
            positives_for_term,
            config.attribute_conflict_per_positive,
        ):
            _append_negative(records, seen, positive_lookup, term_id, item_id, "attribute_conflict")

    if config.tfidf_per_term > 0:
        _add_tfidf_hard_negatives(
            records=records,
            seen=seen,
            positive_lookup=positive_lookup,
            positive_pairs=positive_pairs,
            terms=terms,
            items=items,
            config=config,
        )

    negatives = pd.DataFrame.from_records(records)
    if negatives.empty:
        return pd.DataFrame(columns=["id", "term_id", "item_id", "label", "negative_strategy"])
    duplicates = negatives.duplicated(["term_id", "item_id"]).sum()
    if duplicates:
        negatives = negatives.drop_duplicates(["term_id", "item_id"], keep="first")
    return negatives.reset_index(drop=True)


def _attribute_conflict_pool(
    pos_item: pd.Series,
    category_indices: dict[str, np.ndarray],
    item_ids: np.ndarray,
    gender_values: np.ndarray,
    age_values: np.ndarray,
    cache: dict[tuple[str, str, str], np.ndarray],
) -> np.ndarray:
    category = str(pos_item.get("category", ""))
    gender = str(pos_item.get("gender", "unknown"))
    age_group = str(pos_item.get("age_group", "unknown"))
    key = (category, gender, age_group)
    if key in cache:
        return cache[key]
    indices = category_indices.get(category)
    if indices is None or len(indices) == 0:
        cache[key] = np.array([], dtype=str)
        return cache[key]
    if gender and gender != "unknown":
        local_mask = ~np.isin(gender_values[indices], [gender, "unknown", ""])
    elif age_group and age_group != "unknown":
        local_mask = ~np.isin(age_values[indices], [age_group, "unknown", ""])
    else:
        cache[key] = np.array([], dtype=str)
        return cache[key]
    cache[key] = item_ids[indices[local_mask]]
    return cache[key]


def _add_tfidf_hard_negatives(
    records: list[dict[str, object]],
    seen: set[tuple[str, str]],
    positive_lookup: dict[str, set[str]],
    positive_pairs: pd.DataFrame,
    terms: pd.DataFrame,
    items: pd.DataFrame,
    config: NegativeSamplingConfig,
) -> None:
    term_ids = positive_pairs["term_id"].astype(str).drop_duplicates()
    term_frame = terms[terms["term_id"].astype(str).isin(term_ids)].copy()
    if term_frame.empty:
        return

    vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_features=500_000,
        token_pattern=r"(?u)\b\w\w+\b",
        dtype=np.float32,
    )
    item_texts = items["product_text"].fillna("").astype(str)
    try:
        item_matrix = vectorizer.fit_transform(item_texts)
    except ValueError as exc:
        message = str(exc).lower()
        if "empty vocabulary" not in message and "after pruning" not in message:
            raise
        vectorizer.set_params(min_df=1)
        item_matrix = vectorizer.fit_transform(item_texts)
    item_ids = items["item_id"].astype(str).to_numpy()
    search_k = max(config.tfidf_per_term * config.tfidf_search_multiplier, config.tfidf_per_term)

    queries = term_frame["query"].fillna("").astype(str).to_numpy()
    query_term_ids = term_frame["term_id"].astype(str).to_numpy()

    for start in range(0, len(term_frame), config.tfidf_batch_size):
        stop = min(start + config.tfidf_batch_size, len(term_frame))
        query_matrix = vectorizer.transform(queries[start:stop])
        similarities = query_matrix @ item_matrix.T
        for local_idx, term_id in enumerate(query_term_ids[start:stop]):
            row = similarities.getrow(local_idx)
            if row.nnz == 0:
                continue
            order = np.argsort(row.data)[::-1][:search_k]
            candidates = item_ids[row.indices[order]]
            added = 0
            for item_id in candidates:
                if _append_negative(
                    records,
                    seen,
                    positive_lookup,
                    str(term_id),
                    str(item_id),
                    "tfidf_hard",
                ):
                    added += 1
                if added >= config.tfidf_per_term:
                    break


def save_negatives(negatives: pd.DataFrame, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    negatives.to_parquet(path, index=False)
    return path
