from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .data import add_text_columns
from .text import tokenize


def category_parent(category: object) -> str:
    parts = [part.strip() for part in str(category or "").split("/") if part.strip()]
    if len(parts) <= 1:
        return parts[0] if parts else ""
    return "/".join(parts[:-1])


@dataclass(frozen=True)
class HardNegativeConfig:
    negatives_per_positive: int = 4
    lexical_share: float = 0.60
    same_category_share: float = 0.18
    sibling_category_share: float = 0.12
    attribute_conflict_share: float = 0.05
    random_share: float = 0.05
    random_state: int = 42
    max_items_per_token: int = 30_000
    lexical_candidates_per_negative: int = 6


@dataclass
class NegativeSamplingReport:
    positives: int
    negatives: int
    negative_type_counts: dict[str, int]
    false_negative_risk_filtered: int
    duplicate_filtered: int
    known_positive_filtered: int
    config: dict[str, Any]


class HardNegativeSampler:
    def __init__(
        self,
        items: pd.DataFrame,
        terms: pd.DataFrame,
        positive_pairs: pd.DataFrame,
        config: HardNegativeConfig,
    ) -> None:
        self.config = config
        self.rng = np.random.default_rng(config.random_state)
        self.items = add_text_columns(items).copy()
        self.terms = terms.copy()
        self.items["item_id"] = self.items["item_id"].astype(str)
        self.items["category_parent"] = self.items["category"].map(category_parent)
        self.items_by_id = self.items.set_index("item_id", drop=False)
        self.all_item_ids = self.items["item_id"].astype(str).to_numpy()
        self.by_category = self._build_group_arrays("category")
        self.by_parent = self._build_group_arrays("category_parent")
        self.term_query = self.terms.set_index("term_id")["query"].astype(str).to_dict()
        self.positive_lookup = (
            positive_pairs.groupby("term_id")["item_id"].apply(lambda s: set(s.astype(str))).to_dict()
        )
        self.term_positive_item_ids = {
            str(term_id): list(item_ids)
            for term_id, item_ids in self.positive_lookup.items()
        }
        positive_joined = positive_pairs[["term_id", "item_id"]].merge(
            self.items[["item_id", "category", "brand", "gender", "age_group"]],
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
        self.product_tokens, self.token_to_items = self._build_text_indexes()
        self.false_negative_risk_filtered = 0
        self.duplicate_filtered = 0
        self.known_positive_filtered = 0

    def _build_group_arrays(self, column: str) -> dict[str, np.ndarray]:
        return {
            str(group_key): group["item_id"].astype(str).to_numpy()
            for group_key, group in self.items.groupby(column, dropna=False)
        }

    def _build_text_indexes(self) -> tuple[dict[str, set[str]], dict[str, list[str]]]:
        query_vocab: set[str] = set()
        for query in self.term_query.values():
            query_vocab.update(tokenize(query))
        token_to_items: dict[str, list[str]] = {token: [] for token in query_vocab}
        product_tokens: dict[str, set[str]] = {}
        for row in self.items[["item_id", "product_text"]].itertuples(index=False):
            item_id = str(row.item_id)
            item_tokens = tokenize(row.product_text)
            product_tokens[item_id] = item_tokens
            for token in item_tokens & query_vocab:
                bucket = token_to_items[token]
                if len(bucket) < self.config.max_items_per_token:
                    bucket.append(item_id)
        return product_tokens, token_to_items

    def _sample_pool(self, pool: np.ndarray | list[str], count: int) -> list[str]:
        if count <= 0 or len(pool) == 0:
            return []
        pool_array = np.asarray(pool, dtype=str)
        draw_count = min(max(count * 5, count), max(len(pool_array), count))
        replace = len(pool_array) < draw_count
        return [str(value) for value in self.rng.choice(pool_array, size=draw_count, replace=replace)]

    def _positive_seed_items(self, term_id: str) -> list[pd.Series]:
        seeds = []
        for item_id in self.term_positive_item_ids.get(term_id, []):
            if item_id in self.items_by_id.index:
                seeds.append(self.items_by_id.loc[item_id])
        return seeds

    def _lexical_candidates(self, term_id: str, target: int) -> list[str]:
        query_tokens = tokenize(self.term_query.get(term_id, ""))
        candidates: list[str] = []
        for token in query_tokens:
            bucket = self.token_to_items.get(token, [])
            if not bucket:
                continue
            candidates.extend(
                self._sample_pool(
                    bucket,
                    max(target * self.config.lexical_candidates_per_negative, 24),
                )
            )
        if not candidates:
            return []
        unique_candidates = list(dict.fromkeys(candidates))
        scored: list[tuple[int, str]] = []
        for item_id in unique_candidates:
            overlap = len(query_tokens & self.product_tokens.get(item_id, set()))
            if overlap > 0:
                scored.append((overlap, item_id))
        scored.sort(key=lambda value: value[0], reverse=True)
        return [item_id for _, item_id in scored]

    def _attribute_conflict_candidates(self, term_id: str, target: int) -> list[str]:
        if target <= 0:
            return []
        query_tokens = tokenize(self.term_query.get(term_id, ""))
        gender_female = {"kadın", "kadin", "bayan"}
        gender_male = {"erkek", "bay"}
        child = {"çocuk", "cocuk", "bebek", "kız", "kiz", "oğlan", "oglan"}
        want_female = bool(query_tokens & gender_female)
        want_male = bool(query_tokens & gender_male)
        want_child = bool(query_tokens & child)
        seeds = self._positive_seed_items(term_id)
        pools: list[str] = []
        for seed in seeds:
            category = str(seed.get("category", ""))
            category_pool = self.by_category.get(category, np.array([], dtype=str))
            if len(category_pool) == 0:
                continue
            sampled_ids = [
                item_id
                for item_id in self._sample_pool(category_pool, target * 6)
                if item_id in self.items_by_id.index
            ]
            if not sampled_ids:
                continue
            candidate_frame = self.items_by_id.loc[sampled_ids]
            if want_female:
                pools.extend(candidate_frame[candidate_frame["gender"].astype(str).str.contains("erkek", case=False)]["item_id"].tolist())
            if want_male:
                pools.extend(candidate_frame[candidate_frame["gender"].astype(str).str.contains("kad", case=False)]["item_id"].tolist())
            if want_child:
                pools.extend(candidate_frame[candidate_frame["age_group"].astype(str).str.contains("yetişkin|yetiskin", case=False, regex=True)]["item_id"].tolist())
        return list(dict.fromkeys(pools))

    def _is_false_negative_risk(self, term_id: str, item_id: str) -> bool:
        query_tokens = tokenize(self.term_query.get(term_id, ""))
        if not query_tokens:
            return False
        item_tokens = self.product_tokens.get(item_id, set())
        coverage = len(query_tokens & item_tokens) / len(query_tokens)
        if coverage < 1.0 or item_id not in self.items_by_id.index:
            return False
        item = self.items_by_id.loc[item_id]
        category_match = str(item.get("category", "")) in self.positive_categories.get(term_id, set())
        brand_match = str(item.get("brand", "")) in self.positive_brands.get(term_id, set())
        return bool(category_match or brand_match)

    def _add_candidate(
        self,
        records: list[dict[str, object]],
        seen: set[tuple[str, str]],
        term_id: str,
        item_id: str,
        negative_type: str,
    ) -> bool:
        key = (term_id, item_id)
        if key in seen:
            self.duplicate_filtered += 1
            return False
        if item_id in self.positive_lookup.get(term_id, set()):
            self.known_positive_filtered += 1
            return False
        if self._is_false_negative_risk(term_id, item_id):
            self.false_negative_risk_filtered += 1
            return False
        seen.add(key)
        records.append(
            {
                "id": f"NEG2_{negative_type}_{len(records)}",
                "term_id": term_id,
                "item_id": item_id,
                "label": 0,
                "negative_type": negative_type,
            }
        )
        return True

    def sample_for_term(self, term_id: str, positive_count: int) -> list[dict[str, object]]:
        total_target = max(int(positive_count) * self.config.negatives_per_positive, 1)
        targets = self._strategy_targets(total_target)
        records: list[dict[str, object]] = []
        seen: set[tuple[str, str]] = set()
        counts = {key: 0 for key in targets}

        lexical = self._lexical_candidates(term_id, targets["lexical_hard"])
        for item_id in lexical:
            if self._add_candidate(records, seen, term_id, item_id, "lexical_hard"):
                counts["lexical_hard"] += 1
            if counts["lexical_hard"] >= targets["lexical_hard"]:
                break

        seeds = self._positive_seed_items(term_id)
        for seed in seeds:
            category = str(seed.get("category", ""))
            parent = str(seed.get("category_parent", ""))
            for item_id in self._sample_pool(self.by_category.get(category, []), targets["same_category"]):
                if self._add_candidate(records, seen, term_id, item_id, "same_category"):
                    counts["same_category"] += 1
                if counts["same_category"] >= targets["same_category"]:
                    break
            for item_id in self._sample_pool(self.by_parent.get(parent, []), targets["sibling_category"]):
                if self._add_candidate(records, seen, term_id, item_id, "sibling_category"):
                    counts["sibling_category"] += 1
                if counts["sibling_category"] >= targets["sibling_category"]:
                    break

        for item_id in self._attribute_conflict_candidates(term_id, targets["attribute_conflict"]):
            if self._add_candidate(records, seen, term_id, item_id, "attribute_conflict"):
                counts["attribute_conflict"] += 1
            if counts["attribute_conflict"] >= targets["attribute_conflict"]:
                break

        while len(records) < total_target:
            added_this_round = False
            for item_id in self._sample_pool(self.all_item_ids, total_target - len(records)):
                added = self._add_candidate(records, seen, term_id, item_id, "random_backfill")
                added_this_round = added_this_round or added
                if len(records) >= total_target:
                    break
            if not added_this_round:
                break
        return records

    def _strategy_targets(self, total_target: int) -> dict[str, int]:
        raw = {
            "lexical_hard": total_target * self.config.lexical_share,
            "same_category": total_target * self.config.same_category_share,
            "sibling_category": total_target * self.config.sibling_category_share,
            "attribute_conflict": total_target * self.config.attribute_conflict_share,
            "random_backfill": total_target * self.config.random_share,
        }
        targets = {key: int(np.floor(value)) for key, value in raw.items()}
        remainder = total_target - sum(targets.values())
        order = sorted(raw, key=lambda key: raw[key] - targets[key], reverse=True)
        for key in order[:remainder]:
            targets[key] += 1
        return targets

    def generate(self, positive_pairs: pd.DataFrame) -> tuple[pd.DataFrame, NegativeSamplingReport]:
        records: list[dict[str, object]] = []
        term_counts = positive_pairs.groupby("term_id").size().to_dict()
        for idx, (term_id, count) in enumerate(term_counts.items(), start=1):
            records.extend(self.sample_for_term(str(term_id), int(count)))
            if idx % 1000 == 0:
                print(f"Generated hard negatives for terms={idx:,}", flush=True)
        negatives = pd.DataFrame.from_records(records)
        if negatives.empty:
            negatives = pd.DataFrame(columns=["id", "term_id", "item_id", "label", "negative_type"])
        duplicates = int(negatives.duplicated(["term_id", "item_id"]).sum())
        if duplicates:
            negatives = negatives.drop_duplicates(["term_id", "item_id"], keep="first")
        counts = negatives["negative_type"].value_counts().to_dict() if not negatives.empty else {}
        report = NegativeSamplingReport(
            positives=int(len(positive_pairs)),
            negatives=int(len(negatives)),
            negative_type_counts={str(key): int(value) for key, value in counts.items()},
            false_negative_risk_filtered=int(self.false_negative_risk_filtered),
            duplicate_filtered=int(self.duplicate_filtered),
            known_positive_filtered=int(self.known_positive_filtered),
            config=asdict(self.config),
        )
        return negatives.reset_index(drop=True), report


def save_negative_report(report: NegativeSamplingReport, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(report), indent=2, ensure_ascii=False), encoding="utf-8")
    return path
