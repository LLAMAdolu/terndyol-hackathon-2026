from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from .text import normalize_text, tokenize


NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
UNIT_RE = re.compile(r"\b(?:cm|mm|m|kg|gr|g|lt|l|ml|gb|tb|mah|w|v|numara|beden)\b", re.IGNORECASE)


def _safe_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series([""] * len(df), index=df.index)
    return df[column].fillna("").astype(str)


def _category_parts(value: object) -> list[str]:
    return [part.strip() for part in str(value or "").split("/") if part.strip()]


def _numbers(value: object) -> set[str]:
    normalized = normalize_text(value)
    return {match.group(0).replace(",", ".") for match in NUMBER_RE.finditer(normalized)}


def _units(value: object) -> set[str]:
    return {match.group(0).lower() for match in UNIT_RE.finditer(str(value or ""))}


def _contains_normalized(haystack: object, needle: object) -> float:
    normalized_haystack = normalize_text(haystack)
    normalized_needle = normalize_text(needle).strip()
    if not normalized_haystack or not normalized_needle:
        return 0.0
    return float(normalized_needle in normalized_haystack)


def _ratio(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator else 0.0


@dataclass
class AdvancedFeatureConfig:
    word_max_features: int = 500_000
    char_max_features: int = 700_000
    min_df: int = 2


class AdvancedPairFeatureBuilder:
    def __init__(self, config: AdvancedFeatureConfig | None = None) -> None:
        self.config = config or AdvancedFeatureConfig()
        self.word_vectorizer: TfidfVectorizer | None = None
        self.char_vectorizer: TfidfVectorizer | None = None
        self.feature_columns: list[str] | None = None

    def fit(self, df: pd.DataFrame) -> "AdvancedPairFeatureBuilder":
        corpus = pd.concat(
            [
                _safe_series(df, "query"),
                _safe_series(df, "title"),
                _safe_series(df, "category"),
                _safe_series(df, "brand"),
                _safe_series(df, "attributes"),
                _safe_series(df, "product_text"),
            ],
            ignore_index=True,
        )
        self.word_vectorizer = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 3),
            min_df=self.config.min_df,
            max_features=self.config.word_max_features,
            token_pattern=r"(?u)\b\w\w+\b",
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 6),
            min_df=self.config.min_df,
            max_features=self.config.char_max_features,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        self._fit_vectorizer(self.word_vectorizer, corpus)
        self._fit_vectorizer(self.char_vectorizer, corpus)
        preview = self.transform_frame(df.head(min(len(df), 1000)))
        self.feature_columns = list(preview.columns)
        return self

    @staticmethod
    def _fit_vectorizer(vectorizer: TfidfVectorizer, corpus: pd.Series) -> None:
        try:
            vectorizer.fit(corpus)
        except ValueError as exc:
            message = str(exc).lower()
            if "empty vocabulary" not in message and "after pruning" not in message:
                raise
            vectorizer.set_params(min_df=1)
            vectorizer.fit(corpus)

    def _require_fit(self) -> None:
        if self.word_vectorizer is None or self.char_vectorizer is None or self.feature_columns is None:
            raise RuntimeError("AdvancedPairFeatureBuilder is not fitted.")

    def transform_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.word_vectorizer is None or self.char_vectorizer is None:
            raise RuntimeError("AdvancedPairFeatureBuilder vectorizers are not fitted.")
        base = make_advanced_numeric_features(df)
        for field in ["title", "category", "brand", "attributes", "product_text"]:
            base[f"word_cosine_{field}"] = self._tfidf_cosine(
                self.word_vectorizer,
                _safe_series(df, "query"),
                _safe_series(df, field),
            )
            base[f"char_cosine_{field}"] = self._tfidf_cosine(
                self.char_vectorizer,
                _safe_series(df, "query"),
                _safe_series(df, field),
            )
        if self.feature_columns is not None:
            missing = [column for column in self.feature_columns if column not in base.columns]
            if missing:
                raise RuntimeError(f"Missing feature columns during transform: {missing}")
            base = base[self.feature_columns]
        return base.astype("float32")

    def transform_matrix(self, df: pd.DataFrame) -> np.ndarray:
        return self.transform_frame(df).to_numpy(dtype=np.float32)

    @staticmethod
    def _tfidf_cosine(
        vectorizer: TfidfVectorizer,
        left: pd.Series,
        right: pd.Series,
    ) -> np.ndarray:
        left_matrix = vectorizer.transform(left)
        right_matrix = vectorizer.transform(right)
        return np.asarray(left_matrix.multiply(right_matrix).sum(axis=1)).ravel().astype("float32")

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: Path) -> "AdvancedPairFeatureBuilder":
        return joblib.load(path)

    def save_config(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": asdict(self.config),
            "feature_columns": self.feature_columns,
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return path


def make_advanced_numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    rows: dict[str, np.ndarray] = {
        "query_char_len": np.zeros(n, dtype=np.float32),
        "title_char_len": np.zeros(n, dtype=np.float32),
        "product_char_len": np.zeros(n, dtype=np.float32),
        "query_token_len": np.zeros(n, dtype=np.float32),
        "title_token_len": np.zeros(n, dtype=np.float32),
        "product_token_len": np.zeros(n, dtype=np.float32),
        "category_token_len": np.zeros(n, dtype=np.float32),
        "attributes_token_len": np.zeros(n, dtype=np.float32),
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
        "title_in_query": np.zeros(n, dtype=np.float32),
        "brand_in_query": np.zeros(n, dtype=np.float32),
        "query_contains_any_number": np.zeros(n, dtype=np.float32),
        "product_contains_any_number": np.zeros(n, dtype=np.float32),
        "number_overlap": np.zeros(n, dtype=np.float32),
        "number_conflict": np.zeros(n, dtype=np.float32),
        "unit_overlap": np.zeros(n, dtype=np.float32),
        "category_depth": np.zeros(n, dtype=np.float32),
        "category_l1_overlap": np.zeros(n, dtype=np.float32),
        "category_leaf_overlap": np.zeros(n, dtype=np.float32),
        "gender_match": np.zeros(n, dtype=np.float32),
        "gender_conflict": np.zeros(n, dtype=np.float32),
        "age_match": np.zeros(n, dtype=np.float32),
        "age_conflict": np.zeros(n, dtype=np.float32),
    }
    for i, row in enumerate(
        df[
            [
                "query",
                "title",
                "category",
                "brand",
                "gender",
                "age_group",
                "attributes",
                "product_text",
            ]
        ].fillna("").itertuples(index=False)
    ):
        query = row.query
        title = row.title
        category = row.category
        brand = row.brand
        gender = row.gender
        age_group = row.age_group
        attributes = row.attributes
        product = row.product_text
        q_tokens = tokenize(query)
        title_tokens = tokenize(title)
        category_tokens = tokenize(category)
        brand_tokens = tokenize(brand)
        attribute_tokens = tokenize(attributes)
        product_tokens = tokenize(product)
        q_len = len(q_tokens)
        title_len = len(title_tokens)
        product_len = len(product_tokens)
        category_len = len(category_tokens)
        attributes_len = len(attribute_tokens)
        title_overlap = len(q_tokens & title_tokens)
        category_overlap = len(q_tokens & category_tokens)
        brand_overlap = len(q_tokens & brand_tokens)
        attributes_overlap = len(q_tokens & attribute_tokens)
        product_overlap = len(q_tokens & product_tokens)
        title_union = len(q_tokens | title_tokens)
        product_union = len(q_tokens | product_tokens)
        parts = _category_parts(category)
        category_l1_tokens = tokenize(parts[0] if parts else "")
        category_leaf_tokens = tokenize(parts[-1] if parts else "")
        query_numbers = _numbers(query)
        product_numbers = _numbers(product)
        query_units = _units(query)
        product_units = _units(product)
        gender_tokens = tokenize(gender)
        age_tokens = tokenize(age_group)
        female = {"kadın", "kadin", "bayan"}
        male = {"erkek", "bay"}
        child = {"çocuk", "cocuk", "bebek", "kız", "kiz", "oğlan", "oglan"}
        adult = {"yetişkin", "yetiskin"}
        query_female = bool(q_tokens & female)
        query_male = bool(q_tokens & male)
        query_child = bool(q_tokens & child)
        query_adult = bool(q_tokens & adult)
        item_female = bool(gender_tokens & female)
        item_male = bool(gender_tokens & male)
        item_child = bool(age_tokens & child)
        item_adult = bool(age_tokens & adult)

        rows["query_char_len"][i] = len(str(query))
        rows["title_char_len"][i] = len(str(title))
        rows["product_char_len"][i] = len(str(product))
        rows["query_token_len"][i] = q_len
        rows["title_token_len"][i] = title_len
        rows["product_token_len"][i] = product_len
        rows["category_token_len"][i] = category_len
        rows["attributes_token_len"][i] = attributes_len
        rows["title_overlap"][i] = title_overlap
        rows["category_overlap"][i] = category_overlap
        rows["brand_overlap"][i] = brand_overlap
        rows["attributes_overlap"][i] = attributes_overlap
        rows["product_overlap"][i] = product_overlap
        rows["title_coverage"][i] = _ratio(title_overlap, q_len)
        rows["category_coverage"][i] = _ratio(category_overlap, q_len)
        rows["attributes_coverage"][i] = _ratio(attributes_overlap, q_len)
        rows["product_coverage"][i] = _ratio(product_overlap, q_len)
        rows["title_jaccard"][i] = _ratio(title_overlap, title_union)
        rows["product_jaccard"][i] = _ratio(product_overlap, product_union)
        rows["exact_query_in_title"][i] = _contains_normalized(title, query)
        rows["exact_query_in_product"][i] = _contains_normalized(product, query)
        rows["title_in_query"][i] = _contains_normalized(query, title)
        rows["brand_in_query"][i] = float(bool(brand_tokens and brand_tokens <= q_tokens))
        rows["query_contains_any_number"][i] = float(bool(query_numbers))
        rows["product_contains_any_number"][i] = float(bool(product_numbers))
        rows["number_overlap"][i] = float(len(query_numbers & product_numbers))
        rows["number_conflict"][i] = float(bool(query_numbers and product_numbers and not query_numbers & product_numbers))
        rows["unit_overlap"][i] = float(len(query_units & product_units))
        rows["category_depth"][i] = len(parts)
        rows["category_l1_overlap"][i] = float(len(q_tokens & category_l1_tokens))
        rows["category_leaf_overlap"][i] = float(len(q_tokens & category_leaf_tokens))
        rows["gender_match"][i] = float((query_female and item_female) or (query_male and item_male))
        rows["gender_conflict"][i] = float((query_female and item_male) or (query_male and item_female))
        rows["age_match"][i] = float((query_child and item_child) or (query_adult and item_adult))
        rows["age_conflict"][i] = float((query_child and item_adult) or (query_adult and item_child))
    return pd.DataFrame(rows, index=df.index)


class TfidfPairStack:
    def __init__(
        self,
        char_max_features: int = 1_000_000,
        word_max_features: int = 500_000,
        min_df: int = 2,
    ) -> None:
        self.char_max_features = char_max_features
        self.word_max_features = word_max_features
        self.min_df = min_df
        self.char_vectorizer: TfidfVectorizer | None = None
        self.word_vectorizer: TfidfVectorizer | None = None

    def fit(self, df: pd.DataFrame) -> "TfidfPairStack":
        pair_text = make_pair_text(df)
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 6),
            min_df=self.min_df,
            max_features=self.char_max_features,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        self.word_vectorizer = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 3),
            min_df=self.min_df,
            max_features=self.word_max_features,
            token_pattern=r"(?u)\b\w\w+\b",
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        AdvancedPairFeatureBuilder._fit_vectorizer(self.char_vectorizer, pair_text)
        AdvancedPairFeatureBuilder._fit_vectorizer(self.word_vectorizer, pair_text)
        return self

    def transform(self, df: pd.DataFrame) -> sparse.csr_matrix:
        if self.char_vectorizer is None or self.word_vectorizer is None:
            raise RuntimeError("TfidfPairStack is not fitted.")
        pair_text = make_pair_text(df)
        char_matrix = self.char_vectorizer.transform(pair_text)
        word_matrix = self.word_vectorizer.transform(pair_text)
        return sparse.hstack([char_matrix, word_matrix], format="csr")

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: Path) -> "TfidfPairStack":
        return joblib.load(path)


def make_pair_text(df: pd.DataFrame) -> pd.Series:
    return (
        "query: "
        + _safe_series(df, "query")
        + " [title] "
        + _safe_series(df, "title")
        + " [category] "
        + _safe_series(df, "category")
        + " [brand] "
        + _safe_series(df, "brand")
        + " [gender] "
        + _safe_series(df, "gender")
        + " [age] "
        + _safe_series(df, "age_group")
        + " [attributes] "
        + _safe_series(df, "attributes")
    )
