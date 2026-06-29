from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from .text import tokenize


def _safe_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series([""] * len(df), index=df.index)
    return df[column].fillna("").astype(str)


def _category_level(category: object, level: int) -> str:
    parts = [part.strip() for part in str(category or "").split("/") if part.strip()]
    if not parts:
        return ""
    return "/".join(parts[:level])


def _query_terms(query: object) -> tuple[str, ...]:
    tokens = list(tokenize(query))
    if not tokens:
        return tuple()
    terms = set(tokens)
    sorted_tokens = str(query or "").lower().split()
    sorted_tokens = [tok for tok in sorted_tokens if len(tok) >= 2]
    for i in range(len(sorted_tokens) - 1):
        terms.add(sorted_tokens[i] + " " + sorted_tokens[i + 1])
    return tuple(terms)


class TokenPriorFeatures:
    def __init__(self) -> None:
        self.total: dict[str, int] = defaultdict(int)
        self.category_full: dict[str, Counter[str]] = defaultdict(Counter)
        self.category_l1: dict[str, Counter[str]] = defaultdict(Counter)
        self.category_l2: dict[str, Counter[str]] = defaultdict(Counter)
        self.brand: dict[str, Counter[str]] = defaultdict(Counter)
        self.gender: dict[str, Counter[str]] = defaultdict(Counter)
        self.age_group: dict[str, Counter[str]] = defaultdict(Counter)

    def fit(self, positives: pd.DataFrame) -> "TokenPriorFeatures":
        for row in positives.itertuples(index=False):
            query = getattr(row, "query", "")
            terms = _query_terms(query)
            if not terms:
                continue
            category = str(getattr(row, "category", "") or "")
            category_l1 = _category_level(category, 1)
            category_l2 = _category_level(category, 2)
            brand = str(getattr(row, "brand", "") or "")
            gender = str(getattr(row, "gender", "") or "")
            age_group = str(getattr(row, "age_group", "") or "")
            for term in terms:
                self.total[term] += 1
                if category:
                    self.category_full[term][category] += 1
                if category_l1:
                    self.category_l1[term][category_l1] += 1
                if category_l2:
                    self.category_l2[term][category_l2] += 1
                if brand:
                    self.brand[term][brand] += 1
                if gender:
                    self.gender[term][gender] += 1
                if age_group:
                    self.age_group[term][age_group] += 1
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        rows = {
            "prior_category_full_frac": np.zeros(len(df), dtype=np.float32),
            "prior_category_full_log": np.zeros(len(df), dtype=np.float32),
            "prior_category_l1_frac": np.zeros(len(df), dtype=np.float32),
            "prior_category_l1_log": np.zeros(len(df), dtype=np.float32),
            "prior_category_l2_frac": np.zeros(len(df), dtype=np.float32),
            "prior_category_l2_log": np.zeros(len(df), dtype=np.float32),
            "prior_brand_frac": np.zeros(len(df), dtype=np.float32),
            "prior_brand_log": np.zeros(len(df), dtype=np.float32),
            "prior_gender_frac": np.zeros(len(df), dtype=np.float32),
            "prior_age_frac": np.zeros(len(df), dtype=np.float32),
            "prior_query_support_log": np.zeros(len(df), dtype=np.float32),
        }
        for i, row in enumerate(df.itertuples(index=False)):
            terms = _query_terms(getattr(row, "query", ""))
            if not terms:
                continue
            category = str(getattr(row, "category", "") or "")
            category_l1 = _category_level(category, 1)
            category_l2 = _category_level(category, 2)
            brand = str(getattr(row, "brand", "") or "")
            gender = str(getattr(row, "gender", "") or "")
            age_group = str(getattr(row, "age_group", "") or "")
            support = sum(self.total.get(term, 0) for term in terms)
            rows["prior_query_support_log"][i] = np.log1p(support)
            rows["prior_category_full_frac"][i], rows["prior_category_full_log"][i] = (
                self._score(terms, category, self.category_full)
            )
            rows["prior_category_l1_frac"][i], rows["prior_category_l1_log"][i] = (
                self._score(terms, category_l1, self.category_l1)
            )
            rows["prior_category_l2_frac"][i], rows["prior_category_l2_log"][i] = (
                self._score(terms, category_l2, self.category_l2)
            )
            rows["prior_brand_frac"][i], rows["prior_brand_log"][i] = (
                self._score(terms, brand, self.brand)
            )
            rows["prior_gender_frac"][i], _ = self._score(terms, gender, self.gender)
            rows["prior_age_frac"][i], _ = self._score(terms, age_group, self.age_group)
        return pd.DataFrame(rows, index=df.index)

    def _score(
        self,
        terms: tuple[str, ...],
        value: str,
        mapping: dict[str, Counter[str]],
    ) -> tuple[float, float]:
        if not value:
            return 0.0, 0.0
        numerator = 0
        denominator = 0
        for term in terms:
            total = self.total.get(term, 0)
            if total <= 0:
                continue
            denominator += total
            numerator += mapping.get(term, Counter()).get(value, 0)
        if denominator <= 0 or numerator <= 0:
            return 0.0, 0.0
        return float(numerator / denominator), float(np.log1p(numerator))


def make_numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    query = _safe_series(df, "query")
    product = _safe_series(df, "product_text")
    title = _safe_series(df, "title")
    category = _safe_series(df, "category")
    brand = _safe_series(df, "brand")
    attributes = _safe_series(df, "attributes")
    gender = _safe_series(df, "gender")
    age_group = _safe_series(df, "age_group")

    q_values = query.to_numpy()
    product_values = product.to_numpy()
    title_values = title.to_numpy()
    category_values = category.to_numpy()
    brand_values = brand.to_numpy()
    attributes_values = attributes.to_numpy()
    gender_values = gender.to_numpy()
    age_values = age_group.to_numpy()

    token_maps = {
        "query": _series_token_map(query),
        "product": _series_token_map(product),
        "title": _series_token_map(title),
        "category": _series_token_map(category),
        "brand": _series_token_map(brand),
        "attributes": _series_token_map(attributes),
        "gender": _series_token_map(gender),
        "age_group": _series_token_map(age_group),
    }

    female = {"kad\u0131n", "bayan"}
    male = {"erkek", "bay"}
    child = {"\u00e7ocuk", "bebek", "k\u0131z", "o\u011flan"}
    n = len(df)
    rows = {
        "query_char_len": query.str.len().to_numpy(dtype=np.float32),
        "product_char_len": product.str.len().to_numpy(dtype=np.float32),
        "query_token_len": np.empty(n, dtype=np.float32),
        "product_token_len": np.empty(n, dtype=np.float32),
        "product_overlap": np.empty(n, dtype=np.float32),
        "title_overlap": np.empty(n, dtype=np.float32),
        "category_overlap": np.empty(n, dtype=np.float32),
        "brand_overlap": np.empty(n, dtype=np.float32),
        "attributes_overlap": np.empty(n, dtype=np.float32),
        "product_coverage": np.empty(n, dtype=np.float32),
        "title_coverage": np.empty(n, dtype=np.float32),
        "category_coverage": np.empty(n, dtype=np.float32),
        "product_jaccard": np.empty(n, dtype=np.float32),
        "title_jaccard": np.empty(n, dtype=np.float32),
        "brand_in_query": np.empty(n, dtype=np.float32),
        "gender_conflict": np.empty(n, dtype=np.float32),
        "age_conflict": np.empty(n, dtype=np.float32),
    }

    for i, (q, p, t, c, b, a, g, age) in enumerate(
        zip(
            q_values,
            product_values,
            title_values,
            category_values,
            brand_values,
            attributes_values,
            gender_values,
            age_values,
        )
    ):
        q_tokens = token_maps["query"][q]
        p_tokens = token_maps["product"][p]
        title_tokens = token_maps["title"][t]
        category_tokens = token_maps["category"][c]
        brand_tokens = token_maps["brand"][b]
        attributes_tokens = token_maps["attributes"][a]
        gender_tokens = token_maps["gender"][g]
        age_tokens = token_maps["age_group"][age]

        query_len = len(q_tokens)
        product_len = len(p_tokens)
        product_overlap = len(q_tokens & p_tokens)
        title_overlap = len(q_tokens & title_tokens)
        category_overlap = len(q_tokens & category_tokens)
        brand_overlap = len(q_tokens & brand_tokens)

        rows["query_token_len"][i] = query_len
        rows["product_token_len"][i] = product_len
        rows["product_overlap"][i] = product_overlap
        rows["title_overlap"][i] = title_overlap
        rows["category_overlap"][i] = category_overlap
        rows["brand_overlap"][i] = brand_overlap
        rows["attributes_overlap"][i] = len(q_tokens & attributes_tokens)
        rows["product_coverage"][i] = product_overlap / query_len if query_len else 0.0
        rows["title_coverage"][i] = title_overlap / query_len if query_len else 0.0
        rows["category_coverage"][i] = category_overlap / query_len if query_len else 0.0
        product_union = len(q_tokens | p_tokens)
        title_union = len(q_tokens | title_tokens)
        rows["product_jaccard"][i] = product_overlap / product_union if product_union else 0.0
        rows["title_jaccard"][i] = title_overlap / title_union if title_union else 0.0
        rows["brand_in_query"][i] = float(bool(brand_tokens and brand_tokens <= q_tokens))
        query_female = bool(q_tokens & female)
        query_male = bool(q_tokens & male)
        item_female = bool(gender_tokens & female)
        item_male = bool(gender_tokens & male)
        rows["gender_conflict"][i] = float(
            (query_female and item_male) or (query_male and item_female)
        )
        rows["age_conflict"][i] = float(bool(q_tokens & child) and "yeti\u015fkin" in age_tokens)

    return pd.DataFrame(rows, index=df.index)


def _series_token_map(series: pd.Series) -> dict[str, set[str]]:
    return {value: tokenize(value) for value in pd.unique(series)}


@dataclass
class PairFeatureBuilder:
    word_max_features: int = 300_000
    char_max_features: int = 300_000
    pair_max_features: int = 500_000
    min_df: int = 2
    word_vectorizer: TfidfVectorizer | None = None
    char_vectorizer: TfidfVectorizer | None = None
    pair_vectorizer: TfidfVectorizer | None = None
    token_priors: TokenPriorFeatures | None = None

    def fit(
        self,
        df: pd.DataFrame,
        fit_char: bool = True,
        fit_pair: bool = True,
        fit_token_priors: bool = False,
    ) -> "PairFeatureBuilder":
        text_corpus = pd.concat(
            [
                _safe_series(df, "query"),
                _safe_series(df, "product_text"),
            ],
            ignore_index=True,
        )
        self.word_vectorizer = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=self.min_df,
            max_features=self.word_max_features,
            token_pattern=r"(?u)\b\w\w+\b",
            dtype=np.float32,
        )
        self._fit_vectorizer(self.word_vectorizer, text_corpus)
        if fit_char:
            self.char_vectorizer = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=self.min_df,
                max_features=self.char_max_features,
                dtype=np.float32,
            )
            self._fit_vectorizer(self.char_vectorizer, text_corpus)
        else:
            self.char_vectorizer = None
        if fit_pair:
            pair_corpus = _safe_series(df, "cross_encoder_text")
            self.pair_vectorizer = TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                min_df=self.min_df,
                max_features=self.pair_max_features,
                token_pattern=r"(?u)\b\w\w+\b",
                dtype=np.float32,
            )
            self._fit_vectorizer(self.pair_vectorizer, pair_corpus)
        else:
            self.pair_vectorizer = None
        if fit_token_priors and "label" in df.columns:
            positives = df[df["label"].astype(int) == 1]
            self.token_priors = TokenPriorFeatures().fit(positives)
        else:
            self.token_priors = None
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

    def _require_word_fit(self) -> None:
        if self.word_vectorizer is None:
            raise RuntimeError("PairFeatureBuilder word vectorizer is not fitted.")

    def _require_char_fit(self) -> None:
        if self.char_vectorizer is None:
            raise RuntimeError("PairFeatureBuilder char vectorizer is not fitted.")

    def _require_pair_fit(self) -> None:
        if self.pair_vectorizer is None:
            raise RuntimeError("PairFeatureBuilder pair vectorizer is not fitted.")

    def transform_numeric_frame(
        self,
        df: pd.DataFrame,
        include_char_tfidf: bool = True,
    ) -> pd.DataFrame:
        self._require_word_fit()
        numeric = make_numeric_features(df)
        if self.token_priors is not None:
            numeric = pd.concat([numeric, self.token_priors.transform(df)], axis=1)
        word_cos = self._tfidf_cosine(self.word_vectorizer, df)
        numeric["word_tfidf_cosine"] = word_cos.astype("float32")
        if include_char_tfidf:
            self._require_char_fit()
            char_cos = self._tfidf_cosine(self.char_vectorizer, df)
            numeric["char_tfidf_cosine"] = char_cos.astype("float32")
        else:
            numeric["char_tfidf_cosine"] = np.zeros(len(df), dtype=np.float32)
        return numeric

    def transform_numeric_matrix(
        self,
        df: pd.DataFrame,
        include_char_tfidf: bool = True,
    ) -> np.ndarray:
        return self.transform_numeric_frame(
            df,
            include_char_tfidf=include_char_tfidf,
        ).to_numpy(dtype=np.float32)

    def transform_pair_tfidf(self, df: pd.DataFrame) -> sparse.csr_matrix:
        self._require_pair_fit()
        return self.pair_vectorizer.transform(_safe_series(df, "cross_encoder_text"))

    @staticmethod
    def _tfidf_cosine(vectorizer: TfidfVectorizer, df: pd.DataFrame) -> np.ndarray:
        q_mat = vectorizer.transform(_safe_series(df, "query"))
        p_mat = vectorizer.transform(_safe_series(df, "product_text"))
        return np.asarray(q_mat.multiply(p_mat).sum(axis=1)).ravel()

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: Path) -> "PairFeatureBuilder":
        return joblib.load(path)
