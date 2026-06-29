from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

TOKEN_SPLIT_RE = re.compile(r"[^0-9a-z\u00e7\u011f\u0131\u00f6\u015f\u00fc]+")


def normalize_text(value: object) -> str:
    if value is None:
        return ""
    text = str(value)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u0130", "i").replace("I", "\u0131")
    return text.lower()


@lru_cache(maxsize=500_000)
def tokenize_cached(text: str, min_len: int = 2) -> frozenset[str]:
    normalized = normalize_text(text)
    return frozenset(tok for tok in TOKEN_SPLIT_RE.split(normalized) if len(tok) >= min_len)


def tokenize(text: object, min_len: int = 2) -> set[str]:
    return set(tokenize_cached(str(text) if text is not None else "", min_len))


def overlap_count(left: object, right: object, min_len: int = 2) -> int:
    left_tokens = tokenize(left, min_len=min_len)
    if not left_tokens:
        return 0
    return len(left_tokens & tokenize(right, min_len=min_len))


def jaccard(left: object, right: object, min_len: int = 2) -> float:
    left_tokens = tokenize(left, min_len=min_len)
    right_tokens = tokenize(right, min_len=min_len)
    union = left_tokens | right_tokens
    if not union:
        return 0.0
    return len(left_tokens & right_tokens) / len(union)


def query_coverage(query: object, product_text: object, min_len: int = 2) -> float:
    query_tokens = tokenize(query, min_len=min_len)
    if not query_tokens:
        return 0.0
    return len(query_tokens & tokenize(product_text, min_len=min_len)) / len(query_tokens)


def has_any_overlap(query: object, product_text: object, min_len: int = 2) -> bool:
    return overlap_count(query, product_text, min_len=min_len) > 0
