from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import f1_score

from .features import PairFeatureBuilder


def predict_proba_positive(model: Any, x: Any, model_type: str) -> np.ndarray:
    if model_type == "lightgbm":
        return np.asarray(model.predict_proba(x)[:, 1], dtype=np.float32)
    if model_type == "catboost":
        return np.asarray(model.predict_proba(x)[:, 1], dtype=np.float32)
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(x)[:, 1], dtype=np.float32)
    if hasattr(model, "decision_function"):
        logits = np.asarray(model.decision_function(x), dtype=np.float32)
        return 1.0 / (1.0 + np.exp(-logits))
    raise TypeError(f"Model type {type(model)!r} does not expose probability scores.")


def best_macro_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=np.float32)
    best_threshold = 0.5
    best_score = -1.0
    for threshold in np.linspace(0.05, 0.95, 91):
        pred = (scores >= threshold).astype(int)
        score = f1_score(y_true, pred, average="macro")
        if score > best_score:
            best_score = float(score)
            best_threshold = float(threshold)
    return best_threshold, best_score


def fit_tfidf_sgd(
    feature_builder: PairFeatureBuilder,
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    random_state: int,
) -> SGDClassifier:
    x_train = feature_builder.transform_pair_tfidf(train_df)
    model = SGDClassifier(
        loss="log_loss",
        penalty="elasticnet",
        alpha=1e-5,
        l1_ratio=0.05,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(x_train, y_train)
    return model


def fit_lightgbm(
    x_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int,
) -> Any:
    try:
        from lightgbm import LGBMClassifier
    except ImportError as exc:
        raise ImportError(
            "lightgbm is required for the LightGBM model. "
            "Install requirements-optional.txt."
        ) from exc

    model = LGBMClassifier(
        objective="binary",
        n_estimators=1200,
        learning_rate=0.03,
        num_leaves=96,
        subsample=0.85,
        colsample_bytree=0.85,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(x_train, y_train)
    return model


def fit_catboost(
    x_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int,
) -> Any:
    try:
        from catboost import CatBoostClassifier
    except ImportError as exc:
        raise ImportError(
            "catboost is required for the CatBoost model. "
            "Install requirements-optional.txt."
        ) from exc

    model = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="F1",
        iterations=1200,
        learning_rate=0.03,
        depth=8,
        random_seed=random_state,
        auto_class_weights="Balanced",
        verbose=100,
    )
    model.fit(x_train, y_train)
    return model


@dataclass
class EmbeddingCache:
    model_name: str
    cache_dir: Path
    batch_size: int = 256
    _model: Any | None = None
    _store: dict[str, np.ndarray] | None = None

    def __post_init__(self) -> None:
        self.cache_dir = Path(self.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        store_path = self._store_path()
        if store_path.exists():
            self._store = joblib.load(store_path)
        else:
            self._store = {}

    def _store_path(self) -> Path:
        model_key = hashlib.sha1(self.model_name.encode("utf-8")).hexdigest()[:12]
        return self.cache_dir / f"embeddings_{model_key}.joblib"

    def _key(self, text: str) -> str:
        return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()

    def _load_model(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "sentence-transformers is required for embedding features. "
                    "Install requirements-optional.txt."
                ) from exc
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        assert self._store is not None
        keys = [self._key(text) for text in texts]
        missing_texts = list(
            dict.fromkeys(text for text, key in zip(texts, keys) if key not in self._store)
        )
        if missing_texts:
            model = self._load_model()
            vectors = model.encode(
                missing_texts,
                batch_size=self.batch_size,
                show_progress_bar=True,
                normalize_embeddings=True,
            ).astype("float32")
            for text, vector in zip(missing_texts, vectors):
                self._store[self._key(text)] = vector
            joblib.dump(self._store, self._store_path())
        return np.vstack([self._store[key] for key in keys]).astype("float32")


def embedding_pair_features(
    df: pd.DataFrame,
    cache: EmbeddingCache,
) -> np.ndarray:
    queries = df["query"].fillna("").astype(str).tolist()
    products = df["product_text"].fillna("").astype(str).tolist()
    q_emb = cache.encode(queries)
    p_emb = cache.encode(products)
    cosine = np.sum(q_emb * p_emb, axis=1, keepdims=True)
    l1 = np.mean(np.abs(q_emb - p_emb), axis=1, keepdims=True)
    l2 = np.sqrt(np.mean((q_emb - p_emb) ** 2, axis=1, keepdims=True))
    return np.hstack([cosine, l1, l2]).astype("float32")


def fit_embedding_logreg(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    cache: EmbeddingCache,
) -> LogisticRegression:
    x_train = embedding_pair_features(train_df, cache)
    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        n_jobs=-1,
    )
    model.fit(x_train, y_train)
    return model


def score_cross_encoder(
    df: pd.DataFrame,
    model_name: str,
    batch_size: int = 64,
    max_length: int = 256,
) -> np.ndarray:
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "transformers and torch are required for cross-encoder reranking. "
            "Install requirements-optional.txt."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    queries = df["query"].fillna("").astype(str).tolist()
    products = df["product_text"].fillna("").astype(str).tolist()
    scores: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(df), batch_size):
            stop = min(start + batch_size, len(df))
            batch = tokenizer(
                queries[start:stop],
                products[start:stop],
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            )
            batch = {key: value.to(device) for key, value in batch.items()}
            logits = model(**batch).logits
            if logits.shape[-1] == 1:
                probs = torch.sigmoid(logits[:, 0])
            else:
                probs = torch.softmax(logits, dim=-1)[:, 1]
            scores.append(probs.detach().cpu().numpy().astype("float32"))
    return np.concatenate(scores)


def save_manifest(path: Path, manifest: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return path


def load_manifest(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
