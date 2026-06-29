from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from trendyol_datathon.constants import ARTIFACTS_DIR, PROCESSED_DIR, RAW_DIR
from trendyol_datathon.data import join_pairs, read_raw_tables
from trendyol_datathon.features import PairFeatureBuilder
from trendyol_datathon.models import (
    EmbeddingCache,
    best_macro_f1_threshold,
    embedding_pair_features,
    fit_catboost,
    fit_embedding_logreg,
    fit_lightgbm,
    fit_tfidf_sgd,
    predict_proba_positive,
    save_manifest,
)
from trendyol_datathon.negative_sampling import (
    NegativeSamplingConfig,
    generate_negative_pairs,
)


def _parse_models(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def _save_dataframe(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(path, index=False)
    except Exception:
        df.to_csv(path.with_suffix(".csv"), index=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Trendyol relevance models.")
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument(
        "--models",
        default="tfidf,lightgbm,catboost,embedding",
        help="Comma separated: tfidf,lightgbm,catboost,embedding",
    )
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--max-positives", type=int, default=0)
    parser.add_argument("--random-negatives", type=int, default=1)
    parser.add_argument("--same-category-negatives", type=int, default=1)
    parser.add_argument("--sibling-category-negatives", type=int, default=1)
    parser.add_argument("--tfidf-hard-negatives", type=int, default=2)
    parser.add_argument("--attribute-conflict-negatives", type=int, default=1)
    parser.add_argument(
        "--skip-char-cosine",
        action="store_true",
        help="Set char_tfidf_cosine to zero for faster numeric model training/inference.",
    )
    parser.add_argument(
        "--enable-token-priors",
        action="store_true",
        help="Add query-token supervised category/brand prior features.",
    )
    parser.add_argument(
        "--embedding-model",
        default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    )
    args = parser.parse_args()

    models_to_train = _parse_models(args.models)
    print(f"Requested models: {models_to_train}", flush=True)
    tables = read_raw_tables(args.data_dir)
    print(
        "Loaded raw data: "
        f"items={len(tables.items):,}, terms={len(tables.terms):,}, "
        f"positives={len(tables.training_pairs):,}",
        flush=True,
    )

    positives = tables.training_pairs.copy()
    positives["label"] = 1
    if args.max_positives and args.max_positives > 0:
        positives = positives.sample(
            n=min(args.max_positives, len(positives)),
            random_state=args.random_state,
        ).reset_index(drop=True)
        print(f"Sampled positives: {len(positives):,}", flush=True)

    neg_config = NegativeSamplingConfig(
        random_per_positive=args.random_negatives,
        same_category_per_positive=args.same_category_negatives,
        sibling_category_per_positive=args.sibling_category_negatives,
        tfidf_per_term=args.tfidf_hard_negatives,
        attribute_conflict_per_positive=args.attribute_conflict_negatives,
        random_state=args.random_state,
    )
    print("Generating synthetic negatives...", flush=True)
    negatives = generate_negative_pairs(positives, tables.items, tables.terms, neg_config)
    if negatives.empty:
        raise RuntimeError("Negative sampling produced no rows; cannot train binary models.")
    print(f"Generated negatives: {len(negatives):,}", flush=True)
    _save_dataframe(negatives, args.processed_dir / "synthetic_negatives.parquet")

    pair_cols = ["id", "term_id", "item_id", "label"]
    train_pairs = pd.concat(
        [positives[pair_cols], negatives[pair_cols]],
        ignore_index=True,
    )
    if train_pairs.duplicated(["term_id", "item_id"]).any():
        dupes = train_pairs[train_pairs.duplicated(["term_id", "item_id"], keep=False)]
        conflict = dupes.groupby(["term_id", "item_id"])["label"].nunique().gt(1).sum()
        if conflict:
            raise RuntimeError("A term_id-item_id pair exists as both positive and negative.")
        train_pairs = train_pairs.drop_duplicates(["term_id", "item_id"], keep="first")

    train_frame = join_pairs(train_pairs, tables.terms, tables.items, "generated train pairs")
    print(f"Joined training frame: {len(train_frame):,}", flush=True)
    y = train_frame["label"].astype(int).to_numpy()
    groups = train_frame["term_id"].astype(str).to_numpy()

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=args.val_size,
        random_state=args.random_state,
    )
    train_idx, val_idx = next(splitter.split(train_frame, y, groups=groups))
    fit_df = train_frame.iloc[train_idx].reset_index(drop=True)
    val_df = train_frame.iloc[val_idx].reset_index(drop=True)
    y_fit = y[train_idx]
    y_val = y[val_idx]
    print(
        f"Split complete: train={len(fit_df):,}, val={len(val_df):,}, "
        f"val_positive_rate={np.mean(y_val):.4f}",
        flush=True,
    )

    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    print("Fitting TF-IDF feature builders...", flush=True)
    feature_builder = PairFeatureBuilder().fit(
        fit_df,
        fit_char=not args.skip_char_cosine,
        fit_pair="tfidf" in models_to_train,
        fit_token_priors=args.enable_token_priors,
    )
    feature_builder.save(args.artifacts_dir / "feature_builder.joblib")
    print("Feature builder saved.", flush=True)

    model_entries: list[dict[str, str]] = []
    val_scores: list[np.ndarray] = []

    if "tfidf" in models_to_train:
        print("Training TF-IDF SGD model...", flush=True)
        model = fit_tfidf_sgd(feature_builder, fit_df, y_fit, args.random_state)
        path = args.artifacts_dir / "tfidf_sgd.joblib"
        joblib.dump(model, path)
        scores = predict_proba_positive(
            model,
            feature_builder.transform_pair_tfidf(val_df),
            "tfidf",
        )
        model_entries.append({"name": "tfidf_sgd", "type": "tfidf", "path": path.name})
        val_scores.append(scores)
        print("TF-IDF SGD complete.", flush=True)

    numeric_fit = None
    numeric_val = None
    if any(name in models_to_train for name in ["lightgbm", "catboost"]):
        print("Building numeric feature matrices...", flush=True)
        numeric_fit = feature_builder.transform_numeric_matrix(
            fit_df,
            include_char_tfidf=not args.skip_char_cosine,
        )
        numeric_val = feature_builder.transform_numeric_matrix(
            val_df,
            include_char_tfidf=not args.skip_char_cosine,
        )
        print("Numeric features ready.", flush=True)

    if "lightgbm" in models_to_train:
        print("Training LightGBM model...", flush=True)
        model = fit_lightgbm(numeric_fit, y_fit, args.random_state)
        path = args.artifacts_dir / "lightgbm.joblib"
        joblib.dump(model, path)
        scores = predict_proba_positive(model, numeric_val, "lightgbm")
        model_entries.append({"name": "lightgbm", "type": "lightgbm", "path": path.name})
        val_scores.append(scores)
        print("LightGBM complete.", flush=True)

    if "catboost" in models_to_train:
        print("Training CatBoost model...", flush=True)
        model = fit_catboost(numeric_fit, y_fit, args.random_state)
        path = args.artifacts_dir / "catboost.cbm"
        model.save_model(path)
        scores = predict_proba_positive(model, numeric_val, "catboost")
        model_entries.append({"name": "catboost", "type": "catboost", "path": path.name})
        val_scores.append(scores)
        print("CatBoost complete.", flush=True)

    if "embedding" in models_to_train:
        print("Training embedding logistic regression model...", flush=True)
        cache = EmbeddingCache(
            model_name=args.embedding_model,
            cache_dir=args.artifacts_dir / "embedding_cache",
        )
        model = fit_embedding_logreg(fit_df, y_fit, cache)
        path = args.artifacts_dir / "embedding_logreg.joblib"
        joblib.dump(model, path)
        scores = predict_proba_positive(
            model,
            embedding_pair_features(val_df, cache),
            "embedding",
        )
        model_entries.append(
            {
                "name": "embedding_logreg",
                "type": "embedding",
                "path": path.name,
                "embedding_model": args.embedding_model,
            }
        )
        val_scores.append(scores)
        print("Embedding model complete.", flush=True)

    if not val_scores:
        raise RuntimeError("No models were trained. Check --models.")

    ensemble_scores = np.mean(np.vstack(val_scores), axis=0)
    threshold, macro_f1 = best_macro_f1_threshold(y_val, ensemble_scores)
    manifest = {
        "models": model_entries,
        "ensemble": {
            "weights": [1.0 / len(model_entries)] * len(model_entries),
            "threshold": threshold,
            "validation_macro_f1": macro_f1,
        },
        "validation": {
            "rows": int(len(val_df)),
            "positive_rate": float(np.mean(y_val)),
            "group_split": "term_id",
        },
        "negative_sampling": neg_config.__dict__,
        "features": {
            "char_tfidf_cosine": not args.skip_char_cosine,
            "pair_tfidf": "tfidf" in models_to_train,
            "token_priors": args.enable_token_priors,
        },
    }
    save_manifest(args.artifacts_dir / "manifest.json", manifest)
    print(f"Training rows: {len(fit_df):,}; validation rows: {len(val_df):,}")
    print(f"Validation Macro-F1: {macro_f1:.6f} at threshold={threshold:.3f}")
    print(f"Artifacts written to: {args.artifacts_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
