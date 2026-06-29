from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from trendyol_datathon.constants import ARTIFACTS_DIR, RAW_DIR, SUBMISSIONS_DIR
from trendyol_datathon.data import iter_test_chunks, read_raw_tables, write_submission_checked
from trendyol_datathon.features import PairFeatureBuilder
from trendyol_datathon.models import (
    EmbeddingCache,
    embedding_pair_features,
    load_manifest,
    predict_proba_positive,
    score_cross_encoder,
)


def apply_prediction_strategy(
    scored: pd.DataFrame,
    strategy: str,
    threshold: float,
    top_k: int,
    top_fraction: float,
    min_k: int,
    max_k: int,
) -> pd.DataFrame:
    scored = scored.copy()
    if strategy == "global":
        scored["prediction"] = (scored["score"] >= threshold).astype("int8")
    elif strategy == "top_k":
        scored["rank"] = scored.groupby("term_id")["score"].rank(method="first", ascending=False)
        scored["prediction"] = (scored["rank"] <= top_k).astype("int8")
    elif strategy == "top_fraction":
        sizes = scored.groupby("term_id")["id"].transform("size")
        limits = np.ceil(sizes * top_fraction).clip(lower=1).astype(int)
        scored["rank"] = scored.groupby("term_id")["score"].rank(method="first", ascending=False)
        scored["prediction"] = (scored["rank"] <= limits).astype("int8")
    elif strategy == "threshold_bounds":
        scored["rank"] = scored.groupby("term_id")["score"].rank(method="first", ascending=False)
        pred = scored["score"] >= threshold
        if min_k > 0:
            pred |= scored["rank"] <= min_k
        if max_k > 0:
            pred &= scored["rank"] <= max_k
        scored["prediction"] = pred.astype("int8")
    else:
        raise RuntimeError(f"Unknown prediction strategy: {strategy}")
    return scored[["id", "prediction"]]


def _load_model(artifacts_dir: Path, entry: dict[str, str]):
    path = artifacts_dir / entry["path"]
    if entry["type"] == "catboost":
        try:
            from catboost import CatBoostClassifier
        except ImportError as exc:
            raise ImportError("catboost is required to load CatBoost artifacts.") from exc
        model = CatBoostClassifier()
        model.load_model(path)
        return model
    return joblib.load(path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run chunked inference and write submission.")
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--output", type=Path, default=SUBMISSIONS_DIR / "submission.csv")
    parser.add_argument("--chunksize", type=int, default=200_000)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--score-output", type=Path, default=None)
    parser.add_argument(
        "--prediction-strategy",
        choices=["global", "top_k", "top_fraction", "threshold_bounds"],
        default="global",
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--top-fraction", type=float, default=0.10)
    parser.add_argument("--min-k", type=int, default=0)
    parser.add_argument("--max-k", type=int, default=0)
    parser.add_argument("--use-transformer-reranker", action="store_true")
    parser.add_argument(
        "--include-models",
        default="",
        help="Optional comma separated manifest model names to use, e.g. tfidf_sgd,lightgbm.",
    )
    parser.add_argument(
        "--skip-char-cosine",
        action="store_true",
        help="Set char_tfidf_cosine to zero for faster numeric inference.",
    )
    parser.add_argument(
        "--cross-encoder-model",
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
    )
    parser.add_argument("--rerank-margin", type=float, default=0.05)
    parser.add_argument("--rerank-weight", type=float, default=0.30)
    args = parser.parse_args()

    tables = read_raw_tables(args.data_dir)
    manifest = load_manifest(args.artifacts_dir / "manifest.json")
    threshold = (
        args.threshold
        if args.threshold is not None
        else float(manifest["ensemble"]["threshold"])
    )
    feature_builder = PairFeatureBuilder.load(args.artifacts_dir / "feature_builder.joblib")
    entries = manifest["models"]
    weights = np.asarray(manifest["ensemble"]["weights"], dtype=np.float32)
    if args.include_models:
        wanted = {name.strip() for name in args.include_models.split(",") if name.strip()}
        selected = [
            (entry, weight)
            for entry, weight in zip(entries, weights)
            if entry["name"] in wanted
        ]
        if not selected:
            raise RuntimeError(f"No manifest models matched --include-models={args.include_models!r}")
        entries = [entry for entry, _ in selected]
        weights = np.asarray([weight for _, weight in selected], dtype=np.float32)
    weights = weights / weights.sum()
    print(
        "Loaded models for inference: "
        + ", ".join(entry["name"] for entry in entries)
        + f"; threshold={threshold:.3f}",
        flush=True,
    )
    loaded = [(entry, _load_model(args.artifacts_dir, entry)) for entry in entries]

    embedding_caches: dict[str, EmbeddingCache] = {}
    scored_parts: list[pd.DataFrame] = []
    for chunk_no, chunk in enumerate(iter_test_chunks(args.data_dir, args.chunksize), start=1):
        model_scores = []
        for entry, model in loaded:
            model_type = entry["type"]
            if model_type == "tfidf":
                x = feature_builder.transform_pair_tfidf(chunk)
            elif model_type in {"lightgbm", "catboost"}:
                x = feature_builder.transform_numeric_matrix(
                    chunk,
                    include_char_tfidf=not args.skip_char_cosine,
                )
            elif model_type == "embedding":
                model_name = entry["embedding_model"]
                if model_name not in embedding_caches:
                    embedding_caches[model_name] = EmbeddingCache(
                        model_name=model_name,
                        cache_dir=args.artifacts_dir / "embedding_cache",
                    )
                x = embedding_pair_features(chunk, embedding_caches[model_name])
            else:
                raise RuntimeError(f"Unknown model type in manifest: {model_type}")
            model_scores.append(predict_proba_positive(model, x, model_type))

        score_matrix = np.vstack(model_scores)
        score = np.average(score_matrix, axis=0, weights=weights).astype("float32")

        if args.use_transformer_reranker:
            uncertain = np.abs(score - threshold) <= args.rerank_margin
            if uncertain.any():
                ce_scores = score_cross_encoder(
                    chunk.loc[uncertain].reset_index(drop=True),
                    model_name=args.cross_encoder_model,
                )
                score[uncertain] = (
                    (1.0 - args.rerank_weight) * score[uncertain]
                    + args.rerank_weight * ce_scores
                )

        scored_parts.append(
            pd.DataFrame(
                {
                    "id": chunk["id"].to_numpy(),
                    "term_id": chunk["term_id"].to_numpy(),
                    "score": score,
                }
            )
        )
        print(f"Processed chunk {chunk_no}: rows={len(chunk):,}", flush=True)

    scored = pd.concat(scored_parts, ignore_index=True)
    if args.score_output is not None:
        args.score_output.parent.mkdir(parents=True, exist_ok=True)
        scored.to_parquet(args.score_output, index=False)
        print(f"Scores written: {args.score_output}", flush=True)
    submission = apply_prediction_strategy(
        scored,
        strategy=args.prediction_strategy,
        threshold=threshold,
        top_k=args.top_k,
        top_fraction=args.top_fraction,
        min_k=args.min_k,
        max_k=args.max_k,
    )
    output = write_submission_checked(submission, tables.sample_submission, args.output)
    print(f"Submission written: {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
