from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trendyol_datathon.constants import PROCESSED_DIR, RAW_DIR, SUBMISSIONS_DIR
from trendyol_datathon.data import iter_test_chunks, join_pairs, read_raw_tables, write_submission_checked
from trendyol_datathon.features_v2 import AdvancedPairFeatureBuilder
from trendyol_datathon.models import best_macro_f1_threshold, predict_proba_positive


def relpath(path: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError as exc:
        _ = exc
        return str(resolved)


def gpu_name() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception as exc:
        _ = exc
    return "unavailable"


def fit_lightgbm(x_train: np.ndarray, y_train: np.ndarray, random_state: int) -> Any:
    from lightgbm import LGBMClassifier

    model = LGBMClassifier(
        objective="binary",
        n_estimators=1800,
        learning_rate=0.025,
        num_leaves=128,
        max_depth=-1,
        min_child_samples=40,
        subsample=0.88,
        colsample_bytree=0.90,
        reg_alpha=0.05,
        reg_lambda=0.20,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
        device_type="gpu",
        verbosity=-1,
    )
    try:
        model.fit(x_train, y_train)
        model._trendyol_device_type = "gpu"
    except Exception as exc:
        print(f"LightGBM GPU failed, falling back to CPU: {type(exc).__name__}: {exc}", flush=True)
        model.set_params(device_type="cpu")
        model.fit(x_train, y_train)
        model._trendyol_device_type = "cpu"
    return model


def fit_catboost(x_train: np.ndarray, y_train: np.ndarray, random_state: int) -> Any:
    from catboost import CatBoostClassifier

    params = dict(
        loss_function="Logloss",
        eval_metric="F1",
        iterations=1800,
        learning_rate=0.025,
        depth=8,
        l2_leaf_reg=5.0,
        random_seed=random_state,
        auto_class_weights="Balanced",
        verbose=200,
        allow_writing_files=False,
        task_type="GPU",
        devices="0",
    )
    model = CatBoostClassifier(**params)
    try:
        model.fit(x_train, y_train)
        model._trendyol_device_type = "gpu"
    except Exception as exc:
        print(f"CatBoost GPU failed, falling back to CPU: {type(exc).__name__}: {exc}", flush=True)
        params.pop("task_type", None)
        params.pop("devices", None)
        model = CatBoostClassifier(**params)
        model.fit(x_train, y_train)
        model._trendyol_device_type = "cpu"
    return model


def fit_models(
    frame: pd.DataFrame,
    output_dir: Path,
    random_state: int,
    models: list[str],
) -> tuple[AdvancedPairFeatureBuilder, list[tuple[str, str, Any]]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    y = frame["label"].astype(int).to_numpy()
    builder = AdvancedPairFeatureBuilder().fit(frame)
    builder.save(output_dir / "feature_builder_v2.joblib")
    builder.save_config(output_dir / "feature_builder_v2_config.json")
    x_train = builder.transform_matrix(frame)
    print(f"Feature matrix ready: rows={x_train.shape[0]:,}, cols={x_train.shape[1]:,}", flush=True)

    fitted: list[tuple[str, str, Any]] = []
    if "lightgbm" in models:
        print("Training LightGBM v2...", flush=True)
        lgb_model = fit_lightgbm(x_train, y, random_state)
        joblib.dump(lgb_model, output_dir / "lightgbm_v2.joblib")
        fitted.append(("lightgbm", "lightgbm", lgb_model))
        print(f"LightGBM v2 complete on {getattr(lgb_model, '_trendyol_device_type', 'unknown')}", flush=True)
    if "catboost" in models:
        print("Training CatBoost v2...", flush=True)
        cat_model = fit_catboost(x_train, y, random_state)
        cat_model.save_model(output_dir / "catboost_v2.cbm")
        fitted.append(("catboost", "catboost", cat_model))
        print(f"CatBoost v2 complete on {getattr(cat_model, '_trendyol_device_type', 'unknown')}", flush=True)
    return builder, fitted


def score_models(
    builder: AdvancedPairFeatureBuilder,
    fitted: list[tuple[str, str, Any]],
    frame: pd.DataFrame,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    x = builder.transform_matrix(frame)
    model_scores: dict[str, np.ndarray] = {}
    for name, model_type, model in fitted:
        model_scores[name] = predict_proba_positive(model, x, model_type)
    ensemble = np.mean(np.vstack(list(model_scores.values())), axis=0).astype("float32")
    return ensemble, model_scores


def evaluate_splits(
    builder: AdvancedPairFeatureBuilder,
    fitted: list[tuple[str, str, Any]],
    validation_dir: Path,
    tables: Any,
) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    for split_path in sorted(validation_dir.glob("*.parquet")):
        pairs = pd.read_parquet(split_path)
        frame = join_pairs(
            pairs[["id", "term_id", "item_id", "label"]],
            tables.terms,
            tables.items,
            split_path.stem,
        )
        y_true = frame["label"].astype(int).to_numpy()
        ensemble_scores, model_scores = score_models(builder, fitted, frame)
        split_report: dict[str, Any] = {
            "split": split_path.stem,
            "rows": int(len(frame)),
            "true_positive_rate": float(np.mean(y_true)),
            "models": {},
        }
        for name, scores in {"ensemble": ensemble_scores, **model_scores}.items():
            threshold, macro_f1 = best_macro_f1_threshold(y_true, scores)
            pred = (scores >= threshold).astype(int)
            split_report["models"][name] = {
                "best_threshold": float(threshold),
                "best_macro_f1": float(macro_f1),
                "best_positive_rate": float(np.mean(pred)),
                "score_mean": float(np.mean(scores)),
                "score_p50": float(np.quantile(scores, 0.50)),
                "score_p90": float(np.quantile(scores, 0.90)),
            }
        reports.append(split_report)
        ensemble_report = split_report["models"]["ensemble"]
        print(
            f"Validation {split_path.stem}: ensemble_f1={ensemble_report['best_macro_f1']:.6f}, "
            f"threshold={ensemble_report['best_threshold']:.3f}",
            flush=True,
        )
    return reports


def choose_threshold(validation_reports: list[dict[str, Any]]) -> float:
    thresholds = []
    for row in validation_reports:
        if row["split"] == "test_like_val":
            thresholds.extend([row["models"]["ensemble"]["best_threshold"]] * 2)
        elif row["split"] == "hard_val":
            thresholds.append(row["models"]["ensemble"]["best_threshold"])
    if not thresholds:
        thresholds = [row["models"]["ensemble"]["best_threshold"] for row in validation_reports]
    return float(np.median(thresholds))


def predict_test(
    builder: AdvancedPairFeatureBuilder,
    fitted: list[tuple[str, str, Any]],
    data_dir: Path,
    score_path: Path,
    chunksize: int,
) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for chunk_no, chunk in enumerate(iter_test_chunks(data_dir, chunksize), start=1):
        ensemble_scores, model_scores = score_models(builder, fitted, chunk)
        part = pd.DataFrame(
            {
                "id": chunk["id"].to_numpy(),
                "term_id": chunk["term_id"].to_numpy(),
                "score": ensemble_scores,
            }
        )
        for name, scores in model_scores.items():
            part[f"score_{name}"] = scores.astype("float32")
        parts.append(part)
        print(f"GBM v2 inference chunk {chunk_no}: rows={len(chunk):,}", flush=True)
    scored = pd.concat(parts, ignore_index=True)
    score_path.parent.mkdir(parents=True, exist_ok=True)
    scored.to_parquet(score_path, index=False)
    return scored


def main() -> int:
    parser = argparse.ArgumentParser(description="Train feature-rich LightGBM/CatBoost v2.")
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--train-pairs", type=Path, default=PROCESSED_DIR / "max_score_v2_ratio4" / "train_pairs.parquet")
    parser.add_argument("--validation-dir", type=Path, default=PROCESSED_DIR / "validation")
    parser.add_argument("--artifacts-dir", type=Path, default=ROOT / "artifacts" / "gbm_features_v2")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR / "gbm_features_v2")
    parser.add_argument("--output", type=Path, default=SUBMISSIONS_DIR / "submission_lgbm_features_v2.csv")
    parser.add_argument("--models", default="lightgbm,catboost")
    parser.add_argument("--chunksize", type=int, default=200_000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--min-test-like-f1-for-final", type=float, default=0.70)
    parser.add_argument("--force-final", action="store_true")
    parser.add_argument("--skip-final", action="store_true")
    args = parser.parse_args()

    start_time = time.time()
    models = [part.strip() for part in args.models.split(",") if part.strip()]
    tables = read_raw_tables(args.data_dir)
    train_pairs = pd.read_parquet(args.train_pairs)
    train_pairs["label"] = train_pairs["label"].astype(int)
    validation_terms = set()
    for name in ["test_like_val.parquet", "hard_val.parquet", "term_group_val.parquet"]:
        path = args.validation_dir / name
        if path.exists():
            validation_terms.update(pd.read_parquet(path, columns=["term_id"])["term_id"].astype(str))
    fit_pairs = train_pairs[~train_pairs["term_id"].astype(str).isin(validation_terms)].reset_index(drop=True)
    print(
        f"GBM v2 validation fit rows={len(fit_pairs):,} from original={len(train_pairs):,}; "
        f"GPU={gpu_name()}",
        flush=True,
    )
    fit_frame = join_pairs(
        fit_pairs[["id", "term_id", "item_id", "label"]],
        tables.terms,
        tables.items,
        "gbm_v2_validation_fit",
    )
    val_builder, val_fitted = fit_models(
        fit_frame,
        args.artifacts_dir / "validation_model",
        args.random_state,
        models,
    )
    validation_reports = evaluate_splits(val_builder, val_fitted, args.validation_dir, tables)
    threshold = choose_threshold(validation_reports)
    test_like_report = next((row for row in validation_reports if row["split"] == "test_like_val"), None)
    test_like_f1 = (
        float(test_like_report["models"]["ensemble"]["best_macro_f1"])
        if test_like_report is not None
        else 0.0
    )
    should_final = args.force_final or (test_like_f1 >= args.min_test_like_f1_for_final)
    if args.skip_final:
        should_final = False

    manifest: dict[str, Any] = {
        "train_pairs": relpath(args.train_pairs),
        "models": models,
        "gpu": gpu_name(),
        "validation_reports": validation_reports,
        "chosen_threshold": threshold,
        "test_like_f1": test_like_f1,
        "should_final": should_final,
    }
    if not should_final:
        args.artifacts_dir.mkdir(parents=True, exist_ok=True)
        manifest["elapsed_seconds"] = float(time.time() - start_time)
        manifest_path = args.artifacts_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"GBM v2 final skipped: test_like_f1={test_like_f1:.6f} "
            f"< min={args.min_test_like_f1_for_final:.3f}. Manifest={manifest_path}",
            flush=True,
        )
        return 0

    full_frame = join_pairs(
        train_pairs[["id", "term_id", "item_id", "label"]],
        tables.terms,
        tables.items,
        "gbm_v2_full_fit",
    )
    final_builder, final_fitted = fit_models(
        full_frame,
        args.artifacts_dir / "final_model",
        args.random_state,
        models,
    )
    score_path = args.processed_dir / "test_scores.parquet"
    scored = predict_test(final_builder, final_fitted, args.data_dir, score_path, args.chunksize)
    submission = scored[["id"]].copy()
    submission["prediction"] = (scored["score"] >= threshold).astype("int8")
    output = write_submission_checked(submission, tables.sample_submission, args.output)
    manifest.update(
        {
            "score_path": relpath(score_path),
            "submission_path": relpath(output),
            "submission_positive_rate": float(submission["prediction"].mean()),
            "submission_rows": int(len(submission)),
            "elapsed_seconds": float(time.time() - start_time),
        }
    )
    manifest_path = args.artifacts_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"GBM v2 submission written: {output}", flush=True)
    print(f"positive_rate={manifest['submission_positive_rate']:.6f}, threshold={threshold:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
