from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trendyol_datathon.constants import ARTIFACTS_DIR, PROCESSED_DIR, RAW_DIR
from trendyol_datathon.data import join_pairs, read_raw_tables
from trendyol_datathon.features import PairFeatureBuilder
from trendyol_datathon.models import best_macro_f1_threshold, load_manifest, predict_proba_positive


def relpath(path: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError as exc:
        _ = exc
        return str(resolved)


def load_model(artifacts_dir: Path, entry: dict[str, str]) -> Any:
    path = artifacts_dir / entry["path"]
    if entry["type"] == "catboost":
        from catboost import CatBoostClassifier

        model = CatBoostClassifier()
        model.load_model(path)
        return model
    model = joblib.load(path)
    if hasattr(model, "set_params"):
        try:
            model.set_params(n_jobs=1)
        except ValueError as exc:
            _ = exc
    return model


def score_model(
    entry: dict[str, str],
    model: Any,
    feature_builder: PairFeatureBuilder,
    frame: pd.DataFrame,
    include_char_tfidf: bool,
) -> np.ndarray:
    model_type = entry["type"]
    if model_type == "tfidf":
        x = feature_builder.transform_pair_tfidf(frame)
    elif model_type in {"lightgbm", "catboost"}:
        x = feature_builder.transform_numeric_matrix(frame, include_char_tfidf=include_char_tfidf)
    else:
        raise RuntimeError(
            f"Validation evaluator skips model type {model_type!r}; "
            "embedding/transformer scoring requires explicit CUDA review."
        )
    return predict_proba_positive(model, x, model_type)


def summarize_scores(
    name: str,
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    fixed_pred = (scores >= threshold).astype(int)
    best_threshold, best_f1 = best_macro_f1_threshold(y_true, scores)
    best_pred = (scores >= best_threshold).astype(int)
    return {
        "name": name,
        "rows": int(len(y_true)),
        "positive_rate_true": float(np.mean(y_true)),
        "score_mean": float(np.mean(scores)),
        "score_p10": float(np.quantile(scores, 0.10)),
        "score_p50": float(np.quantile(scores, 0.50)),
        "score_p90": float(np.quantile(scores, 0.90)),
        "fixed_threshold": float(threshold),
        "fixed_threshold_macro_f1": float(f1_score(y_true, fixed_pred, average="macro")),
        "fixed_threshold_positive_rate": float(np.mean(fixed_pred)),
        "best_threshold": float(best_threshold),
        "best_threshold_macro_f1": float(best_f1),
        "best_threshold_positive_rate": float(np.mean(best_pred)),
    }


def evaluate_artifacts(
    artifacts_dir: Path,
    validation_dir: Path,
    data_dir: Path,
    output_dir: Path,
    selected_splits: set[str] | None,
    max_rows: int,
) -> Path:
    artifacts_dir = Path(artifacts_dir).resolve()
    validation_dir = Path(validation_dir).resolve()
    data_dir = Path(data_dir).resolve()
    output_dir = Path(output_dir).resolve()
    tables = read_raw_tables(data_dir)
    manifest = load_manifest(artifacts_dir / "manifest.json")
    threshold = float(manifest["ensemble"]["threshold"])
    include_char_tfidf = bool(manifest.get("features", {}).get("char_tfidf_cosine", True))
    feature_builder = PairFeatureBuilder.load(artifacts_dir / "feature_builder.joblib")
    entries = manifest["models"]
    weights = np.asarray(manifest["ensemble"]["weights"], dtype=np.float32)
    weights = weights / weights.sum()
    loaded = [(entry, load_model(artifacts_dir, entry)) for entry in entries]

    split_reports: list[dict[str, Any]] = []
    for split_path in sorted(validation_dir.glob("*.parquet")):
        if selected_splits is not None and split_path.stem not in selected_splits:
            continue
        print(f"Loading split {split_path.stem} from {split_path}...", flush=True)
        pairs = pd.read_parquet(split_path)
        if max_rows > 0 and len(pairs) > max_rows:
            positives = pairs[pairs["label"].astype(int).eq(1)]
            negatives = pairs[pairs["label"].astype(int).eq(0)]
            pos_n = min(len(positives), max_rows // 2)
            neg_n = min(len(negatives), max_rows - pos_n)
            pairs = pd.concat(
                [
                    positives.sample(n=pos_n, random_state=42),
                    negatives.sample(n=neg_n, random_state=42),
                ],
                ignore_index=True,
            )
            print(f"Sampled split {split_path.stem} to rows={len(pairs):,}", flush=True)
        frame = join_pairs(
            pairs[["id", "term_id", "item_id", "label"]],
            tables.terms,
            tables.items,
            split_path.stem,
        )
        y_true = frame["label"].astype(int).to_numpy()
        model_scores = []
        model_reports = []
        for entry, model in loaded:
            print(f"Scoring {entry['name']} on {split_path.stem}...", flush=True)
            scores = score_model(entry, model, feature_builder, frame, include_char_tfidf)
            model_scores.append(scores)
            model_reports.append(summarize_scores(entry["name"], y_true, scores, threshold))
        ensemble_scores = np.average(np.vstack(model_scores), axis=0, weights=weights)
        split_reports.append(
            {
                "split": split_path.stem,
                "path": relpath(split_path),
                "ensemble": summarize_scores("ensemble", y_true, ensemble_scores, threshold),
                "models": model_reports,
            }
        )
        print(f"Evaluated {artifacts_dir.name} on {split_path.stem}: rows={len(frame):,}", flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "artifacts_dir": relpath(artifacts_dir),
        "evaluation_max_rows_per_split": int(max_rows),
        "manifest_threshold": threshold,
        "manifest_validation_macro_f1": manifest["ensemble"].get("validation_macro_f1"),
        "weights": weights.tolist(),
        "splits": split_reports,
    }
    suffix = f"_sample{max_rows}" if max_rows > 0 else ""
    output_path = output_dir / f"{artifacts_dir.name}_validation_eval{suffix}.json"
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    flat_rows: list[dict[str, Any]] = []
    for split_report in split_reports:
        split = split_report["split"]
        row = {"split": split, "model": "ensemble"}
        row.update(split_report["ensemble"])
        flat_rows.append(row)
        for model_report in split_report["models"]:
            row = {"split": split, "model": model_report["name"]}
            row.update(model_report)
            flat_rows.append(row)
    pd.DataFrame(flat_rows).to_csv(
        output_dir / f"{artifacts_dir.name}_validation_eval{suffix}.csv",
        index=False,
    )
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate existing artifacts on validation splits.")
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--validation-dir", type=Path, default=PROCESSED_DIR / "validation")
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR / "full_balanced_char")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "validation")
    parser.add_argument(
        "--splits",
        default="",
        help="Optional comma separated split stems, e.g. synthetic_val,hard_val.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=0,
        help="Optional stratified diagnostic sample size per split. 0 evaluates full splits.",
    )
    args = parser.parse_args()
    selected_splits = {part.strip() for part in args.splits.split(",") if part.strip()} or None

    output_path = evaluate_artifacts(
        artifacts_dir=args.artifacts_dir,
        validation_dir=args.validation_dir,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        selected_splits=selected_splits,
        max_rows=args.max_rows,
    )
    print(f"Validation evaluation written: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
