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
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trendyol_datathon.constants import PROCESSED_DIR, RAW_DIR, SUBMISSIONS_DIR
from trendyol_datathon.data import iter_test_chunks, join_pairs, read_raw_tables, write_submission_checked
from trendyol_datathon.features_v2 import TfidfPairStack
from trendyol_datathon.models import best_macro_f1_threshold


def relpath(path: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError as exc:
        _ = exc
        return str(resolved)


def make_model(random_state: int) -> SGDClassifier:
    return SGDClassifier(
        loss="log_loss",
        penalty="elasticnet",
        alpha=3e-6,
        l1_ratio=0.03,
        class_weight="balanced",
        max_iter=10,
        tol=1e-4,
        random_state=random_state,
        n_jobs=-1,
        verbose=0,
    )


def fit_tfidf_model(train_frame: pd.DataFrame, y: np.ndarray, output_dir: Path, random_state: int) -> tuple[TfidfPairStack, SGDClassifier]:
    stack = TfidfPairStack(char_max_features=1_000_000, word_max_features=500_000, min_df=2)
    print(f"Fitting TF-IDF stack on rows={len(train_frame):,}", flush=True)
    stack.fit(train_frame)
    x_train = stack.transform(train_frame)
    print(f"Training SGD log-loss model: matrix_shape={x_train.shape}", flush=True)
    model = make_model(random_state)
    model.fit(x_train, y)
    output_dir.mkdir(parents=True, exist_ok=True)
    stack.save(output_dir / "tfidf_pair_stack.joblib")
    joblib.dump(model, output_dir / "sgd_logloss.joblib")
    return stack, model


def score_frame(stack: TfidfPairStack, model: SGDClassifier, frame: pd.DataFrame) -> np.ndarray:
    x = stack.transform(frame)
    return model.predict_proba(x)[:, 1].astype("float32")


def evaluate_splits(
    stack: TfidfPairStack,
    model: SGDClassifier,
    validation_dir: Path,
    tables: Any,
    manifest_threshold: float | None = None,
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
        scores = score_frame(stack, model, frame)
        best_threshold, best_f1 = best_macro_f1_threshold(y_true, scores)
        fixed_threshold = best_threshold if manifest_threshold is None else manifest_threshold
        fixed_pred = (scores >= fixed_threshold).astype(int)
        reports.append(
            {
                "split": split_path.stem,
                "rows": int(len(frame)),
                "true_positive_rate": float(np.mean(y_true)),
                "score_mean": float(np.mean(scores)),
                "score_p10": float(np.quantile(scores, 0.10)),
                "score_p50": float(np.quantile(scores, 0.50)),
                "score_p90": float(np.quantile(scores, 0.90)),
                "best_threshold": float(best_threshold),
                "best_macro_f1": float(best_f1),
                "best_positive_rate": float(np.mean(scores >= best_threshold)),
                "fixed_threshold": float(fixed_threshold),
                "fixed_macro_f1": float(f1_score(y_true, fixed_pred, average="macro")),
                "fixed_positive_rate": float(np.mean(fixed_pred)),
            }
        )
        print(
            f"Validation {split_path.stem}: best_f1={best_f1:.6f}, "
            f"best_threshold={best_threshold:.3f}",
            flush=True,
        )
    return reports


def choose_operating_threshold(reports: list[dict[str, Any]]) -> float:
    preferred = [row for row in reports if row["split"] in {"hard_val", "test_like_val"}]
    if not preferred:
        preferred = reports
    weighted = []
    for row in preferred:
        weight = 2.0 if row["split"] == "test_like_val" else 1.0
        weighted.extend([float(row["best_threshold"])] * int(weight))
    return float(np.median(weighted))


def predict_test(
    stack: TfidfPairStack,
    model: SGDClassifier,
    data_dir: Path,
    score_path: Path,
    chunksize: int,
) -> pd.DataFrame:
    score_path.parent.mkdir(parents=True, exist_ok=True)
    parts: list[pd.DataFrame] = []
    for chunk_no, chunk in enumerate(iter_test_chunks(data_dir, chunksize), start=1):
        scores = score_frame(stack, model, chunk)
        parts.append(
            pd.DataFrame(
                {
                    "id": chunk["id"].to_numpy(),
                    "term_id": chunk["term_id"].to_numpy(),
                    "score": scores,
                }
            )
        )
        print(f"TF-IDF v2 inference chunk {chunk_no}: rows={len(chunk):,}", flush=True)
    scored = pd.concat(parts, ignore_index=True)
    scored.to_parquet(score_path, index=False)
    return scored


def main() -> int:
    parser = argparse.ArgumentParser(description="Train strong char/word TF-IDF v2 model.")
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--train-pairs", type=Path, default=PROCESSED_DIR / "max_score_v2_ratio4" / "train_pairs.parquet")
    parser.add_argument("--validation-dir", type=Path, default=PROCESSED_DIR / "validation")
    parser.add_argument("--artifacts-dir", type=Path, default=ROOT / "artifacts" / "tfidf_v2")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR / "tfidf_v2")
    parser.add_argument("--output", type=Path, default=SUBMISSIONS_DIR / "submission_strong_char_tfidf_v2.csv")
    parser.add_argument("--chunksize", type=int, default=200_000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--skip-final", action="store_true")
    parser.add_argument("--skip-validation", action="store_true")
    args = parser.parse_args()

    start_time = time.time()
    tables = read_raw_tables(args.data_dir)
    train_pairs = pd.read_parquet(args.train_pairs)
    train_pairs["label"] = train_pairs["label"].astype(int)
    report: dict[str, Any] = {
        "train_pairs": relpath(args.train_pairs),
        "artifacts_dir": relpath(args.artifacts_dir),
        "processed_dir": relpath(args.processed_dir),
        "output": relpath(args.output),
        "random_state": args.random_state,
    }

    validation_reports: list[dict[str, Any]] = []
    threshold = 0.5
    if not args.skip_validation:
        validation_terms = set()
        for name in ["test_like_val.parquet", "hard_val.parquet", "term_group_val.parquet"]:
            path = args.validation_dir / name
            if path.exists():
                validation_terms.update(pd.read_parquet(path, columns=["term_id"])["term_id"].astype(str))
        fit_pairs = train_pairs[~train_pairs["term_id"].astype(str).isin(validation_terms)].reset_index(drop=True)
        print(
            f"Validation fit pairs after term holdout removal: {len(fit_pairs):,} "
            f"from original {len(train_pairs):,}",
            flush=True,
        )
        fit_frame = join_pairs(
            fit_pairs[["id", "term_id", "item_id", "label"]],
            tables.terms,
            tables.items,
            "tfidf_v2_validation_fit",
        )
        val_output_dir = args.artifacts_dir / "validation_model"
        val_stack, val_model = fit_tfidf_model(
            fit_frame,
            fit_frame["label"].astype(int).to_numpy(),
            val_output_dir,
            args.random_state,
        )
        validation_reports = evaluate_splits(val_stack, val_model, args.validation_dir, tables)
        threshold = choose_operating_threshold(validation_reports)
        report["validation_reports"] = validation_reports
        report["chosen_threshold_from_validation"] = threshold

    if args.skip_final:
        args.artifacts_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = args.artifacts_dir / "manifest.json"
        report["elapsed_seconds"] = float(time.time() - start_time)
        manifest_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Validation-only manifest written: {manifest_path}")
        return 0

    full_frame = join_pairs(
        train_pairs[["id", "term_id", "item_id", "label"]],
        tables.terms,
        tables.items,
        "tfidf_v2_full_fit",
    )
    final_output_dir = args.artifacts_dir / "final_model"
    final_stack, final_model = fit_tfidf_model(
        full_frame,
        full_frame["label"].astype(int).to_numpy(),
        final_output_dir,
        args.random_state,
    )
    score_path = args.processed_dir / "test_scores.parquet"
    scored = predict_test(final_stack, final_model, args.data_dir, score_path, args.chunksize)
    submission = scored[["id"]].copy()
    submission["prediction"] = (scored["score"] >= threshold).astype("int8")
    output = write_submission_checked(submission, tables.sample_submission, args.output)
    report.update(
        {
            "threshold": float(threshold),
            "score_path": relpath(score_path),
            "submission_path": relpath(output),
            "submission_rows": int(len(submission)),
            "submission_positive_rate": float(submission["prediction"].mean()),
            "elapsed_seconds": float(time.time() - start_time),
        }
    )
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.artifacts_dir / "manifest.json"
    manifest_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"TF-IDF v2 submission written: {output}")
    print(f"TF-IDF v2 manifest written: {manifest_path}")
    print(f"positive_rate={report['submission_positive_rate']:.6f}, threshold={threshold:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
