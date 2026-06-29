# Max Score Plan

Current reliable local reference:

- `artifacts/full_balanced_char/manifest.json`
- local Macro-F1: `0.8470599854692655`
- known public LB reference from user report: about `0.74`

Main diagnosis:

- The old local validation is inflated by synthetic negatives.
- The sampled hard/test-like diagnostics are near the public LB range.
- Candidate file order is not a useful leak signal.
- Candidate count is a useful distribution signal and should be modeled, not only post-processed.

Score-improvement path:

1. Build train candidates with the same retrieval shape as test: for each train query, retrieve top-N item candidates from the full catalog.
2. Treat non-positive top-N candidates as hard negatives, with false-negative-risk filtering.
3. Cache the same retrieval score/rank/count features for `submission_pairs.csv`.
4. Train a term-group rank-aware GBM/CatBoost model using retrieval rank, retrieval score, candidate count, and lexical/category/brand/gender/number features.
5. Validate on candidate-style term splits, not easy synthetic splits.
6. Ensemble the new ranker with `full_balanced_char` only after the ranker proves useful on hard/test-like diagnostics.
7. Add multilingual embedding features and cross-encoder reranking only after the ranker pipeline is stable, because those steps are GPU/time expensive.

Active implementation:

- `scripts/build_retrieval_candidates.py`
  - builds top-100 train retrieval candidates
  - writes vectorizer artifact
  - writes test retrieval pair feature cache
- `scripts/train_retrieval_ranker.py`
  - builds train/test numeric feature caches
  - trains GPU LightGBM/CatBoost ranker
  - validates by term-group candidate split
  - writes validated submission with `sample_submission.csv` checks

Immediate next run after retrieval cache completes:

```powershell
.\.venv\Scripts\python.exe scripts\train_retrieval_ranker.py --models lightgbm --skip-final
```

If validation is meaningfully better than the hard/test-like baseline, run:

```powershell
.\.venv\Scripts\python.exe scripts\train_retrieval_ranker.py --models lightgbm --refit-full
```
