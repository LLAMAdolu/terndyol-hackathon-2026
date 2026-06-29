# Trendyol Datathon Pipeline

This repo implements the official competition schema from `docs/reference`.
The training pairs are positive-only, so the pipeline creates synthetic
negative examples and never uses `term_id` or `item_id` as semantic model
features.

## Data

Automatic download:

```bash
python download_data.py
```

If Kaggle credentials are unavailable, manually download the competition zip
and extract it into `data/raw` so these files exist:

- `items.csv`
- `terms.csv`
- `training_pairs.csv`
- `submission_pairs.csv`
- `sample_submission.csv`

Validate existing files only:

```bash
python download_data.py --check-only
```

## Weak Benchmark

The W0 baseline predicts `1` when query and product text share at least one
token. It is kept only as a benchmark and submission-format smoke test.

```bash
python run_word_overlap_baseline.py
```

## Train

Install core and optional model dependencies:

```bash
pip install -r requirements.txt
pip install -r requirements-optional.txt
```

For transformer fine-tuning or large embedding extraction on Windows + NVIDIA,
install a CUDA-enabled PyTorch wheel. For an RTX 4060 setup, start with:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
python scripts/check_gpu.py
```

If `torch.cuda.is_available()` is false, do not run transformer training or
large embedding extraction on CPU.

Train the full ensemble:

```bash
python train.py --models tfidf,lightgbm,catboost,embedding
```

The train split is grouped by `term_id`. Synthetic negatives include random,
same-category, sibling-category, TF-IDF hard, and attribute-conflict negatives.

## Predict

Chunked inference writes a validated Kaggle submission. The writer refuses to
save when row count, id set/order, integer predictions, or NaN checks fail.

```bash
python predict.py
```

Optional two-stage reranking for uncertain rows:

```bash
python predict.py --use-transformer-reranker --rerank-margin 0.05
```
