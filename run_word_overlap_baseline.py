from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from trendyol_datathon.constants import RAW_DIR, SUBMISSIONS_DIR
from trendyol_datathon.data import iter_test_chunks, read_raw_tables, write_submission_checked
from trendyol_datathon.text import overlap_count


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the weak W0 word-overlap baseline.")
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output", type=Path, default=SUBMISSIONS_DIR / "w0_word_overlap.csv")
    parser.add_argument("--chunksize", type=int, default=250_000)
    parser.add_argument("--min-token-len", type=int, default=2)
    parser.add_argument("--min-overlap", type=int, default=1)
    args = parser.parse_args()

    tables = read_raw_tables(args.data_dir)
    parts: list[pd.DataFrame] = []
    for chunk_no, chunk in enumerate(iter_test_chunks(args.data_dir, args.chunksize), start=1):
        overlap = np.fromiter(
            (
                overlap_count(query, product, min_len=args.min_token_len)
                for query, product in zip(chunk["query"], chunk["product_text"])
            ),
            dtype=np.int32,
            count=len(chunk),
        )
        pred = (overlap >= args.min_overlap).astype("int8")
        parts.append(pd.DataFrame({"id": chunk["id"].to_numpy(), "prediction": pred}))
        print(f"Processed chunk {chunk_no}: rows={len(chunk):,}")

    submission = pd.concat(parts, ignore_index=True)
    output = write_submission_checked(submission, tables.sample_submission, args.output)
    print(f"W0 baseline submission written: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
