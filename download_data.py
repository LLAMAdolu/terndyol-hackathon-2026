from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

MANUAL_INSTRUCTION = (
    "Kaggle’dan competition data dosyasını manuel indir. Zip içeriğini "
    "project/data/raw/ klasörüne çıkar. Son durumda data/raw altında "
    "items.csv, terms.csv, training_pairs.csv, submission_pairs.csv ve "
    "sample_submission.csv dosyaları bulunmalıdır."
)

from trendyol_datathon.constants import COMPETITION_SLUG, RAW_DIR

try:
    from trendyol_datathon.data import (
        DataValidationError,
        mark_data_ready,
        raw_file_report,
        require_raw_files,
    )
except ModuleNotFoundError as exc:
    IMPORT_ERROR = exc

    class DataValidationError(RuntimeError):
        pass

else:
    IMPORT_ERROR = None


def run_command(command: list[str]) -> None:
    completed = subprocess.run(command, text=True)
    if completed.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(command)}")


def has_kaggle_credentials() -> bool:
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    candidates = []
    if os.environ.get("KAGGLE_CONFIG_DIR"):
        candidates.append(Path(os.environ["KAGGLE_CONFIG_DIR"]) / "kaggle.json")
    candidates.append(Path.home() / ".kaggle" / "kaggle.json")
    return any(path.exists() for path in candidates)


def extract_zips(data_dir: Path) -> None:
    zip_paths = sorted(data_dir.glob("*.zip"))
    if not zip_paths:
        raise RuntimeError(f"No zip file found in {data_dir.resolve()} after download.")
    for zip_path in zip_paths:
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(data_dir)


def print_file_report(data_dir: Path) -> None:
    for filename, rows, cols in raw_file_report(data_dir):
        print(f"{filename}: rows={rows:,} columns={cols}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and validate Kaggle data.")
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--competition", default=COMPETITION_SLUG)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only validate existing files; do not call Kaggle.",
    )
    args = parser.parse_args()

    data_dir = args.data_dir
    data_dir.mkdir(parents=True, exist_ok=True)

    try:
        if IMPORT_ERROR is not None:
            raise RuntimeError(
                "Python dependency is missing. Run: pip install -r requirements.txt. "
                f"Original error: {IMPORT_ERROR}"
            )

        if args.check_only:
            require_raw_files(data_dir)
            print_file_report(data_dir)
            flag = mark_data_ready(data_dir)
            print(f"Data ready flag created: {flag}")
            return 0

        if shutil.which("kaggle") is None:
            raise RuntimeError("Kaggle CLI is not installed or not on PATH.")
        if not has_kaggle_credentials():
            raise RuntimeError("Kaggle API credentials were not found.")
        if args.competition != COMPETITION_SLUG:
            raise RuntimeError(
                f"Unexpected competition slug: {args.competition}. "
                f"Expected: {COMPETITION_SLUG}"
            )

        run_command(["kaggle", "competitions", "files", "-c", args.competition])
        run_command(
            [
                "kaggle",
                "competitions",
                "download",
                "-c",
                args.competition,
                "-p",
                str(data_dir),
            ]
        )
        extract_zips(data_dir)
        require_raw_files(data_dir)
        print_file_report(data_dir)
        flag = mark_data_ready(data_dir)
        print(f"Data ready flag created: {flag}")
        return 0
    except (RuntimeError, DataValidationError, zipfile.BadZipFile) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        print(MANUAL_INSTRUCTION, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
