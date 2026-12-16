"""Download the Kaggle resume dataset into data/raw/.

    python -m hr_assistant.ingestion.download

Credentials (if Kaggle asks for them): create an API token at
https://www.kaggle.com/settings -> "Create New Token", then either
  * save kaggle.json to %USERPROFILE%\\.kaggle\\kaggle.json, or
  * set KAGGLE_USERNAME and KAGGLE_KEY in your .env / environment.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from hr_assistant import config

DATASET = "snehaanbhawal/resume-dataset"
RAW_DIR = config.ROOT / "data" / "raw"


def download(dataset: str = DATASET) -> Path:
    """Download the dataset with kagglehub and return the cache path."""
    import kagglehub

    return Path(kagglehub.dataset_download(dataset))


def copy_to_raw(src: Path, dst: Path = RAW_DIR) -> None:
    """Copy downloaded files into the project's raw data directory."""
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst, dirs_exist_ok=True)


def main() -> None:
    """Entry point."""
    try:
        cache = download()
    except Exception as exc:  # noqa: BLE001
        print(f"Download failed: {exc}\nSee the credentials note at the top of this file.")
        raise SystemExit(1)
    copy_to_raw(cache)
    print(f"Dataset copied from {cache} to {RAW_DIR}")


if __name__ == "__main__":
    main()
