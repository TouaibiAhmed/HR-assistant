"""Select a 150-resume working subset (25 per category) with a fixed seed.

    python -m hr_assistant.ingestion.subset

Copies the PDFs to data/subset/ and writes data/subset/manifest.csv
(columns: candidate_id, category, pdf_path).
"""
from __future__ import annotations

import csv
import random
import shutil
from collections import Counter
from pathlib import Path

from hr_assistant import config

ROOT = config.ROOT
RAW_DIR = ROOT / "data" / "raw"
SUBSET_DIR = config.SUBSET_DIR
CATEGORIES = ["INFORMATION-TECHNOLOGY", "ENGINEERING", "HR", "FINANCE", "SALES", "DESIGNER"]
PER_CATEGORY = 25
SEED = 42


def find_pdf_dir(raw_dir: Path = RAW_DIR) -> Path:
    """Return the directory that contains one sub-folder per category."""
    for p in raw_dir.rglob(CATEGORIES[0]):
        if p.is_dir():
            return p.parent
    raise FileNotFoundError("Category folders not found; run python -m hr_assistant.ingestion.download first.")


def pick_pdfs(category_dir: Path, n: int, rng: random.Random) -> list[Path]:
    """Randomly pick n PDFs from a category folder (sorted first for determinism)."""
    pdfs = sorted(category_dir.glob("*.pdf"))
    if len(pdfs) < n:
        raise ValueError(f"{category_dir.name}: only {len(pdfs)} PDFs, need {n}")
    return rng.sample(pdfs, n)


def main() -> None:
    """Build the subset and the manifest."""
    pdf_root = find_pdf_dir()
    rng = random.Random(SEED)
    SUBSET_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    for cat in CATEGORIES:
        for pdf in pick_pdfs(pdf_root / cat, PER_CATEGORY, rng):
            dest = SUBSET_DIR / pdf.name
            shutil.copy2(pdf, dest)
            rows.append({"candidate_id": pdf.stem, "category": cat,
                         "pdf_path": dest.relative_to(ROOT).as_posix()})
    with (SUBSET_DIR / "manifest.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["candidate_id", "category", "pdf_path"])
        w.writeheader()
        w.writerows(rows)
    print(f"Selected {len(rows)} resumes")
    for cat, n in Counter(r["category"] for r in rows).items():
        print(f"  {cat:<25}{n}")


if __name__ == "__main__":
    main()
