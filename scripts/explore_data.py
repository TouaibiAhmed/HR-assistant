"""Explore the raw resume dataset: categories, CSV columns, PDF layout, examples."""
from __future__ import annotations

import csv
import random
import sys
from collections import Counter
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def find_csv(raw_dir: Path = RAW_DIR) -> Path:
    """Return the first CSV file found under raw_dir."""
    csvs = sorted(raw_dir.rglob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSV under {raw_dir}. Run scripts/download_data.py first.")
    return csvs[0]


def load_rows(path: Path) -> list[dict[str, str]]:
    """Load the CSV into a list of dict rows."""
    csv.field_size_limit(sys.maxsize)
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def print_folder_layout(raw_dir: Path = RAW_DIR, max_files: int = 3) -> None:
    """Print each directory with its PDF count and a few sample file names."""
    dirs = [raw_dir, *sorted(p for p in raw_dir.rglob("*") if p.is_dir())]
    for d in dirs:
        pdfs = sorted(d.glob("*.pdf"))
        rel = d.relative_to(raw_dir).as_posix()
        extra = f"  e.g. {[p.name for p in pdfs[:max_files]]}" if pdfs else ""
        print(f"  {rel}/  ({len(pdfs)} PDFs){extra}")


def main() -> None:
    """Print the dataset summary."""
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    csv_path = find_csv()
    rows = load_rows(csv_path)
    cols = list(rows[0].keys())
    print(f"CSV: {csv_path.relative_to(RAW_DIR).as_posix()}  rows={len(rows)}")
    print("\n== CSV columns ==")
    print(cols)
    print("\n== Resumes per category ==")
    for cat, n in sorted(Counter(r["Category"] for r in rows).items()):
        print(f"  {cat:<25}{n}")
    print("\n== PDF folder layout ==")
    print_folder_layout()
    print("\n== 2 example resumes ==")
    for r in random.Random(42).sample(rows, 2):
        print(f"\n--- ID={r['ID']} category={r['Category']} ---")
        print(r["Resume_str"][:1200])


if __name__ == "__main__":
    main()
