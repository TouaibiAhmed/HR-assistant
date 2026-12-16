"""Ingest every CV listed in data/subset/manifest.csv.

    python -m hr_assistant.ingestion.ingest_all              # every CV
    python -m hr_assistant.ingestion.ingest_all --if_empty   # only if nothing is indexed yet

Resumable: LLM metadata is cached in data/processed/, so re-running only calls the LLM
for CVs that are still missing. Failures no longer abort the run, and the IDs that failed are
listed so you can simply run the script again.

Needs Qdrant running:  docker compose up -d   (dashboard: http://localhost:6333/dashboard)
"""
from __future__ import annotations

import csv
import logging
import sys
import time

from hr_assistant import config
from hr_assistant.ingestion.indexer import CVIndex
from hr_assistant.ingestion.pipeline import ingest_cv
from hr_assistant.rag.llm_client import RateLimitError

ROOT = config.ROOT
STOP_AFTER_QUOTA_ERRORS = 3  # consecutive quota failures = daily limit reached, stop calling the API


def main() -> None:
    """Run the ingestion pipeline over the subset and print a summary."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    with (ROOT / "data" / "subset" / "manifest.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    index = CVIndex()
    for attempt in range(15):  # Qdrant needs a few seconds after "docker compose up -d"
        try:
            index.ensure_collection()
            break
        except Exception as exc:  # noqa: BLE001
            if attempt == 14:
                raise SystemExit(f"Cannot reach Qdrant at {config.QDRANT_URL} ({type(exc).__name__}: {exc}).\n"
                                 "Start Docker Desktop, then run:  docker compose up -d")
            time.sleep(2)
    if "--if_empty" in sys.argv and index.count_chunks():
        print(f"{index.count_chunks()} CV passages already indexed.")
        return
    failed: list[tuple[str, str]] = []
    quota_streak = 0
    quota_stopped = False
    for i, row in enumerate(rows, 1):
        cid = row["candidate_id"]
        cached = (config.PROCESSED_DIR / f"{cid}.json").exists()
        if quota_stopped and not cached:
            failed.append((cid, "skipped: LLM quota reached"))
            continue
        try:
            res = ingest_cv(ROOT / row["pdf_path"], cid, row["category"],
                            index=index)
            print(f"[{i}/{len(rows)}] {cid}: {res['added']} chunks{' (cached metadata)' if cached else ''}")
            quota_streak = 0
        except RateLimitError as exc:
            quota_streak += 1
            failed.append((cid, str(exc)))
            print(f"[{i}/{len(rows)}] {cid} FAILED (rate limit): {exc}")
            if quota_streak >= STOP_AFTER_QUOTA_ERRORS:
                quota_stopped = True
                print("Quota seems exhausted: indexing remaining CVs that already have cached metadata only.")
        except Exception as exc:  # noqa: BLE001
            failed.append((cid, f"{type(exc).__name__}: {exc}"))
            print(f"[{i}/{len(rows)}] {cid} FAILED: {type(exc).__name__}: {exc}")

    n_processed = len(list(config.PROCESSED_DIR.glob("*.json")))
    print("\n===== SUMMARY =====")
    print(f"CVs with metadata : {n_processed}/{len(rows)}")
    print(f"Qdrant collection : {index.collection} ({config.QDRANT_URL})")
    print(f"Chunks in Qdrant  : {index.count_chunks()} (dense + BM25 sparse vectors)")
    print(f"Candidates        : {len(index.candidate_ids())}")
    if failed:
        print(f"Failed / skipped  : {len(failed)}  -> run this script again to resume")
        for cid, reason in failed[:15]:
            print(f"  - {cid}: {reason[:150]}")
    else:
        print("All CVs ingested.")


if __name__ == "__main__":
    main()
