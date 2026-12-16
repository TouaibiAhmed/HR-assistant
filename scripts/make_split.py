"""Split candidates 70/30 (train/test) by candidate_id for embedding fine-tuning.

    python scripts/make_split.py

* Candidates relevant to a narrow evaluation question (<= NARROW_QUESTION_MAX_RELEVANT
  relevant candidates, in questions_draft.json and/or questions.json) are forced into TEST.
* TEST is then topped up at random (seed 42) to 30% of all candidates.
* Writes data/finetune/split.json.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.finetuning.data import (  # noqa: E402
    FINETUNE_DIR, NARROW_QUESTION_MAX_RELEVANT, QUESTION_FILES, SPLIT_PATH,
    forced_test_candidates, load_chunks, load_eval_questions)

SEED = 42
TEST_RATIO = 0.30


def main() -> None:
    """Build and save the candidate split."""
    candidates = sorted({c["candidate_id"] for c in load_chunks()})
    if not candidates:
        raise SystemExit("Qdrant has no chunks. Start Qdrant (docker compose up -d) and run scripts/ingest_all.py first.")
    forced = forced_test_candidates(load_eval_questions())
    unknown = forced - set(candidates)
    forced &= set(candidates)

    n_test = round(len(candidates) * TEST_RATIO)
    if len(forced) > n_test:
        print(f"WARNING: {len(forced)} candidates are forced into TEST (> {n_test} = 30%); "
              "TEST will be larger than 30%.")
    rest = [c for c in candidates if c not in forced]
    random.Random(SEED).shuffle(rest)
    fill = rest[:max(0, n_test - len(forced))]
    test = sorted(forced | set(fill))
    train = sorted(set(candidates) - set(test))

    FINETUNE_DIR.mkdir(parents=True, exist_ok=True)
    split = {
        "seed": SEED, "test_ratio": TEST_RATIO,
        "rule": (f"candidates relevant to an evaluation question with <= {NARROW_QUESTION_MAX_RELEVANT} "
                 "relevant candidates are forced into test; test is then filled at random to 30%"),
        "question_files": [p.relative_to(ROOT).as_posix() for p in QUESTION_FILES if p.exists()],
        "forced_test": sorted(forced), "train": train, "test": test,
    }
    SPLIT_PATH.write_text(json.dumps(split, indent=2), encoding="utf-8")
    print(f"{len(candidates)} candidates -> train {len(train)}, test {len(test)} "
          f"({len(forced)} forced by eval questions, {len(fill)} random)")
    if unknown:
        print(f"Note: {len(unknown)} eval candidates are not in Qdrant: {sorted(unknown)}")
    print(f"Saved {SPLIT_PATH}")


if __name__ == "__main__":
    main()
