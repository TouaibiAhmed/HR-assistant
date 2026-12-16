"""Fail (exit 1) if the fine-tuning data leaks evaluation material.

    python scripts/check_finetune_leakage.py

Checks data/finetune/pairs.jsonl against data/finetune/split.json and the evaluation questions
(questions_draft.json + questions.json):
* every line is exactly {"query", "positive", "negative", "candidate_id"} with non-empty strings;
* no evaluation question text appears in any field (exact, contained, or a near-duplicate query);
* no TEST candidate appears: not as candidate_id, not as a positive/negative chunk of a TEST
  candidate, not as a TEST candidate id inside the text;
* the split itself is sound: train/test disjoint; eval candidates outside TEST are protected like TEST.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.finetuning.data import (  # noqa: E402
    PAIR_KEYS, PAIRS_PATH, eval_question_texts, forced_test_candidates, load_chunks,
    load_eval_questions, load_split, normalize)

NEAR_DUPLICATE_JACCARD = 0.8
MAX_REPORTED = 20


def jaccard(a: str, b: str) -> float:
    """Word-set Jaccard similarity of two normalized strings."""
    sa, sb = set(a.split()), set(b.split())
    return len(sa & sb) / len(sa | sb) if sa and sb else 0.0


def find_problems() -> tuple[list[str], int]:
    """Return (list of problems, number of pairs checked)."""
    problems: list[str] = []
    split = load_split()
    train, test = set(split["train"]), set(split["test"])
    questions = load_eval_questions()
    q_texts = eval_question_texts(questions)

    if train & test:
        problems.append(f"split: {len(train & test)} candidates are in both train and test")
    # The split was made from the draft questions; review later made a few more candidates answers to
    # narrow questions. Those are protected exactly like TEST: no pair may use them in any way.
    late = forced_test_candidates(questions) - test
    if late:
        print(f"Note: {len(late)} evaluation candidates are outside TEST and are checked as TEST: {sorted(late)}")
    test = test | late

    if not PAIRS_PATH.exists():
        problems.append(f"{PAIRS_PATH} does not exist")
        return problems, 0

    test_chunk_texts = {c["text"].strip() for c in load_chunks() if c["candidate_id"] in test}
    n = 0
    for lineno, line in enumerate(PAIRS_PATH.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        n += 1
        where = f"pairs.jsonl line {lineno}"
        try:
            pair = json.loads(line)
        except json.JSONDecodeError:
            problems.append(f"{where}: invalid JSON")
            continue
        if not isinstance(pair, dict) or tuple(sorted(pair)) != tuple(sorted(PAIR_KEYS)):
            problems.append(f"{where}: keys must be exactly {list(PAIR_KEYS)}")
            continue
        if not all(isinstance(pair[k], str) and pair[k].strip() for k in PAIR_KEYS):
            problems.append(f"{where}: every field must be a non-empty string")
            continue

        if pair["candidate_id"] in test:
            problems.append(f"{where}: candidate_id {pair['candidate_id']} is a TEST candidate")
        elif pair["candidate_id"] not in train:
            problems.append(f"{where}: candidate_id {pair['candidate_id']} is not in the TRAIN split")
        for field in ("positive", "negative"):
            if pair[field].strip() in test_chunk_texts:
                problems.append(f"{where}: {field} is a chunk of a TEST candidate")
        joined = " ".join(pair[k] for k in ("query", "positive", "negative"))
        leaked_ids = [c for c in test if c in joined]
        if leaked_ids:
            problems.append(f"{where}: TEST candidate id(s) in text: {leaked_ids}")

        nq = normalize(pair["query"])
        norm_fields = [normalize(pair[k]) for k in ("query", "positive", "negative")]
        for qt in q_texts:
            if any(qt in f for f in norm_fields):
                problems.append(f"{where}: contains evaluation question {qt!r}")
            elif jaccard(nq, qt) >= NEAR_DUPLICATE_JACCARD:
                problems.append(f"{where}: query {pair['query']!r} near-duplicates evaluation question {qt!r}")
    return problems, n


def main() -> int:
    """Print the result; return 1 if there is any leak or format problem."""
    problems, n = find_problems()
    if problems:
        print(f"LEAK CHECK FAILED: {len(problems)} problem(s) in {n} pairs")
        for p in problems[:MAX_REPORTED]:
            print("  -", p)
        if len(problems) > MAX_REPORTED:
            print(f"  ... and {len(problems) - MAX_REPORTED} more")
        return 1
    print(f"Leak check passed: {n} pairs, no evaluation question or TEST candidate found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
