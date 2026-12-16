"""Shared helpers for building the embedding fine-tuning dataset (split, pairs, leak check)."""
from __future__ import annotations

import json
import re
from pathlib import Path

from src import config

FINETUNE_DIR = config.ROOT / "data" / "finetune"
SPLIT_PATH = FINETUNE_DIR / "split.json"
PAIRS_PATH = FINETUNE_DIR / "pairs.jsonl"
PROGRESS_PATH = FINETUNE_DIR / "pairs_progress.jsonl"

EVAL_DIR = config.ROOT / "data" / "evaluation"
# The draft is the superset of everything that can end up in the final file; the final
# file (written by scripts/review_questions.py) may contain edited wording, so read both.
QUESTION_FILES = [EVAL_DIR / "questions_draft.json", EVAL_DIR / "questions.json"]

# Candidates of questions with at most this many relevant candidates are forced into TEST.
# Broad questions ("Which candidates know SQL?") list up to 21 people and together cover
# 145/150 candidates, so forcing all of them would leave almost nothing to train on.
NARROW_QUESTION_MAX_RELEVANT = 5

PAIR_KEYS = ("query", "positive", "negative", "candidate_id")


def load_eval_questions() -> list[dict]:
    """Return the questions of every existing question file (draft + reviewed)."""
    questions: list[dict] = []
    found = False
    for path in QUESTION_FILES:
        if path.exists():
            found = True
            questions.extend(json.loads(path.read_text(encoding="utf-8")))
    if not found:
        raise SystemExit(f"No evaluation questions found ({', '.join(str(p) for p in QUESTION_FILES)}).")
    return questions


def eval_question_texts(questions: list[dict]) -> set[str]:
    """Normalized text of every evaluation question."""
    return {normalize(q["question"]) for q in questions if q.get("question")}


def forced_test_candidates(questions: list[dict]) -> set[str]:
    """Candidates that must be in TEST: those relevant to a narrow evaluation question."""
    forced: set[str] = set()
    for q in questions:
        relevant = q.get("relevant_candidates") or []
        if 0 < len(relevant) <= NARROW_QUESTION_MAX_RELEVANT:
            forced.update(str(c) for c in relevant)
    return forced


def load_chunks() -> list[dict]:
    """All chunks in Qdrant as {id, text, candidate_id, section}, sorted by id."""
    from src.ingestion.indexer import CVIndex

    return [{"id": r["chunk_id"], "text": r["text"], "candidate_id": str(r["metadata"]["candidate_id"]),
             "section": r["metadata"].get("section", "")} for r in CVIndex().scroll()]


def load_split() -> dict:
    """Read data/finetune/split.json."""
    if not SPLIT_PATH.exists():
        raise SystemExit(f"{SPLIT_PATH} not found. Run: python scripts/make_split.py")
    return json.loads(SPLIT_PATH.read_text(encoding="utf-8"))


def normalize(text: str) -> str:
    """Lowercase, strip punctuation and collapse whitespace (for text comparisons)."""
    return " ".join(re.findall(r"\w+", text.lower()))
