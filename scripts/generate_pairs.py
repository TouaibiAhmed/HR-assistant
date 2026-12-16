"""Generate (query, positive, hard negative) triplets from TRAIN candidates' chunks.

    python scripts/generate_pairs.py            # all remaining train chunks
    python scripts/generate_pairs.py --limit 5  # only 5 chunks (quick test)

* For each chunk of a TRAIN candidate (from Qdrant) the LLM (src/rag/llm_client.py, which
  handles Groq rate limits) writes 2-3 short, paraphrased recruiter-style search queries.
* Hard negative per query: the BM25 top-ranked chunk from a DIFFERENT candidate. Negatives
  are taken from TRAIN candidates only, so no TEST CV text ends up in the data.
* Resumable: pairs are appended to data/finetune/pairs.jsonl and finished chunk ids to
  data/finetune/pairs_progress.jsonl; re-running skips chunks already done.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.finetuning.data import (  # noqa: E402
    PAIRS_PATH, PROGRESS_PATH, eval_question_texts, load_chunks, load_eval_questions,
    load_split, normalize)
from src.ingestion.indexer import tokenize  # noqa: E402
from src.rag.llm_client import RateLimitError, generate  # noqa: E402

MIN_CHUNK_CHARS = 80      # shorter chunks carry too little to write a query for
MAX_COPIED_NGRAM = 4      # a query sharing 4+ consecutive words with the chunk is a copy, drop it
STOP_AFTER_QUOTA_ERRORS = 3

PROMPT = """You create training data for a CV search engine used by recruiters.

Below is one chunk of a candidate's CV (section: {section}).
Write {n} different short search queries (3 to 12 words each) that a recruiter could type
into the search engine and for which THIS chunk is a good answer.

Rules:
- Paraphrase: use synonyms, job-title or skill-level wording, never copy 3 or more consecutive words from the chunk.
- Focus on concrete, distinguishing facts in the chunk (skills, tools, roles, degrees, domains, years, languages),
  so the query fits this chunk better than a random CV.
- Write like a recruiter: e.g. "backend developer with cloud deployment experience", "accountant who handled payroll".
- No personal names, companies' contact details, or placeholders.
- Use the language the chunk is written in.
- If the chunk has no useful information (only contact info, noise, headings), return an empty list.

Return JSON only: {{"queries": ["...", "..."]}}

CV chunk:
\"\"\"
{text}
\"\"\"
"""


def parse_queries(raw: str) -> list[str]:
    """Extract the list of queries from the LLM output (tolerates text around the JSON)."""
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return []
    try:
        queries = json.loads(match.group(0)).get("queries", [])
    except (json.JSONDecodeError, AttributeError):
        return []
    return [q.strip() for q in queries if isinstance(q, str) and q.strip()]


def copies_chunk(query: str, chunk_text: str, n: int = MAX_COPIED_NGRAM) -> bool:
    """True if the query shares n consecutive words with the chunk."""
    q, c = normalize(query).split(), " " + normalize(chunk_text) + " "
    return any(f" {' '.join(q[i:i + n])} " in c for i in range(len(q) - n + 1))


class HardNegativeFinder:
    """In-memory BM25 over all indexed chunks; returns the best-ranked chunk of another TRAIN candidate."""

    def __init__(self, train: set[str]) -> None:
        from rank_bm25 import BM25Okapi

        from src.finetuning.data import load_chunks

        chunks = load_chunks()
        if not chunks:
            raise SystemExit("The Qdrant collection is empty. Run scripts/ingest_all.py first.")
        self.docs = [c["text"] for c in chunks]
        self.cands = [c["candidate_id"] for c in chunks]
        self.bm25 = BM25Okapi([tokenize(d) for d in self.docs])
        self.train = train

    def find(self, query: str, candidate_id: str, positive: str) -> str | None:
        """Top BM25 chunk for the query that belongs to another TRAIN candidate."""
        scores = self.bm25.get_scores(tokenize(query))
        for i in sorted(range(len(scores)), key=lambda i: scores[i], reverse=True):
            if scores[i] <= 0:
                return None
            if (self.cands[i] != candidate_id and self.cands[i] in self.train
                    and self.docs[i].strip() != positive.strip()):
                return self.docs[i]
        return None


def read_done() -> set[str]:
    """Chunk ids already processed (from the progress file)."""
    if not PROGRESS_PATH.exists():
        return set()
    done = set()
    for line in PROGRESS_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            done.add(json.loads(line)["chunk_id"])
    return done


def read_existing_pairs() -> set[tuple[str, str]]:
    """(query, positive) already written, so a crash between the two appends can't duplicate pairs."""
    if not PAIRS_PATH.exists():
        return set()
    out = set()
    for line in PAIRS_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            p = json.loads(line)
            out.add((p["query"], p["positive"]))
    return out


def main() -> None:
    """Generate pairs for every remaining TRAIN chunk."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--limit", type=int, default=0, help="process at most N chunks (0 = all)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    split = load_split()
    train, test = set(split["train"]), set(split["test"])
    if train & test:
        raise SystemExit("split.json is invalid: a candidate is in both train and test.")
    question_texts = eval_question_texts(load_eval_questions())
    chunks = [c for c in load_chunks() if c["candidate_id"] in train]
    done = read_done()
    existing = read_existing_pairs()
    todo = [c for c in chunks if c["id"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(chunks)} train chunks, {len(done)} already done, processing {len(todo)}")

    negatives = HardNegativeFinder(train)
    PAIRS_PATH.parent.mkdir(parents=True, exist_ok=True)
    written = dropped_copy = no_negative = 0
    quota_streak = 0
    for n, chunk in enumerate(todo, 1):
        status = "ok"
        if len(chunk["text"].strip()) < MIN_CHUNK_CHARS:
            queries, status = [], "too_short"
        else:
            try:
                raw = generate(PROMPT.format(section=chunk["section"], n="2 or 3",
                                             text=chunk["text"]), json_mode=True)
                quota_streak = 0
            except RateLimitError as exc:
                quota_streak += 1
                print(f"Rate limit on {chunk['id']}: {exc}")
                if quota_streak >= STOP_AFTER_QUOTA_ERRORS:
                    print("LLM quota seems exhausted; stopping. Re-run later to resume.")
                    break
                continue
            except Exception as exc:  # noqa: BLE001 - keep going, the chunk is retried next run
                print(f"LLM error on {chunk['id']}: {exc}")
                continue
            queries = parse_queries(raw)[:3]

        lines = []
        for q in dict.fromkeys(queries):  # dedupe, keep order
            if copies_chunk(q, chunk["text"]):
                dropped_copy += 1
                continue
            if normalize(q) in question_texts or (q, chunk["text"]) in existing:
                continue
            neg = negatives.find(q, chunk["candidate_id"], chunk["text"])
            if neg is None:
                no_negative += 1
                continue
            lines.append(json.dumps({"query": q, "positive": chunk["text"], "negative": neg,
                                     "candidate_id": chunk["candidate_id"]}, ensure_ascii=False))
            existing.add((q, chunk["text"]))
        with PAIRS_PATH.open("a", encoding="utf-8") as f:
            f.writelines(line + "\n" for line in lines)
        with PROGRESS_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"chunk_id": chunk["id"], "pairs": len(lines), "status": status}) + "\n")
        written += len(lines)
        if n % 25 == 0:
            print(f"  {n}/{len(todo)} chunks, {written} pairs so far")

    total = len(read_existing_pairs())
    remaining = len([c for c in chunks if c["id"] not in read_done()])
    print(f"Generated {written} pairs this run "
          f"(dropped {dropped_copy} copied queries, {no_negative} without a BM25 negative).")
    print(f"Total pairs in {PAIRS_PATH}: {total}. Train chunks remaining: {remaining}.")


if __name__ == "__main__":
    main()
