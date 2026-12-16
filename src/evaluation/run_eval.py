"""Candidate-level retrieval evaluation over the verified questions (Qdrant).

    python -m src.evaluation.run_eval --run_name baseline
    python -m src.evaluation.run_eval --run_name finetuned --model models/hr-e5-finetuned

Runs every question with verified=true from data/evaluation/questions.json in three modes,
each one a LangChain QdrantVectorStore retrieval mode (like the course lab 15bis):

* vector  - RetrievalMode.DENSE  over all chunks with --model
* bm25    - RetrievalMode.SPARSE (FastEmbed Qdrant/bm25 + IDF), matching chunks only
* hybrid  - RetrievalMode.HYBRID: Qdrant RRF (k=60) of the top --pool dense and sparse chunks
* hybrid_rerank - the same --pool hybrid chunks reranked by a cross-encoder (course lab 16)

Chunk rankings are turned into candidate rankings by first appearance (= best chunk).
Reports Recall@5, Recall@10 and MRR overall and per question type and writes
results/<run_name>.json and results/<run_name>.md.

When --model is the model the production collection was built with, that collection is used.
Any other model (e.g. a fine-tuned checkpoint) gets its own Qdrant collection
"<collection>__eval_<hash>" with the same chunks re-embedded, so production is never touched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from src import config
from src.evaluation.metrics import dedupe, mean, recall_at_k, reciprocal_rank
from src.ingestion.indexer import CVIndex
from src.retrieval.hybrid import RRF_K, HybridRetriever

QUESTIONS_PATH = config.ROOT / "data" / "evaluation" / "questions.json"
RESULTS_DIR = config.ROOT / "results"
MODES = ("vector", "bm25", "hybrid", "hybrid_rerank")
QDRANT_MODE = {"vector": "dense", "bm25": "sparse", "hybrid": "hybrid", "hybrid_rerank": "hybrid"}
KS = (5, 10)


# ---------------------------------------------------------------------- data
def load_verified(path: Path) -> list[dict]:
    """Load questions and keep only verified ones with at least one relevant candidate."""
    if not path.exists():
        raise SystemExit(f"{path} not found. Review questions first: "
                         "streamlit run scripts/review_questions.py")
    questions = json.loads(path.read_text(encoding="utf-8"))
    verified = [q for q in questions if q.get("verified") is True and q.get("relevant_candidates")]
    if not verified:
        raise SystemExit(f"No verified questions in {path} ({len(questions)} total).")
    return verified


def eval_collection_name(base: str, model: str, chunk_ids: list[str]) -> str:
    """Stable collection name for (model, corpus) so re-runs reuse the embedded copy."""
    digest = hashlib.sha1(("\x1f".join([model] + chunk_ids)).encode("utf-8")).hexdigest()[:10]
    return f"{base}__eval_{digest}"


class Corpus:
    """The indexed chunks plus a Qdrant collection embedded with the model under evaluation."""

    def __init__(self, model: str, index: CVIndex | None = None, embedding=None, reranker=None) -> None:
        self.model = model
        prod = index or CVIndex()
        records = prod.scroll()
        if not records:
            raise SystemExit("The Qdrant collection is empty. Run the ingestion first "
                             "(docker compose up -d, then python scripts/ingest_all.py).")
        self.ids = [r["chunk_id"] for r in records]
        self.cand = sorted({r["metadata"]["candidate_id"] for r in records})
        if model == config.EMBEDDING_MODEL and embedding is None:
            self.index = prod
        else:
            if embedding is None:
                from src.retrieval.embedder import dense_embeddings
                embedding = dense_embeddings(model)
            self.index = CVIndex(eval_collection_name(prod.collection, model, self.ids),
                                 client=prod.client, embedding=embedding, sparse_embedding=prod.sparse)
            if self.index.count_chunks() != len(records):
                print(f"Embedding {len(records)} chunks with {model} into Qdrant collection "
                      f"{self.index.collection} ...", flush=True)
                self.index.drop()
                self.index.add_records(records)
        self.retriever = HybridRetriever(self.index, use_reranker=False, reranker=reranker)

    def rank_candidates(self, query: str, mode: str, pool: int) -> list[str]:
        k = pool if mode.startswith("hybrid") else len(self.ids)  # single modes rank every chunk
        hits = self.retriever.search_chunks(query, k=k, mode=QDRANT_MODE[mode],
                                            use_reranker=mode == "hybrid_rerank")
        return dedupe(h.candidate_id for h in hits)


# ------------------------------------------------------------------- scoring
def score(ranked: list[str], relevant: list[str]) -> dict[str, float]:
    out = {f"recall@{k}": recall_at_k(ranked, relevant, k) for k in KS}
    out["mrr"] = reciprocal_rank(ranked, relevant)
    return out


def aggregate(rows: list[dict]) -> dict[str, float]:
    keys = [f"recall@{k}" for k in KS] + ["mrr"]
    return {"n": len(rows), **{k: round(mean(r[k] for r in rows), 4) for k in keys}}


def evaluate(corpus: Corpus, questions: list[dict], pool: int, keep: int = 10) -> dict:
    per_question, summary = [], {}
    for mode in MODES:
        rows, by_type = [], defaultdict(list)
        for q in questions:
            ranked = corpus.rank_candidates(q["question"], mode, pool)
            s = score(ranked, q["relevant_candidates"])
            row = {"mode": mode, "id": q["id"], "type": q["type"], **s,
                   "n_relevant": len(q["relevant_candidates"]), "top": ranked[:keep]}
            rows.append(row)
            by_type[q["type"]].append(row)
        per_question.extend(rows)
        summary[mode] = {"overall": aggregate(rows),
                         "by_type": {t: aggregate(r) for t, r in sorted(by_type.items())}}
    return {"summary": summary, "per_question": per_question}


# ------------------------------------------------------------------- reports
def to_markdown(result: dict) -> str:
    meta, summary = result["meta"], result["summary"]
    lines = [f"# Retrieval evaluation: {meta['run_name']}", "",
             f"- Date: {meta['timestamp']}",
             f"- Embedding model: `{meta['model']}`",
             f"- Verified questions: {meta['n_questions']} · chunks: {meta['n_chunks']} · "
             f"candidates: {meta['n_candidates']}",
             f"- Vector DB: Qdrant (`{meta.get('collection', '')}`) · dense + FastEmbed `{meta.get('sparse_model', '')}`",
             f"- Hybrid: Qdrant RRF (k={RRF_K}) over top {meta['pool']} chunks per retriever",
             f"- hybrid_rerank: the same {meta['pool']} chunks reranked by `{meta.get('rerank_model', '')}`",
             "- Metrics are candidate-level. Recall@k = hits in top k / min(k, #relevant).", "",
             "## Overall", "", "| Mode | Recall@5 | Recall@10 | MRR |", "|---|---:|---:|---:|"]
    for mode in MODES:
        o = summary[mode]["overall"]
        lines.append(f"| {mode} | {o['recall@5']:.3f} | {o['recall@10']:.3f} | {o['mrr']:.3f} |")
    types = sorted({t for m in MODES for t in summary[m]["by_type"]})
    for metric in ("recall@5", "recall@10", "mrr"):
        label = {"recall@5": "Recall@5", "recall@10": "Recall@10", "mrr": "MRR"}[metric]
        lines += ["", f"## {label} by question type", "",
                  "| Type | n | " + " | ".join(MODES) + " |", "|---|---:|" + "---:|" * len(MODES)]
        for t in types:
            n = summary[MODES[0]]["by_type"][t]["n"]
            vals = " | ".join(f"{summary[m]['by_type'][t][metric]:.3f}" for m in MODES)
            lines.append(f"| {t} | {n} | {vals} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run_name", required=True, help="Output name: results/<run_name>.json/.md")
    ap.add_argument("--model", default=config.EMBEDDING_MODEL,
                    help="Embedding model name or local path (default: %(default)s)")
    ap.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    ap.add_argument("--pool", type=int, default=50,
                    help="Chunks per retriever fed to RRF in hybrid mode (default: %(default)s)")
    args = ap.parse_args(argv)
    if not re.fullmatch(r"[\w.-]+", args.run_name):
        ap.error("--run_name may only contain letters, digits, '_', '-' and '.'")

    questions = load_verified(args.questions)
    t0 = time.time()
    corpus = Corpus(args.model)
    result = evaluate(corpus, questions, args.pool)
    result["meta"] = {
        "run_name": args.run_name, "model": args.model,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "questions_file": str(args.questions), "n_questions": len(questions),
        "n_chunks": len(corpus.ids), "n_candidates": len(corpus.cand),
        "vector_db": "qdrant", "collection": corpus.index.collection, "sparse_model": config.SPARSE_MODEL,
        "rerank_model": config.RERANK_MODEL,
        "pool": args.pool, "rrf_k": RRF_K, "seconds": round(time.time() - t0, 1),
    }
    result = {"meta": result.pop("meta"), **result}

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path, md_path = RESULTS_DIR / f"{args.run_name}.json", RESULTS_DIR / f"{args.run_name}.md"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    md = to_markdown(result)
    md_path.write_text(md, encoding="utf-8")
    print(md)
    print(f"Saved {json_path.relative_to(config.ROOT)} and {md_path.relative_to(config.ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
