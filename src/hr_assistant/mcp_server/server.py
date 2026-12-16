"""MCP server exposing the HR CV search / RAG pipeline as tools (FastMCP, stdio transport).

Run:  python -m hr_assistant.mcp_server.server
Every tool returns plain JSON-serializable dicts and never returns personal identifiers:
candidates are referred to only by their anonymized numeric candidate_id, and any e-mail
address or URL that slipped through ingestion-time anonymization is masked again here.
"""
from __future__ import annotations

import json
import logging
import os
import re
import sys
import threading
from pathlib import Path
from typing import Any

# Make the package importable when launched as a script (e.g. by Claude Desktop / MCP Inspector).
SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mcp.server.fastmcp import FastMCP  # noqa: E402

from hr_assistant import config  # noqa: E402
from hr_assistant.ingestion.anonymizer import EMAIL_RE, URL_RE  # noqa: E402
from hr_assistant.rag.answer import answer_question  # noqa: E402
from hr_assistant.retrieval.hybrid import CandidateResult, Filters, HybridRetriever  # noqa: E402

# stdout carries the MCP protocol, so all logging must go to stderr.
logging.basicConfig(stream=sys.stderr, level=logging.WARNING)

mcp = FastMCP("hr-cv-assistant")

PROCESSED_DIR: Path = config.PROCESSED_DIR
PROFILE_FIELDS = ("category", "years_experience", "skills", "degree_level", "languages", "job_titles")
CANDIDATE_ID_RE = re.compile(r"^\d{1,20}$")
MAX_TOP_K = 20
MAX_EVIDENCE_CHARS = 600

_retriever: HybridRetriever | None = None
_retriever_lock = threading.Lock()


def get_retriever() -> HybridRetriever:
    """Lazily build one shared retriever (loading the embedding model is slow)."""
    global _retriever
    with _retriever_lock:
        if _retriever is None:
            _retriever = HybridRetriever()
        return _retriever


def warm_up() -> None:
    """Load the dense + BM25 sparse models and open the Qdrant collection up front."""
    try:
        get_retriever().warm_up()
    except Exception:
        logging.getLogger(__name__).exception("warm-up failed (tools will retry lazily)")


def scrub(text: str) -> str:
    """Defense in depth: mask any e-mail or URL left in text returned to the client."""
    return URL_RE.sub("[URL]", EMAIL_RE.sub("[EMAIL]", text or ""))


def _clamp_k(top_k: int) -> int:
    return max(1, min(int(top_k), MAX_TOP_K))


def _serialize(results: list[CandidateResult]) -> list[dict[str, Any]]:
    """Convert retriever results to JSON-safe dicts with up to 3 evidence chunks each."""
    out = []
    for rank, r in enumerate(results, start=1):
        out.append({
            "rank": rank,
            "candidate_id": r.candidate_id,
            "score": round(float(r.score), 5),
            "category": r.category,
            "evidence": [{"section": h.section, "text": scrub(h.text)[:MAX_EVIDENCE_CHARS]}
                         for h in r.evidence[:3]],
        })
    return out


@mcp.tool()
def search_candidates(query: str, min_years: int = 0, category: str | None = None,
                      top_k: int = 5) -> dict[str, Any]:
    """Search anonymized CVs with hybrid (BM25 + semantic) retrieval in Qdrant.

    Args:
        query: Free-text need, e.g. "Python developer with SQL and AWS".
        min_years: Only keep candidates with at least this many years of experience (0 = no filter).
        category: Optional CV category filter, e.g. "ENGINEERING", "HR", "INFORMATION-TECHNOLOGY".
        top_k: Number of candidates to return (1-20).

    Returns:
        {"query", "filters", "results": [{rank, candidate_id, score, category,
        evidence: [{section, text}] (top 3)}]}. Scores are RRF-fused; higher is better.
    """
    filters = Filters(min_years_experience=max(0, int(min_years)) or None,
                      category=category.strip().upper() if category and category.strip() else None)
    results = get_retriever().search(query, filters, top_candidates=_clamp_k(top_k), n_evidence=3)
    return {"query": query,
            "filters": {"min_years": filters.min_years_experience or 0, "category": filters.category},
            "results": _serialize(results)}


@mcp.tool()
def get_candidate_profile(candidate_id: str) -> dict[str, Any]:
    """Return the structured, anonymized profile of one candidate.

    Args:
        candidate_id: Numeric anonymized id as returned by the search tools, e.g. "10030015".

    Returns:
        {"candidate_id", "category", "years_experience", "skills", "degree_level",
        "languages", "job_titles", "sections": [indexed CV section names]} or {"error": ...}.
        No names, contact details or other personal identifiers are included.
    """
    cid = str(candidate_id).strip()
    if not CANDIDATE_ID_RE.match(cid):
        return {"error": "candidate_id must be numeric", "candidate_id": cid}
    path = PROCESSED_DIR / f"{cid}.json"
    if not path.is_file():
        return {"error": "candidate not found", "candidate_id": cid}
    meta = json.loads(path.read_text(encoding="utf-8"))
    profile: dict[str, Any] = {"candidate_id": cid}
    profile.update({k: meta.get(k) for k in PROFILE_FIELDS})
    try:
        sections = get_retriever().index.sections(cid)
    except Exception:  # index unavailable: still return metadata
        sections = []
    profile["sections"] = sections
    return profile


@mcp.tool()
def match_job_description(job_description: str, top_k: int = 5) -> dict[str, Any]:
    """Rank candidates against a full job description (paste the JD text).

    Args:
        job_description: The job posting / requirements text.
        top_k: Number of candidates to return (1-20).

    Returns:
        {"results": [{rank, candidate_id, score, category, evidence: [{section, text}]}]}
        where evidence are the CV passages that best match the JD.
    """
    results = get_retriever().search(job_description, None, top_candidates=_clamp_k(top_k), n_evidence=3)
    return {"results": _serialize(results)}


@mcp.tool()
def ask_hr_assistant(question: str) -> dict[str, Any]:
    """Answer an HR question grounded only in retrieved CV evidence.

    Args:
        question: e.g. "Which candidates have led teams in finance?"

    Returns:
        {"question", "answer", "citations": [{candidate_id, section}]}. The answer cites
        evidence as [candidate_id, section]; it says "not found in the CVs" when unsupported.
    """
    res = answer_question(question, get_retriever())
    citations = [{"candidate_id": c.candidate_id, "section": h.section}
                 for c in res["candidates"] for h in c.evidence]
    return {"question": question, "answer": scrub(res["answer"]), "citations": citations}


def main() -> None:
    # The embedding model is already cached locally; skip Hugging Face network checks
    # (they made cold start ~60s). Set HF_HUB_OFFLINE=0 to allow downloading.
    cached = (config.ROOT / "models" / "fastembed_cache").is_dir()  # BM25 files downloaded once
    os.environ.setdefault("HF_HUB_OFFLINE", "1" if cached else "0")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", os.environ["HF_HUB_OFFLINE"])
    # Warm up in the MAIN thread before serving: on Windows, first-importing torch/scipy native
    # DLLs from a worker thread while the stdio loop runs deadlocks (tool calls hang forever).
    warm_up()
    mcp.run()  # stdio transport


if __name__ == "__main__":
    main()
