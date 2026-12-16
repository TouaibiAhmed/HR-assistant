"""Grounded answer generation: LLM answers only from retrieved CV evidence, with citations."""
from __future__ import annotations

from typing import Callable

from hr_assistant.retrieval.hybrid import CandidateResult, Filters, HybridRetriever

NOT_FOUND = "Not found in the CVs."

PROMPT = """You are an HR recruitment assistant. Answer the question ONLY using the evidence below.
Rules:
- Cite [candidate_id, section] after EVERY claim, e.g. [12345678, experience].
- Never use outside knowledge and never guess names or personal details.
- If the evidence does not answer the question, reply exactly: "not found in the CVs".
- Be concise.

Question: {question}

Evidence:
{evidence}

Answer:"""


def format_evidence(candidates: list[CandidateResult]) -> str:
    """Render evidence chunks as labelled blocks the LLM can cite."""
    blocks = []
    for c in candidates:
        for h in c.evidence:
            blocks.append(f"[{h.candidate_id}, {h.section}] (category: {c.category})\n{h.text}")
    return "\n\n".join(blocks)


def build_prompt(question: str, candidates: list[CandidateResult]) -> str:
    """Build the final grounded prompt."""
    return PROMPT.format(question=question, evidence=format_evidence(candidates))


def answer_question(question: str, retriever: HybridRetriever | None = None,
                    filters: Filters | None = None, top_candidates: int = 5,
                    llm: Callable[..., str] | None = None) -> dict:
    """Retrieve evidence and generate a cited answer; skips the LLM when nothing is retrieved."""
    retriever = retriever or HybridRetriever()
    candidates = retriever.search(question, filters, top_candidates=top_candidates)
    if not candidates:
        return {"question": question, "answer": NOT_FOUND, "candidates": []}
    if llm is None:
        from hr_assistant.rag.llm_client import generate as llm
    answer = llm(build_prompt(question, candidates)).strip()
    answer = answer.translate(str.maketrans("【】", "[]"))  # some models (gpt-oss) cite with these brackets
    return {"question": question, "answer": answer,
            "candidates": candidates}
