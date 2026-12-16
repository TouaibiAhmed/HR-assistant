"""Hybrid retrieval tests (fake embedder, no model download)."""
from __future__ import annotations

import pytest

from hr_assistant.ingestion.sectioner import Chunk
from hr_assistant.rag.answer import NOT_FOUND, answer_question, build_prompt
from hr_assistant.retrieval.hybrid import ChunkHit, Filters, HybridRetriever, group_by_candidate, rerank
from tests.test_ingestion import FakeReranker, make_index


@pytest.fixture
def retriever():
    idx = make_index()
    data = [("1", "IT", 6, ["SQL", "Python"], "Wrote complex SQL queries and managed databases"),
            ("2", "IT", 1, ["Java"], "Developed Java microservices"),
            ("3", "HR", 8, ["Recruiting"], "Led recruiting and onboarding programs")]
    for cid, cat, yrs, skills, text in data:
        idx.add_chunks([Chunk("experience", 0, text)],
                       {"candidate_id": cid, "category": cat, "years_experience": yrs, "skills": skills})
    return HybridRetriever(idx)


def test_search_ranks_sql_candidate_first(retriever):
    res = retriever.search("SQL queries")
    assert res[0].candidate_id == "1" and len(res[0].evidence) <= 3


def test_filters(retriever):
    assert {r.candidate_id for r in retriever.search("experience", Filters(category="HR"))} == {"3"}
    assert {r.candidate_id for r in retriever.search("experience", Filters(min_years_experience=5))} == {"1", "3"}
    assert {r.candidate_id for r in retriever.search("experience", Filters(required_skill="java"))} == {"2"}
    assert retriever.search("experience", Filters(required_skill="cobol")) == []


def test_answer_prompt_and_not_found(retriever):
    calls = []
    res = answer_question("SQL?", retriever, llm=lambda p, **k: calls.append(p) or "Yes [1, experience]")
    assert "[1, experience]" in calls[0] and res["answer"].startswith("Yes")
    res = answer_question("SQL?", retriever, llm=lambda p, **k: "Yes 【1, experience】")
    assert res["answer"] == "Yes [1, experience]"
    empty = answer_question("x", retriever, Filters(required_skill="cobol"), llm=lambda p, **k: 1 / 0)
    assert empty["answer"] == NOT_FOUND


def test_reingest_and_section_listing(retriever):
    idx = retriever.index
    assert idx.count_chunks() == 3 and idx.candidate_ids() == {"1", "2", "3"}
    assert idx.delete_candidate("2") == 1 and idx.count_chunks("2") == 0
    assert idx.sections("1") == ["experience"]


def test_dense_and_sparse_modes(retriever):
    sparse = retriever.search_chunks("SQL queries", mode="sparse")
    assert [h.candidate_id for h in sparse] == ["1"]  # sparse only returns matching chunks
    assert len(retriever.search_chunks("SQL queries", mode="dense")) == 3


def test_rerank_reorders_by_cross_encoder_score():
    hits = [ChunkHit("a", "1", "s", "java services", 0.9), ChunkHit("b", "2", "s", "sql queries", 0.1)]
    out = rerank("sql queries", hits, FakeReranker())
    assert [h.chunk_id for h in out] == ["b", "a"] and out[0].score == 2.0


def test_retriever_with_reranker(retriever):
    r = HybridRetriever(retriever.index, use_reranker=True, reranker=FakeReranker())
    res = r.search("recruiting onboarding")
    assert res[0].candidate_id == "3" and res[0].score == 2.0
    assert retriever.use_reranker is False  # off unless RERANK=1
