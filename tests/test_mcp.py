"""MCP server tool tests: call each tool function directly (fake embedder + fake LLM, no network)."""
from __future__ import annotations

import json

import pytest

from hr_assistant.ingestion.sectioner import Chunk
from hr_assistant.mcp_server import server
from hr_assistant.retrieval.hybrid import HybridRetriever
from tests.test_ingestion import make_index

PII_EMAIL = "jane.doe@example.com"


@pytest.fixture(autouse=True)
def fake_env(tmp_path, monkeypatch):
    idx = make_index()
    data = [("101", "INFORMATION-TECHNOLOGY", 6, ["SQL", "Python"],
             [("experience", "Wrote complex SQL queries and Python ETL pipelines"),
              ("skills", f"SQL Python Airflow contact {PII_EMAIL}")]),
            ("102", "INFORMATION-TECHNOLOGY", 1, ["Java"], [("experience", "Developed Java microservices")]),
            ("103", "HR", 8, ["Recruiting"], [("experience", "Led recruiting and onboarding programs")])]
    processed = tmp_path / "processed"
    processed.mkdir()
    for cid, cat, yrs, skills, chunks in data:
        meta = {"candidate_id": cid, "category": cat, "years_experience": yrs, "skills": skills,
                "degree_level": "master", "languages": ["English"], "job_titles": ["Engineer"]}
        idx.add_chunks([Chunk(sec, i, text) for i, (sec, text) in enumerate(chunks)], meta)
        (processed / f"{cid}.json").write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setattr(server, "_retriever", HybridRetriever(idx))
    monkeypatch.setattr(server, "PROCESSED_DIR", processed)


def _assert_no_pii(obj):
    dumped = json.dumps(obj)  # also proves the output is JSON-serializable
    assert PII_EMAIL not in dumped


def test_search_candidates_ranks_and_returns_evidence():
    out = server.search_candidates("SQL queries Python", top_k=3)
    _assert_no_pii(out)
    top = out["results"][0]
    assert top["candidate_id"] == "101" and top["rank"] == 1
    assert 1 <= len(top["evidence"]) <= 3
    assert {"section", "text"} <= set(top["evidence"][0])
    assert isinstance(top["score"], float)


def test_search_candidates_filters():
    hr = server.search_candidates("experience", category="hr")
    assert {r["candidate_id"] for r in hr["results"]} == {"103"}
    senior = server.search_candidates("experience", min_years=5)
    assert {r["candidate_id"] for r in senior["results"]} == {"101", "103"}


def test_get_candidate_profile():
    p = server.get_candidate_profile("101")
    _assert_no_pii(p)
    assert p["skills"] == ["SQL", "Python"] and p["years_experience"] == 6
    assert p["sections"] == ["experience", "skills"]
    assert set(p) == {"candidate_id", *server.PROFILE_FIELDS, "sections"}


def test_get_candidate_profile_errors():
    assert "error" in server.get_candidate_profile("999")
    assert "error" in server.get_candidate_profile("../secrets")


def test_match_job_description():
    out = server.match_job_description("We need a recruiter to run onboarding programs", top_k=2)
    _assert_no_pii(out)
    assert out["results"][0]["candidate_id"] == "103" and len(out["results"]) <= 2


def test_ask_hr_assistant(monkeypatch):
    import hr_assistant.rag.llm_client as llm_client

    prompts = []
    monkeypatch.setattr(llm_client, "generate",
                        lambda p, **k: prompts.append(p) or f"Candidate writes SQL [101, experience] {PII_EMAIL}")
    out = server.ask_hr_assistant("Who knows SQL?")
    _assert_no_pii(out)
    assert "[101, experience]" in out["answer"] and "[EMAIL]" in out["answer"]
    assert {"candidate_id": "101", "section": "experience"} in out["citations"]
    assert "Who knows SQL?" in prompts[0]
