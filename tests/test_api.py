"""Web API tests: the endpoints used by the React app (in-memory Qdrant + fake LLM)."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from hr_assistant.api.main import app
from tests.test_ingestion import CV_V1, fake_llm
from tests.test_mcp import fake_env  # noqa: F401  (autouse fixture: index + processed dir)

client = TestClient(app)


def test_search_profile_and_static_page():
    assert client.get("/api/health").json()["candidates"] == 3
    top = client.post("/api/search", json={"query": "SQL Python"}).json()["results"][0]
    assert top["candidate_id"] == "101"
    assert client.get("/api/candidates/101").json()["years_experience"] == 6
    assert client.get("/api/candidates/999").status_code == 404
    assert client.get("/api/results").json()["meta"]["n_questions"] >= 50
    assert "<div id=\"root\">" in client.get("/").text


def test_ask_returns_citations_and_readable_errors(monkeypatch):
    import hr_assistant.rag.llm_client as llm_client

    monkeypatch.setattr(llm_client, "generate", lambda *_a, **_k: "Yes [101, experience]")
    body = client.post("/api/ask", json={"question": "Who knows SQL?"}).json()
    assert "[101, experience]" in body["answer"] and body["citations"]
    monkeypatch.setattr(llm_client, "generate", lambda *_a, **_k: 1 / 0)
    assert client.post("/api/ask", json={"question": "Who knows SQL?"}).status_code == 503


@pytest.mark.parametrize("name, status", [("new.docx", "added"), ("notes.txt", "error")])
def test_upload(tmp_path, monkeypatch, name, status):
    import docx

    import hr_assistant.rag.llm_client as llm_client

    monkeypatch.setattr(llm_client, "generate", fake_llm)
    monkeypatch.setattr("hr_assistant.config.PROCESSED_DIR", tmp_path / "cache")
    document = docx.Document()
    for line in CV_V1.splitlines():
        document.add_paragraph(line)
    document.save(tmp_path / "cv.docx")
    files = {"files": (name, (tmp_path / "cv.docx").read_bytes())}
    out = client.post("/api/upload", files=files, data={"category": "IT"}).json()
    assert out["results"][0]["status"] == status
    assert out["candidates"] == (4 if status == "added" else 3)
