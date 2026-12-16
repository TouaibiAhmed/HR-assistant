"""Ingestion tests: update semantics, anonymization and sectioning."""
from __future__ import annotations

import hashlib
import json
import re

import pytest
from langchain_core.embeddings import Embeddings
from langchain_qdrant import SparseEmbeddings, SparseVector

from hr_assistant.ingestion.anonymizer import anonymize
from hr_assistant.ingestion.indexer import CVIndex
from hr_assistant.ingestion.pipeline import ingest_cv
from hr_assistant.ingestion.sectioner import chunk_words, section_and_chunk

CV_V1 = """Jane Doe
jane.doe@mail.com  +33 6 12 34 56 78
Summary
Backend engineer with Python experience.
Experience
Built APIs for 5 years.
Skills
Python, SQL, Docker
"""
CV_V2 = CV_V1.replace("Docker", "Kubernetes") + "Education\nMSc Computer Science\n"


class FakeEmbedder(Embeddings):
    """Deterministic hash-based dense embedder (no model download)."""

    def embed_documents(self, texts):
        return [[b / 255 + 0.01 for b in hashlib.sha256(t.encode()).digest()[:8]] for t in texts]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


class FakeSparse(SparseEmbeddings):
    """Bag-of-words sparse encoder standing in for FastEmbed BM25 (no model download)."""

    @staticmethod
    def _encode(text):
        counts = {}
        for tok in re.findall(r"\w+", text.lower()):
            idx = int(hashlib.md5(tok.encode()).hexdigest()[:7], 16)
            counts[idx] = counts.get(idx, 0.0) + 1.0
        return SparseVector(indices=list(counts), values=list(counts.values()))

    def embed_documents(self, texts):
        return [self._encode(t) for t in texts]

    def embed_query(self, text):
        return self._encode(text)


class FakeReranker:
    """Cross-encoder stand-in: score = number of query words found in the chunk."""

    def score(self, query, texts):
        words = set(re.findall(r"\w+", query.lower()))
        return [float(len(words & set(re.findall(r"\w+", t.lower())))) for t in texts]


def make_index(name: str = "test") -> CVIndex:
    """In-memory Qdrant collection with the fake dense + sparse encoders."""
    return CVIndex(name, path=":memory:", embedding=FakeEmbedder(), sparse_embedding=FakeSparse())


def fake_llm(prompt: str, json_mode: bool = False) -> str:
    return json.dumps({"years_experience": 5, "skills": ["Python"], "degree_level": "master",
                       "languages": ["English"], "job_titles": ["Engineer"]})


@pytest.fixture
def index():
    return make_index()


def _ingest(tmp_path, monkeypatch, index, text):
    monkeypatch.setattr("hr_assistant.config.PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr("hr_assistant.ingestion.metadata_extractor.config.PROCESSED_DIR", tmp_path / "processed")
    cv = tmp_path / "cv.txt"
    cv.write_text(text, encoding="utf-8")
    return ingest_cv(cv, "42", "IT", index=index, llm=fake_llm, refresh_metadata=True)


def test_reingest_does_not_duplicate(tmp_path, monkeypatch, index):
    first = _ingest(tmp_path, monkeypatch, index, CV_V1)
    n1 = index.count_chunks("42")
    second = _ingest(tmp_path, monkeypatch, index, CV_V1)
    assert index.count_chunks("42") == n1 == first["added"]
    assert second["deleted"] == n1


def test_reingest_replaces_old_content(tmp_path, monkeypatch, index):
    _ingest(tmp_path, monkeypatch, index, CV_V1)
    _ingest(tmp_path, monkeypatch, index, CV_V2)
    docs = " ".join(r["text"] for r in index.scroll())
    assert "Kubernetes" in docs and "Docker" not in docs


def test_anonymizer_removes_pii():
    res = anonymize(CV_V1)
    assert "jane.doe@mail.com" not in res.text and "12 34 56" not in res.text
    assert "Jane Doe" not in res.text
    assert res.removed["email"] == 1 and res.removed["phone"] == 1 and res.removed["name"] == 1


def test_sections_and_french_headings():
    secs = {c.section for c in section_and_chunk("Expérience\nDev\nCompétences\nPython\nFormation\nMaster")}
    assert secs == {"experience", "skills", "education"}


def test_long_section_is_chunked_with_overlap():
    chunks = chunk_words(" ".join(f"w{i}" for i in range(900)), 400, 50)
    assert len(chunks) == 3 and chunks[1].split()[0] == "w350"
