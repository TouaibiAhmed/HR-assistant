"""Answer evaluation tests (fake retriever data + fake LLM, no network)."""
from __future__ import annotations

import json

import pytest

from hr_assistant.eval import generation as ge
from hr_assistant.rag.llm_client import RateLimitError
from hr_assistant.retrieval.hybrid import CandidateResult, ChunkHit

HITS = [ChunkHit("1::experience::0", "101", "experience", "Wrote SQL queries", 1.0)]
CANDIDATES = [CandidateResult("101", 1.0, "IT", HITS)]


class FakeRetriever:
    def search(self, *_args, **_kwargs):
        return CANDIDATES


def test_score_answer():
    answer = "Candidates:\n- 101 wrote SQL queries [101, experience]\n- 102 knows SQL very well [102, skills]"
    s = ge.score_answer(answer, CANDIDATES, ["101", "103"])
    assert s["citation_validity"] == pytest.approx(0.5)   # 102 was never retrieved
    assert s["citation_coverage"] == 1.0
    assert s["candidate_precision"] == pytest.approx(0.5)
    assert s["candidate_recall"] == pytest.approx(0.5)


def test_uncited_claims_lower_coverage():
    assert ge.citation_coverage("101 wrote SQL [101, experience]\nThe others are weaker") == pytest.approx(0.5)


def test_refusals():
    assert ge.is_refusal("Not found in the CVs.")
    assert not ge.is_refusal("Haskell is not found in the CVs, but 101 knows SQL [101, skills]")
    assert ge.score_answer("not found in the CVs", CANDIDATES, ["101"])["candidate_recall"] == 0.0


def test_run_resumes_after_rate_limit(tmp_path, monkeypatch):
    questions = [{"id": "q1", "type": "skill_lookup", "question": "Who knows SQL?", "verified": True,
                  "relevant_candidates": ["101"]}]
    path = tmp_path / "questions.json"
    path.write_text(json.dumps(questions), encoding="utf-8")
    monkeypatch.setattr(ge, "QUESTIONS_PATH", path)
    monkeypatch.setattr(ge, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(ge, "UNANSWERABLE", ["Who is a pilot?"])
    calls, quota = [], [True]

    def llm(prompt, json_mode=False):
        calls.append(prompt)
        if json_mode:
            return '{"claims": 2, "supported": 1, "relevance": 5}'
        if "pilot" in prompt:
            if quota[0]:
                raise RateLimitError("daily quota")
            return "not found in the CVs"
        return "101 wrote SQL queries [101, experience]"

    assert ge.main([], FakeRetriever(), llm) == 1          # stopped by the quota, q1 is saved
    quota[0] = False
    before = len(calls)
    assert ge.main([], FakeRetriever(), llm) == 0          # only the missing question is asked
    assert len(calls) == before + 1
    s = json.loads((tmp_path / "generation.json").read_text(encoding="utf-8"))["summary"]
    assert s["overall"]["faithfulness"] == 0.5 and s["overall"]["relevance"] == 1.0
    assert s["refusal_accuracy"] == 1.0 and s["false_refusal_rate"] == 0.0
    assert "| faithfulness | 0.500 |" in (tmp_path / "generation.md").read_text(encoding="utf-8")
