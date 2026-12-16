"""Unit tests for candidate-level retrieval metrics."""
from __future__ import annotations

import pytest

from hr_assistant.eval.metrics import dedupe, mean, recall_at_k, reciprocal_rank


def test_recall_basic():
    assert recall_at_k(["a", "x", "b", "y"], {"a", "b"}, 2) == pytest.approx(0.5)
    assert recall_at_k(["a", "x", "b", "y"], {"a", "b"}, 3) == pytest.approx(1.0)


def test_recall_denominator_capped_at_k():
    relevant = {f"r{i}" for i in range(20)}
    ranked = ["r0", "r1", "r2", "r3", "r4", "x"]
    assert recall_at_k(ranked, relevant, 5) == pytest.approx(1.0)
    assert recall_at_k(ranked, relevant, 10) == pytest.approx(5 / 10)


def test_recall_fewer_relevant_than_k():
    assert recall_at_k(["x", "a", "y"], {"a"}, 10) == pytest.approx(1.0)
    assert recall_at_k(["x", "y"], {"a", "b"}, 10) == 0.0


def test_recall_ignores_duplicates():
    # Chunk-level ranking: "a" appears twice but counts once and does not use up a slot.
    assert recall_at_k(["a", "a", "b"], {"a", "b"}, 2) == pytest.approx(1.0)


def test_recall_short_ranking_and_errors():
    assert recall_at_k([], {"a"}, 5) == 0.0
    with pytest.raises(ValueError):
        recall_at_k(["a"], set(), 5)
    with pytest.raises(ValueError):
        recall_at_k(["a"], {"a"}, 0)


def test_reciprocal_rank():
    assert reciprocal_rank(["a", "b"], {"a"}) == 1.0
    assert reciprocal_rank(["x", "y", "b"], {"a", "b"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x", "x", "b"], {"b"}) == pytest.approx(1 / 2)
    assert reciprocal_rank(["x"], {"a"}) == 0.0
    with pytest.raises(ValueError):
        reciprocal_rank(["a"], [])


def test_helpers():
    assert dedupe(["b", "a", "b", "c", "a"]) == ["b", "a", "c"]
    assert mean([]) == 0.0
    assert mean([1, 0, 0.5]) == pytest.approx(0.5)


def test_evaluate_end_to_end(tmp_path):
    """run_eval over a tiny fake index: three modes, per-type breakdown, markdown report."""
    from hr_assistant import config
    from hr_assistant.eval.retrieval import MODES, Corpus, evaluate, to_markdown
    from hr_assistant.ingestion.sectioner import Chunk
    from tests.test_ingestion import FakeEmbedder, FakeReranker, make_index

    idx = make_index()
    for cid, text in [("1", "Wrote complex SQL queries"), ("2", "Java microservices"),
                      ("3", "Recruiting and onboarding")]:
        idx.add_chunks([Chunk("experience", 0, text)], {"candidate_id": cid, "skills": []})
    corpus = Corpus(config.EMBEDDING_MODEL, index=idx, reranker=FakeReranker())
    assert corpus.index is idx  # production model -> production collection
    other = Corpus("some/finetuned-model", index=idx, embedding=FakeEmbedder())
    assert other.index.collection.startswith("test__eval_") and other.index.count_chunks() == 3
    questions = [{"id": "q1", "question": "SQL queries", "type": "skill_lookup", "relevant_candidates": ["1"]},
                 {"id": "q2", "question": "recruiting", "type": "paraphrased", "relevant_candidates": ["3"]}]
    res = evaluate(corpus, questions, pool=10)
    assert res["summary"]["bm25"]["overall"] == {"n": 2, "recall@5": 1.0, "recall@10": 1.0, "mrr": 1.0}
    assert set(res["summary"]["hybrid"]["by_type"]) == {"skill_lookup", "paraphrased"}
    assert res["summary"]["hybrid_rerank"]["overall"]["mrr"] == 1.0
    assert len(res["per_question"]) == 2 * len(MODES)
    res["meta"] = {"run_name": "t", "timestamp": "now", "model": "m", "n_questions": 2,
                   "n_chunks": 3, "n_candidates": 3, "pool": 10}
    md = to_markdown(res)
    assert "| hybrid |" in md and "## MRR by question type" in md
