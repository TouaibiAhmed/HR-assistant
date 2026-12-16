"""Hybrid retrieval with Qdrant: dense + BM25 sparse search fused by Reciprocal Rank Fusion.

Uses LangChain's QdrantVectorStore with RetrievalMode.HYBRID (course lab 15bis): Qdrant runs the
dense and the sparse query as prefetches and fuses them with RRF (k=60). Metadata filters
(category, minimum years, required skill) are Qdrant payload filters on metadata.<key>.
Optionally a cross-encoder reranks the fused chunks (course lab 16): it reads the query and each
chunk together and gives a relevance score, which is more precise than comparing two vectors.
Chunks are then grouped per candidate (score = best chunk) with the top evidence chunks.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src import config
from src.ingestion.indexer import CVIndex

RRF_K = config.RRF_K


@dataclass
class Filters:
    """Optional metadata filters applied before ranking."""

    min_years_experience: int | None = None
    category: str | None = None
    required_skill: str | None = None


@dataclass
class ChunkHit:
    """A retrieved chunk with its score (RRF score in hybrid mode)."""

    chunk_id: str
    candidate_id: str
    section: str
    text: str
    score: float
    category: str = ""


@dataclass
class CandidateResult:
    """A candidate with its best score and top evidence chunks."""

    candidate_id: str
    score: float
    category: str
    evidence: list[ChunkHit] = field(default_factory=list)


def rrf_fuse(rankings: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    """Reference RRF: score(id) = sum over lists of 1 / (k + rank). Qdrant applies the same formula."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return scores


def group_by_candidate(hits: list[ChunkHit], n_evidence: int = 3) -> list[CandidateResult]:
    """Group chunks by candidate (score = best chunk) and keep the top n_evidence chunks."""
    groups: dict[str, list[ChunkHit]] = {}
    for h in hits:
        groups.setdefault(h.candidate_id, []).append(h)
    results = []
    for cid, chunks in groups.items():
        chunks.sort(key=lambda h: h.score, reverse=True)
        results.append(CandidateResult(cid, chunks[0].score, chunks[0].category, chunks[:n_evidence]))
    return sorted(results, key=lambda r: r.score, reverse=True)


def build_filter(filters: Filters | None, index: CVIndex):
    """Translate Filters into a Qdrant Filter.

    Returns None (no filter), a models.Filter, or False when no candidate can match
    (e.g. a required skill nobody has).
    """
    from qdrant_client import models

    if not filters:
        return None
    must = []
    if filters.category:
        must.append(models.FieldCondition(key="metadata.category",
                                          match=models.MatchValue(value=filters.category)))
    if filters.min_years_experience:
        must.append(models.FieldCondition(key="metadata.years_experience",
                                          range=models.Range(gte=int(filters.min_years_experience))))
    skill = (filters.required_skill or "").strip().lower()
    if skill:  # substring match on the extracted skills ("sql" matches "SQL Server")
        rows = index.scroll(models.Filter(must=must) if must else None, with_text=False)
        allowed = sorted({r["metadata"]["candidate_id"] for r in rows
                          if any(skill in s.lower() for s in r["metadata"].get("skills", []))})
        if not allowed:
            return False
        must.append(models.FieldCondition(key="metadata.candidate_id", match=models.MatchAny(any=allowed)))
    return models.Filter(must=must) if must else None


class Reranker:
    """Cross-encoder (query, chunk) scorer, loaded on first use."""

    def __init__(self, model_name: str = config.RERANK_MODEL) -> None:
        self.model_name = model_name
        self._model = None

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return [float(s) for s in self._model.predict([(query, t) for t in texts])]


def rerank(query: str, hits: list[ChunkHit], reranker) -> list[ChunkHit]:
    """Replace each hit's score by the cross-encoder score and sort, best first."""
    for h, s in zip(hits, reranker.score(query, [h.text for h in hits])):
        h.score = s
    return sorted(hits, key=lambda h: h.score, reverse=True)


class HybridRetriever:
    """Candidate search over the Qdrant CV collection (hybrid by default, optional reranking)."""

    def __init__(self, index: CVIndex | None = None, mode: str = "hybrid",
                 use_reranker: bool | None = None, reranker=None) -> None:
        self.index = index or CVIndex()
        self.mode = mode
        self.use_reranker = config.RERANK if use_reranker is None else use_reranker
        self._reranker = reranker

    @property
    def reranker(self):
        if self._reranker is None:
            self._reranker = Reranker()
        return self._reranker

    def warm_up(self) -> None:
        """Load the embedding models (and the reranker if enabled) and open the collection."""
        self.index.store(self.mode)
        self.index.dense.embed_query("warm up")
        self.index.sparse.embed_query("warm up")
        if self.use_reranker:
            self.reranker.score("warm up", ["warm up"])

    def search_chunks(self, query: str, filters: Filters | None = None, k: int = 40,
                      mode: str | None = None, use_reranker: bool | None = None) -> list[ChunkHit]:
        """Return the top-k chunk hits for the query, best first (reranked if enabled)."""
        from qdrant_client import models

        flt = build_filter(filters, self.index)
        if flt is False or not self.index.exists():
            return []
        docs = self.index.store(mode or self.mode).similarity_search_with_score(
            query, k=k, filter=flt,
            hybrid_fusion=models.RrfQuery(rrf=models.Rrf(k=RRF_K)))
        hits = [ChunkHit(d.metadata.get("chunk_id", ""), d.metadata["candidate_id"],
                         d.metadata.get("section", ""), d.page_content, float(score),
                         d.metadata.get("category", ""))
                for d, score in docs]
        if self.use_reranker if use_reranker is None else use_reranker:
            hits = rerank(query, hits, self.reranker)
        return hits

    def search(self, query: str, filters: Filters | None = None, top_candidates: int = 5,
               n_evidence: int = 3) -> list[CandidateResult]:
        """Return a ranked candidate list, each with its top evidence chunks."""
        return group_by_candidate(self.search_chunks(query, filters), n_evidence)[:top_candidates]
