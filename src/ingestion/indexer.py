"""Qdrant chunk store (dense + BM25 sparse vectors) built with LangChain's QdrantVectorStore.

Same building blocks as the course labs (04-rag): Qdrant in Docker, HuggingFaceEmbeddings for
the dense vectors, FastEmbedSparse("Qdrant/bm25") for the sparse vectors and
RetrievalMode.DENSE / SPARSE / HYBRID for searching. On top of that:

* one collection with two named vectors: "dense" (cosine) and "sparse" (BM25, IDF computed by Qdrant),
* per-candidate replace semantics: re-ingesting a CV deletes its old chunks first,
* payload layout of LangChain: {"page_content": text, "metadata": {...}}, filtered as metadata.<key>.
"""
from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone

from src import config
from src.ingestion.sectioner import Chunk

DENSE_VECTOR = "dense"
SPARSE_VECTOR = "sparse"
MODES = ("dense", "sparse", "hybrid")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokenizer (kept for the fine-tuning scripts' in-memory BM25)."""
    return re.findall(r"\w+", text.lower())


def point_id(chunk_id: str) -> str:
    """Qdrant point ids must be UUIDs or integers: derive a stable UUID from the chunk id."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def make_client(url: str | None = None, path: str | None = None):
    """Connect to Qdrant: the Docker server by default, or embedded local mode for a path/':memory:'."""
    from qdrant_client import QdrantClient

    path = config.QDRANT_PATH if path is None else path
    if path == ":memory:":
        return QdrantClient(location=":memory:")
    if path:
        return QdrantClient(path=str(path))
    return QdrantClient(url=url or config.QDRANT_URL, timeout=60)


def candidate_filter(candidate_id: str):
    """Qdrant filter matching every chunk of one candidate."""
    from qdrant_client import models

    return models.Filter(must=[models.FieldCondition(
        key="metadata.candidate_id", match=models.MatchValue(value=str(candidate_id)))])


class CVIndex:
    """Qdrant collection of CV chunks with dense + sparse vectors and per-candidate updates."""

    def __init__(self, collection: str = config.COLLECTION_NAME, client=None, embedding=None,
                 sparse_embedding=None, url: str | None = None, path: str | None = None) -> None:
        self.collection = collection
        self.client = client or make_client(url, path)
        self._dense = embedding
        self._sparse = sparse_embedding
        self._stores: dict = {}

    # ------------------------------------------------------------------ models
    @property
    def dense(self):
        """Dense LangChain embedding model (loaded on first use)."""
        if self._dense is None:
            from src.retrieval.embedder import dense_embeddings

            self._dense = dense_embeddings()
        return self._dense

    @property
    def sparse(self):
        """Sparse BM25 LangChain encoder (loaded on first use)."""
        if self._sparse is None:
            from src.retrieval.embedder import sparse_embeddings

            self._sparse = sparse_embeddings()
        return self._sparse

    # -------------------------------------------------------------- collection
    def exists(self) -> bool:
        return self.client.collection_exists(self.collection)

    def ensure_collection(self) -> None:
        """Create the collection (dense cosine + sparse BM25 with IDF) and payload indexes."""
        from qdrant_client import models

        if self.exists():
            return
        dim = len(self.dense.embed_query("dimension probe"))
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config={DENSE_VECTOR: models.VectorParams(size=dim, distance=models.Distance.COSINE)},
            sparse_vectors_config={SPARSE_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        if self.client.init_options.get("location") or self.client.init_options.get("path"):
            return  # embedded local mode: payload indexes are not used
        for key, schema in (("metadata.candidate_id", models.PayloadSchemaType.KEYWORD),
                            ("metadata.category", models.PayloadSchemaType.KEYWORD),
                            ("metadata.section", models.PayloadSchemaType.KEYWORD),
                            ("metadata.years_experience", models.PayloadSchemaType.INTEGER)):
            self.client.create_payload_index(self.collection, field_name=key, field_schema=schema)

    def drop(self) -> None:
        """Delete the whole collection (used to rebuild an evaluation collection)."""
        if self.exists():
            self.client.delete_collection(self.collection)
        self._stores.clear()

    def store(self, mode: str = "hybrid"):
        """LangChain QdrantVectorStore over this collection in DENSE, SPARSE or HYBRID mode."""
        from langchain_qdrant import QdrantVectorStore, RetrievalMode

        if mode not in self._stores:
            self.ensure_collection()
            self._stores[mode] = QdrantVectorStore(
                client=self.client, collection_name=self.collection,
                embedding=self.dense, sparse_embedding=self.sparse,
                retrieval_mode={"dense": RetrievalMode.DENSE, "sparse": RetrievalMode.SPARSE,
                                "hybrid": RetrievalMode.HYBRID}[mode],
                vector_name=DENSE_VECTOR, sparse_vector_name=SPARSE_VECTOR,
            )
        return self._stores[mode]

    # ------------------------------------------------------------------ writes
    def delete_candidate(self, candidate_id: str) -> int:
        """Delete all chunks of a candidate; return how many were removed."""
        from qdrant_client import models

        n = self.count_chunks(candidate_id)
        if n:
            self.client.delete(self.collection, points_selector=models.FilterSelector(
                filter=candidate_filter(candidate_id)), wait=True)
        return n

    def add_chunks(self, chunks: list[Chunk], meta: dict) -> int:
        """Embed (dense + sparse) and insert chunks with candidate-level metadata."""
        if not chunks:
            return 0
        upload_date = datetime.now(timezone.utc).isoformat(timespec="seconds")
        cid = str(meta["candidate_id"])
        chunk_ids = [f"{cid}::{c.section}::{c.index}" for c in chunks]
        self.store("hybrid").add_texts(
            texts=[c.text for c in chunks],
            metadatas=[{
                "chunk_id": chunk_id, "candidate_id": cid, "section": c.section,
                "category": meta.get("category", ""),
                "years_experience": int(meta.get("years_experience", 0) or 0),
                "skills": list(meta.get("skills", [])), "upload_date": upload_date,
            } for chunk_id, c in zip(chunk_ids, chunks)],
            ids=[point_id(i) for i in chunk_ids],
        )
        return len(chunks)

    def add_records(self, records: list[dict], batch_size: int = 64) -> int:
        """Insert already-chunked records {chunk_id, text, metadata} (copying a collection)."""
        for i in range(0, len(records), batch_size):
            batch = records[i:i + batch_size]
            self.store("hybrid").add_texts(
                texts=[r["text"] for r in batch], metadatas=[r["metadata"] for r in batch],
                ids=[point_id(r["chunk_id"]) for r in batch])
        return len(records)

    # ------------------------------------------------------------------- reads
    def count_chunks(self, candidate_id: str | None = None) -> int:
        """Count chunks in the collection, optionally for one candidate."""
        if not self.exists():
            return 0
        flt = candidate_filter(candidate_id) if candidate_id is not None else None
        return self.client.count(self.collection, count_filter=flt, exact=True).count

    def scroll(self, flt=None, with_text: bool = True) -> list[dict]:
        """Every chunk matching a filter as {chunk_id, text, metadata}, sorted by chunk_id."""
        if not self.exists():
            return []
        out, offset = [], None
        while True:
            points, offset = self.client.scroll(self.collection, scroll_filter=flt, limit=512,
                                                offset=offset, with_payload=True, with_vectors=False)
            for p in points:
                meta = (p.payload or {}).get("metadata", {})
                out.append({"chunk_id": meta.get("chunk_id", str(p.id)), "metadata": meta,
                            "text": (p.payload or {}).get("page_content", "") if with_text else ""})
            if offset is None:
                break
        return sorted(out, key=lambda r: r["chunk_id"])

    def candidate_ids(self) -> set[str]:
        """Distinct candidate ids currently indexed."""
        return {r["metadata"].get("candidate_id") for r in self.scroll(with_text=False)} - {None}

    def sections(self, candidate_id: str) -> list[str]:
        """Section names indexed for one candidate."""
        rows = self.scroll(candidate_filter(candidate_id), with_text=False)
        return sorted({r["metadata"]["section"] for r in rows if r["metadata"].get("section")})
