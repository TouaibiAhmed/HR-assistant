"""Embedding models, loaded through LangChain as in the course labs.

* Dense:  HuggingFaceEmbeddings (sentence-transformers). E5 models expect a "query: " /
          "passage: " prefix, so both are added through the encode kwargs.
* Sparse: FastEmbedSparse("Qdrant/bm25") - BM25 term weights stored as Qdrant sparse vectors.
"""
from __future__ import annotations

from hr_assistant import config

FASTEMBED_CACHE = config.ROOT / "models" / "fastembed_cache"


def dense_embeddings(model_name: str = config.EMBEDDING_MODEL):
    """Return a LangChain dense embedding model (E5 prefixes, normalised vectors)."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=model_name,
        encode_kwargs={"normalize_embeddings": True, "prompt": "passage: "},
        query_encode_kwargs={"normalize_embeddings": True, "prompt": "query: "},
    )


def sparse_embeddings(model_name: str = config.SPARSE_MODEL):
    """Return the FastEmbed BM25 sparse encoder used for keyword search."""
    from langchain_qdrant import FastEmbedSparse

    # Keep the downloaded BM25 files in the project (FastEmbed's default is the OS temp folder,
    # which can be cleaned; the app and MCP server run with HF_HUB_OFFLINE=1).
    return FastEmbedSparse(model_name=model_name, cache_dir=str(FASTEMBED_CACHE))
