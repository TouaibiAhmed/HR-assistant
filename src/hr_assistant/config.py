"""Central configuration loaded from environment / .env."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

PROCESSED_DIR = ROOT / "data" / "processed"
SUBSET_DIR = ROOT / "data" / "subset"

# Vector database: Qdrant running in Docker (see docker-compose.yml).
# QDRANT_PATH switches to Qdrant's embedded local mode (no Docker; used by the tests).
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_PATH = os.getenv("QDRANT_PATH", "").strip()
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "cv_chunks")

# Embeddings: dense (sentence-transformers via LangChain) + sparse BM25 (FastEmbed via LangChain)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
SPARSE_MODEL = os.getenv("SPARSE_MODEL", "Qdrant/bm25")
RRF_K = 60  # Reciprocal Rank Fusion constant used by Qdrant's hybrid query

# Cross-encoder reranking of the hybrid results (course lab 16). RERANK=1 turns it on in the app.
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
RERANK = os.getenv("RERANK", "0").strip().lower() in {"1", "true", "yes", "on"}

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()
LLM_FALLBACK_PROVIDER = os.getenv("LLM_FALLBACK_PROVIDER", "").lower().strip()
LLM_CALL_DELAY_SECONDS = float(os.getenv("LLM_CALL_DELAY_SECONDS", "4"))
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")

CHUNK_MAX_TOKENS = 400
CHUNK_OVERLAP_TOKENS = 50
