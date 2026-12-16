"""End-to-end ingestion: parse -> anonymize -> section -> metadata -> Qdrant (with updates)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

from src.ingestion.anonymizer import anonymize
from src.ingestion.indexer import CVIndex
from src.ingestion.metadata_extractor import extract_metadata
from src.ingestion.parser import extract_text
from src.ingestion.sectioner import section_and_chunk

logger = logging.getLogger(__name__)


def ingest_cv(path: str | Path, candidate_id: str, category: str = "",
              index: CVIndex | None = None, llm: Callable[..., str] | None = None,
              refresh_metadata: bool = False) -> dict:
    """Ingest a CV into Qdrant, replacing any existing chunks for candidate_id.

    Dense and BM25 sparse vectors are written together, so there is no separate keyword
    index to rebuild. Set refresh_metadata=True for re-uploads so the cached LLM metadata
    is recomputed.
    """
    index = index or CVIndex()
    text = anonymize(extract_text(path)).text
    chunks = section_and_chunk(text)
    meta = extract_metadata(text, candidate_id, category, llm=llm, use_cache=not refresh_metadata)
    deleted = index.delete_candidate(candidate_id)
    added = index.add_chunks(chunks, meta)
    logger.info("Ingested %s: deleted %d old, added %d new chunks", candidate_id, deleted, added)
    return {"candidate_id": candidate_id, "deleted": deleted, "added": added, "metadata": meta}
