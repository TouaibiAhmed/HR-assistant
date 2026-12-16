# Ingestion module

Pipeline: `parser` → `anonymizer` → `sectioner` → `metadata_extractor` → `indexer`, orchestrated by `pipeline.ingest_cv`.

- `parser.py` – text from PDF (PyMuPDF), DOCX (python-docx), TXT.
- `anonymizer.py` – strips emails, phones, URLs, street addresses, header names, and labelled age/gender/DOB/nationality lines. Logs only type + count, never the values.
- `sectioner.py` – detects EN/FR headings (summary, experience, education, skills, languages, certifications, projects; else `other`); sections over ~400 tokens are split into chunks with 50-token overlap.
- `metadata_extractor.py` – one LLM call per CV → validated JSON, cached in `data/processed/<id>.json`.
- `indexer.py` – `CVIndex`: Qdrant collection `cv_chunks` with a dense vector (`dense`, E5 `passage: ` embeddings, cosine) and a sparse BM25 vector (`sparse`, FastEmbed `Qdrant/bm25`, IDF modifier), written with LangChain's `QdrantVectorStore`. Payload = `page_content` + `metadata` (chunk_id, candidate_id, section, category, years_experience, skills, upload_date).
- `pipeline.py` – `ingest_cv(path, candidate_id, category)` deletes the candidate's old points, then inserts the new ones (dense + sparse in one upsert). Pass `refresh_metadata=True` on re-upload to bypass the metadata cache.

Start Qdrant first (`docker compose up -d`), then run everything on the subset: `python scripts/ingest_all.py`.
Tests: `pytest tests/test_ingestion.py` (Qdrant in-memory mode, fake embeddings, no Docker).

Known limits: name detection is heuristic (header lines only); token counts approximate with whitespace words.
