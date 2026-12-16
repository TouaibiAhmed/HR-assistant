# Retrieval module

- `embedder.py` – LangChain `HuggingFaceEmbeddings` (E5 `query: ` / `passage: ` prefixes) and `FastEmbedSparse("Qdrant/bm25")`.
- `hybrid.py` – `HybridRetriever`: Qdrant payload filters + `RetrievalMode.HYBRID` (dense + BM25 prefetch, RRF k=60), grouped per candidate with the top 3 evidence chunks. `mode="dense"` / `"sparse"` give the single retrievers.
