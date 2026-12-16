# Step 2: hybrid retrieval

**Goal:** given a question, find the right candidates and the passages that prove it.

```
question -> metadata filters -> dense search (meaning) --+
                             -> BM25 search (words) -----+-> RRF fusion -> group by candidate -> top 5
```

- **Dense** (`embedder.py`): `intfloat/multilingual-e5-small` through LangChain `HuggingFaceEmbeddings`. Finds paraphrases.
- **Sparse** (`embedder.py`): BM25 through LangChain `FastEmbedSparse`. Finds exact terms such as "SQL" or "Pega".
- **Fusion** (`hybrid.py`): LangChain `QdrantVectorStore` in hybrid mode. Reciprocal Rank Fusion adds `1 / (60 + rank)`
  from each list.
- **Filters:** category, minimum years of experience and required skill are applied before the ranking.
- **Grouping:** a candidate's score is its best passage; its 3 best passages are kept as evidence.
- **Reranking:** a cross-encoder is available with `RERANK=1` in `.env`. It is off because it lowered the scores.

| Retrieval | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|
| Dense | 0.557 | 0.637 | 0.713 |
| BM25 | 0.576 | 0.608 | 0.652 |
| **Hybrid** | **0.696** | **0.725** | **0.786** |
| Hybrid + reranking | 0.603 | 0.640 | 0.716 |

## Likely questions

- **Why RRF and not a weighted sum?** BM25 and cosine scores have different scales. RRF only uses ranks, so nothing needs calibrating.
- **Why combine two searches?** They fail on different questions: BM25 is better on job descriptions, dense on paraphrases.
- **Why did reranking hurt?** It was trained on web passages written as sentences; CV skill sections are keyword lists.
