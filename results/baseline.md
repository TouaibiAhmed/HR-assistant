# Retrieval evaluation: baseline

- Date: 2026-11-23T17:45:03
- Embedding model: `intfloat/multilingual-e5-small`
- Verified questions: 68 · chunks: 945 · candidates: 150
- Vector DB: Qdrant (`cv_chunks`) · dense + FastEmbed `Qdrant/bm25`
- Hybrid: Qdrant RRF (k=60) over top 50 chunks per retriever
- hybrid_rerank: the same 50 chunks reranked by `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`
- Metrics are candidate-level. Recall@k = hits in top k / min(k, #relevant).

## Overall

| Mode | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|
| vector | 0.557 | 0.637 | 0.713 |
| bm25 | 0.576 | 0.608 | 0.652 |
| hybrid | 0.696 | 0.725 | 0.786 |
| hybrid_rerank | 0.603 | 0.640 | 0.716 |

## Recall@5 by question type

| Type | n | vector | bm25 | hybrid | hybrid_rerank |
|---|---:|---:|---:|---:|---:|
| education | 8 | 0.554 | 0.290 | 0.579 | 0.604 |
| experience_filter | 10 | 0.327 | 0.310 | 0.418 | 0.503 |
| job_description_match | 8 | 0.475 | 0.775 | 0.700 | 0.700 |
| language | 8 | 0.758 | 0.746 | 0.838 | 0.617 |
| paraphrased | 12 | 0.417 | 0.333 | 0.450 | 0.433 |
| single_candidate_detail | 10 | 0.800 | 1.000 | 1.000 | 0.700 |
| skill_lookup | 12 | 0.611 | 0.633 | 0.900 | 0.700 |

## Recall@10 by question type

| Type | n | vector | bm25 | hybrid | hybrid_rerank |
|---|---:|---:|---:|---:|---:|
| education | 8 | 0.695 | 0.469 | 0.696 | 0.692 |
| experience_filter | 10 | 0.538 | 0.376 | 0.517 | 0.459 |
| job_description_match | 8 | 0.538 | 0.772 | 0.817 | 0.740 |
| language | 8 | 0.771 | 0.861 | 0.858 | 0.736 |
| paraphrased | 12 | 0.475 | 0.250 | 0.433 | 0.383 |
| single_candidate_detail | 10 | 0.900 | 1.000 | 1.000 | 0.900 |
| skill_lookup | 12 | 0.600 | 0.644 | 0.832 | 0.666 |

## MRR by question type

| Type | n | vector | bm25 | hybrid | hybrid_rerank |
|---|---:|---:|---:|---:|---:|
| education | 8 | 0.812 | 0.487 | 0.681 | 0.771 |
| experience_filter | 10 | 0.609 | 0.473 | 0.664 | 0.672 |
| job_description_match | 8 | 0.604 | 0.875 | 0.875 | 0.854 |
| language | 8 | 0.807 | 0.775 | 0.875 | 0.580 |
| paraphrased | 12 | 0.695 | 0.444 | 0.706 | 0.603 |
| single_candidate_detail | 10 | 0.543 | 0.808 | 0.687 | 0.689 |
| skill_lookup | 12 | 0.903 | 0.757 | 1.000 | 0.847 |
