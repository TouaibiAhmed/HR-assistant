# Retrieval evaluation: finetuned

- Date: 2026-11-23T17:13:32
- Embedding model: `C:\Users\HEDI\Desktop\HR\models\hr-e5-finetuned`
- Verified questions: 68 · chunks: 945 · candidates: 150
- Vector DB: Qdrant (`cv_chunks__eval_e152902852`) · dense + FastEmbed `Qdrant/bm25`
- Hybrid: Qdrant RRF (k=60) over top 50 chunks per retriever
- Metrics are candidate-level. Recall@k = hits in top k / min(k, #relevant).

## Overall

| Mode | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|
| vector | 0.539 | 0.614 | 0.681 |
| bm25 | 0.576 | 0.608 | 0.652 |
| hybrid | 0.689 | 0.681 | 0.756 |

## Recall@5 by question type

| Type | n | vector | bm25 | hybrid |
|---|---:|---:|---:|---:|
| education | 8 | 0.637 | 0.290 | 0.621 |
| experience_filter | 10 | 0.253 | 0.310 | 0.333 |
| job_description_match | 8 | 0.400 | 0.775 | 0.713 |
| language | 8 | 0.658 | 0.746 | 0.975 |
| paraphrased | 12 | 0.617 | 0.333 | 0.500 |
| single_candidate_detail | 10 | 0.500 | 1.000 | 0.900 |
| skill_lookup | 12 | 0.678 | 0.633 | 0.839 |

## Recall@10 by question type

| Type | n | vector | bm25 | hybrid |
|---|---:|---:|---:|---:|
| education | 8 | 0.695 | 0.469 | 0.636 |
| experience_filter | 10 | 0.495 | 0.376 | 0.346 |
| job_description_match | 8 | 0.616 | 0.772 | 0.769 |
| language | 8 | 0.858 | 0.861 | 0.903 |
| paraphrased | 12 | 0.575 | 0.250 | 0.450 |
| single_candidate_detail | 10 | 0.500 | 1.000 | 0.900 |
| skill_lookup | 12 | 0.631 | 0.644 | 0.831 |

## MRR by question type

| Type | n | vector | bm25 | hybrid |
|---|---:|---:|---:|---:|
| education | 8 | 0.698 | 0.487 | 0.731 |
| experience_filter | 10 | 0.614 | 0.473 | 0.528 |
| job_description_match | 8 | 0.646 | 0.875 | 0.698 |
| language | 8 | 0.771 | 0.775 | 0.938 |
| paraphrased | 12 | 0.646 | 0.444 | 0.734 |
| single_candidate_detail | 10 | 0.527 | 0.808 | 0.637 |
| skill_lookup | 12 | 0.854 | 0.757 | 1.000 |
