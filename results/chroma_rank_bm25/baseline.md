# Retrieval evaluation: baseline

- Date: 2026-11-15T17:06:02
- Embedding model: `intfloat/multilingual-e5-small`
- Verified questions: 68 · chunks: 945 · candidates: 150
- Hybrid: RRF (k=60) over top 50 chunks per retriever
- Metrics are candidate-level. Recall@k = hits in top k / min(k, #relevant).

## Overall

| Mode | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|
| vector | 0.557 | 0.637 | 0.713 |
| bm25 | 0.532 | 0.555 | 0.648 |
| hybrid | 0.709 | 0.712 | 0.811 |

## Recall@5 by question type

| Type | n | vector | bm25 | hybrid |
|---|---:|---:|---:|---:|
| education | 8 | 0.554 | 0.506 | 0.738 |
| experience_filter | 10 | 0.327 | 0.265 | 0.418 |
| job_description_match | 8 | 0.475 | 0.825 | 0.675 |
| language | 8 | 0.758 | 0.900 | 0.894 |
| paraphrased | 12 | 0.417 | 0.200 | 0.433 |
| single_candidate_detail | 10 | 0.800 | 0.800 | 1.000 |
| skill_lookup | 12 | 0.611 | 0.439 | 0.867 |

## Recall@10 by question type

| Type | n | vector | bm25 | hybrid |
|---|---:|---:|---:|---:|
| education | 8 | 0.695 | 0.562 | 0.738 |
| experience_filter | 10 | 0.538 | 0.263 | 0.554 |
| job_description_match | 8 | 0.538 | 0.786 | 0.794 |
| language | 8 | 0.771 | 0.917 | 0.889 |
| paraphrased | 12 | 0.475 | 0.217 | 0.350 |
| single_candidate_detail | 10 | 0.900 | 0.800 | 1.000 |
| skill_lookup | 12 | 0.600 | 0.533 | 0.776 |

## MRR by question type

| Type | n | vector | bm25 | hybrid |
|---|---:|---:|---:|---:|
| education | 8 | 0.812 | 0.551 | 0.906 |
| experience_filter | 10 | 0.609 | 0.415 | 0.659 |
| job_description_match | 8 | 0.604 | 0.938 | 0.875 |
| language | 8 | 0.807 | 0.812 | 0.938 |
| paraphrased | 12 | 0.695 | 0.507 | 0.718 |
| single_candidate_detail | 10 | 0.543 | 0.745 | 0.670 |
| skill_lookup | 12 | 0.903 | 0.665 | 0.958 |
