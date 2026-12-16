# Retrieval evaluation: finetuned

- Date: 2026-11-16T19:48:03
- Embedding model: `C:\Users\HEDI\Desktop\HR\models\hr-e5-finetuned`
- Verified questions: 68 · chunks: 945 · candidates: 150
- Hybrid: RRF (k=60) over top 50 chunks per retriever
- Metrics are candidate-level. Recall@k = hits in top k / min(k, #relevant).

## Overall

| Mode | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|
| vector | 0.536 | 0.613 | 0.681 |
| bm25 | 0.532 | 0.555 | 0.648 |
| hybrid | 0.664 | 0.669 | 0.739 |

## Recall@5 by question type

| Type | n | vector | bm25 | hybrid |
|---|---:|---:|---:|---:|
| education | 8 | 0.637 | 0.506 | 0.696 |
| experience_filter | 10 | 0.253 | 0.265 | 0.313 |
| job_description_match | 8 | 0.400 | 0.825 | 0.662 |
| language | 8 | 0.658 | 0.900 | 0.975 |
| paraphrased | 12 | 0.600 | 0.200 | 0.450 |
| single_candidate_detail | 10 | 0.500 | 0.800 | 0.800 |
| skill_lookup | 12 | 0.678 | 0.439 | 0.828 |

## Recall@10 by question type

| Type | n | vector | bm25 | hybrid |
|---|---:|---:|---:|---:|
| education | 8 | 0.710 | 0.562 | 0.645 |
| experience_filter | 10 | 0.495 | 0.263 | 0.270 |
| job_description_match | 8 | 0.591 | 0.786 | 0.756 |
| language | 8 | 0.858 | 0.917 | 0.903 |
| paraphrased | 12 | 0.575 | 0.217 | 0.425 |
| single_candidate_detail | 10 | 0.500 | 0.800 | 1.000 |
| skill_lookup | 12 | 0.631 | 0.533 | 0.774 |

## MRR by question type

| Type | n | vector | bm25 | hybrid |
|---|---:|---:|---:|---:|
| education | 8 | 0.698 | 0.551 | 0.906 |
| experience_filter | 10 | 0.618 | 0.415 | 0.505 |
| job_description_match | 8 | 0.646 | 0.938 | 0.719 |
| language | 8 | 0.771 | 0.812 | 0.938 |
| paraphrased | 12 | 0.642 | 0.507 | 0.592 |
| single_candidate_detail | 10 | 0.527 | 0.745 | 0.612 |
| skill_lookup | 12 | 0.854 | 0.665 | 0.958 |
