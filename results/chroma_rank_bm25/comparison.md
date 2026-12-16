# Baseline vs fine-tuned embedding model

- Baseline: `intfloat/multilingual-e5-small`
- Fine-tuned: `C:\Users\HEDI\Desktop\HR\models\hr-e5-finetuned`
- Verified questions: 68 · candidates: 150
- Training: 19068 pairs from 2217 CVs of `snehaanbhawal/resume-dataset` (150 project CVs excluded), 2 epochs, batch 64, lr 2e-05

## Overall

| Mode | Metric | Baseline | Fine-tuned | Δ |
|---|---|---:|---:|---:|
| vector | recall@5 | 0.557 | 0.536 | -0.022 |
| vector | recall@10 | 0.637 | 0.613 | -0.024 |
| vector | mrr | 0.713 | 0.681 | -0.032 |
| hybrid | recall@5 | 0.709 | 0.664 | -0.046 |
| hybrid | recall@10 | 0.712 | 0.669 | -0.043 |
| hybrid | mrr | 0.811 | 0.739 | -0.072 |
| bm25 | recall@5 | 0.532 | 0.532 | +0.000 |
| bm25 | recall@10 | 0.555 | 0.555 | +0.000 |
| bm25 | mrr | 0.648 | 0.648 | +0.000 |

BM25 does not use the embedding model, so its rows are identical by design (sanity check).

## Vector search by question type (MRR)

| Type | n | Baseline | Fine-tuned | Δ |
|---|---:|---:|---:|---:|
| education | 8 | 0.812 | 0.698 | -0.115 |
| experience_filter | 10 | 0.609 | 0.618 | +0.009 |
| job_description_match | 8 | 0.604 | 0.646 | +0.042 |
| language | 8 | 0.807 | 0.771 | -0.036 |
| paraphrased | 12 | 0.695 | 0.642 | -0.053 |
| single_candidate_detail | 10 | 0.543 | 0.527 | -0.015 |
| skill_lookup | 12 | 0.903 | 0.854 | -0.049 |

## In-notebook dev check (held-out Kaggle CVs, synthetic queries)

| Metric | Before | After |
|---|---:|---:|
| dev_cosine_recall@5 | 0.687 | 0.754 |
| dev_cosine_recall@10 | 0.761 | 0.798 |
| dev_cosine_mrr@10 | 0.723 | 0.735 |
