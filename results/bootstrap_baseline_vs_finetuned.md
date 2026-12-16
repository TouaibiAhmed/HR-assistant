# Paired bootstrap: baseline vs finetuned

- 68 questions, 10000 resamples, seed 0, 95% percentile CI of the mean difference (finetuned - baseline).
- Significant = the CI does not contain 0.

| Mode | Metric | baseline | finetuned | Δ | 95% CI | Significant |
|---|---|---:|---:|---:|---|---|
| vector | recall@5 | 0.557 | 0.539 | -0.019 | [-0.113, +0.074] | no |
| vector | recall@10 | 0.637 | 0.614 | -0.023 | [-0.096, +0.043] | no |
| vector | mrr | 0.713 | 0.681 | -0.032 | [-0.107, +0.045] | no |
| bm25 | recall@5 | 0.576 | 0.576 | +0.000 | [+0.000, +0.000] | no |
| bm25 | recall@10 | 0.608 | 0.608 | +0.000 | [+0.000, +0.000] | no |
| bm25 | mrr | 0.652 | 0.652 | +0.000 | [+0.000, +0.000] | no |
| hybrid | recall@5 | 0.696 | 0.689 | -0.007 | [-0.072, +0.051] | no |
| hybrid | recall@10 | 0.725 | 0.681 | -0.044 | [-0.098, -0.001] | yes |
| hybrid | mrr | 0.786 | 0.756 | -0.030 | [-0.097, +0.034] | no |
