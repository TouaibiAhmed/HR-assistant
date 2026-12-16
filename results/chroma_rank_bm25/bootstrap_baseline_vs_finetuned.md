# Paired bootstrap: baseline vs finetuned

- 68 questions, 10000 resamples, seed 0, 95% percentile CI of the mean difference (finetuned - baseline).
- Significant = the CI does not contain 0.

| Mode | Metric | baseline | finetuned | Δ | 95% CI | Significant |
|---|---|---:|---:|---:|---|---|
| vector | recall@5 | 0.557 | 0.536 | -0.022 | [-0.116, +0.071] | no |
| vector | recall@10 | 0.637 | 0.613 | -0.024 | [-0.097, +0.043] | no |
| vector | mrr | 0.713 | 0.681 | -0.032 | [-0.108, +0.045] | no |
| bm25 | recall@5 | 0.532 | 0.532 | +0.000 | [+0.000, +0.000] | no |
| bm25 | recall@10 | 0.555 | 0.555 | +0.000 | [+0.000, +0.000] | no |
| bm25 | mrr | 0.648 | 0.648 | +0.000 | [+0.000, +0.000] | no |
| hybrid | recall@5 | 0.709 | 0.664 | -0.046 | [-0.119, +0.021] | no |
| hybrid | recall@10 | 0.712 | 0.669 | -0.043 | [-0.099, +0.007] | no |
| hybrid | mrr | 0.811 | 0.739 | -0.072 | [-0.142, -0.007] | yes |
