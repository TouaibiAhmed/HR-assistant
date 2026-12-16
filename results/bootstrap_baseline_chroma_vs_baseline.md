# Paired bootstrap: baseline_chroma vs baseline

- 68 questions, 10000 resamples, seed 0, 95% percentile CI of the mean difference (baseline - baseline_chroma).
- Significant = the CI does not contain 0.

| Mode | Metric | baseline_chroma | baseline | Δ | 95% CI | Significant |
|---|---|---:|---:|---:|---|---|
| vector | recall@5 | 0.557 | 0.557 | +0.000 | [+0.000, +0.000] | no |
| vector | recall@10 | 0.637 | 0.637 | +0.000 | [+0.000, +0.000] | no |
| vector | mrr | 0.713 | 0.713 | +0.000 | [+0.000, +0.000] | no |
| bm25 | recall@5 | 0.532 | 0.576 | +0.044 | [-0.037, +0.124] | no |
| bm25 | recall@10 | 0.555 | 0.608 | +0.052 | [+0.000, +0.110] | yes |
| bm25 | mrr | 0.648 | 0.652 | +0.004 | [-0.063, +0.071] | no |
| hybrid | recall@5 | 0.709 | 0.696 | -0.013 | [-0.049, +0.021] | no |
| hybrid | recall@10 | 0.712 | 0.725 | +0.013 | [-0.029, +0.048] | no |
| hybrid | mrr | 0.811 | 0.786 | -0.025 | [-0.082, +0.030] | no |
