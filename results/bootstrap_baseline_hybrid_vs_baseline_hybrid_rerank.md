# Paired bootstrap: baseline hybrid vs baseline hybrid_rerank

- 68 questions, 10000 resamples, seed 0, 95% percentile CI of the mean difference (baseline hybrid_rerank - baseline hybrid).
- Significant = the CI does not contain 0.

| Mode | Metric | baseline hybrid | baseline hybrid_rerank | Δ | 95% CI | Significant |
|---|---|---:|---:|---:|---|---|
| hybrid -> hybrid_rerank | recall@5 | 0.696 | 0.603 | -0.093 | [-0.174, -0.015] | yes |
| hybrid -> hybrid_rerank | recall@10 | 0.725 | 0.640 | -0.085 | [-0.141, -0.033] | yes |
| hybrid -> hybrid_rerank | mrr | 0.786 | 0.716 | -0.070 | [-0.165, +0.025] | no |
