# Answer generation evaluation

- Date: 2026-12-16T19:57:31
- LLM (answers and judge): `groq/openai/gpt-oss-20b`
- Retrieval: hybrid, top 5 candidates, `intfloat/multilingual-e5-small`
- Questions scored: 12 of 20 (12 answerable, 0 unanswerable)

| Metric | Score |
|---|---:|
| citation validity | 0.917 |
| citation coverage | 0.847 |
| candidate precision | 0.847 |
| candidate recall | 0.517 |
| faithfulness | 1.000 |
| relevance | 0.979 |
| refusal accuracy (unanswerable questions) | - |
| false refusal rate (answerable questions, lower is better) | 0.000 |

## By question type

| Type | n | citation validity | citation coverage | candidate precision | candidate recall | faithfulness | relevance |
|---|---:|---:|---:|---:|---:|---:|---:|
| education | 2 | 1.000 | 1.000 | 1.000 | 0.650 | 1.000 | 1.000 |
| experience_filter | 2 | 1.000 | 0.833 | 0.750 | 0.300 | 1.000 | 0.875 |
| job_description_match | 2 | 0.500 | 0.500 | 0.500 | 0.100 | 1.000 | 1.000 |
| language | 2 | 1.000 | 1.000 | 1.000 | 0.650 | 1.000 | 1.000 |
| paraphrased | 2 | 1.000 | 0.750 | 0.833 | 0.500 | 1.000 | 1.000 |
| skill_lookup | 2 | 1.000 | 1.000 | 1.000 | 0.900 | 1.000 | 1.000 |
