# Step 6: evaluation

**Goal:** measure the retrieval and the generated answers separately.

## Questions

`eval/questions.json` holds 68 questions in 7 types, with the relevant candidates of each one. They were checked by hand
against the CVs; the corrections are in `eval/review_log.md`.

## Retrieval (`src/hr_assistant/eval/retrieval.py`)

Recall@5, Recall@10 and MRR for dense, BM25, hybrid and reranked search. Scores: [`results/baseline.md`](../results/baseline.md).
`bootstrap.py` tells whether a difference between two runs is significant.

## Generated answers (`src/hr_assistant/eval/generation.py`)

- **Computed:** citation validity and coverage, precision and recall of the cited candidates, refusals on 6 questions
  that no CV can answer.
- **Judged by the LLM:** faithfulness to the cited passages and relevance to the question.

Scores are written to `results/generation.md`.

## Fine-tuning (`finetuning/`)

The embedding model was trained on 2,217 other CVs. It scored lower on the real questions (hybrid Recall@10
0.725 to 0.681), so the base model is kept. Details: [`results/comparison.md`](../results/comparison.md).

```bash
python -m hr_assistant.eval.retrieval --run_name baseline
python -m hr_assistant.eval.generation      # or: run.bat eval
python -m hr_assistant.eval.bootstrap
```

## Likely questions

- **Recall@k or MRR?** Recall@k: how many of the right candidates are in the top k. MRR: how high the first right one is.
- **Was the fine-tuned model tested on its training data?** No: the 150 project CVs are excluded, and
  `tests/test_finetuning.py` checks it.
- **Why did fine-tuning not help?** The training queries look like short web searches, not like recruiter questions.
- **Limits?** 68 questions labelled by one person, and the judge is the same LLM that writes the answers.
