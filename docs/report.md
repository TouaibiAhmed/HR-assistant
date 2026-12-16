# HR CV Assistant: Hybrid RAG over Anonymized Résumés

*AI Engineering project report. All numbers below come from files in this repository; the source file is given next to each table.*

## 1. Summary

The project is a retrieval-augmented assistant for recruiters. It ingests CVs (PDF, DOCX, TXT), removes personal data, splits each CV into sections, extracts structured metadata with an LLM, and indexes the chunks in **Qdrant** (running in Docker) with two vectors per chunk: a dense embedding (`intfloat/multilingual-e5-small`) and a sparse BM25 vector (FastEmbed `Qdrant/bm25`), both written through LangChain's `QdrantVectorStore`. Queries are answered by Qdrant's hybrid retrieval (Reciprocal Rank Fusion of the dense and sparse results) and, optionally, by an LLM that must cite `[candidate_id, section]` for every claim. The same pipeline is exposed as four MCP tools and as a web app (FastAPI + React).

Main findings:

- On 68 manually verified questions, **hybrid retrieval beats both single retrievers**: MRR 0.786 vs 0.713 (vector) and 0.652 (BM25); Recall@5 0.696 vs 0.557 and 0.576.
- No single retriever wins on every question type. BM25 is best for long job descriptions and language questions, vector search is best for paraphrased questions, and hybrid is best or close to best everywhere else.
- **Cross-encoder reranking (lab 16) did not help**: hybrid Recall@5 fell from 0.696 to 0.603 (significant). It helped education and experience questions but hurt skill and language lookups, and costs ~10 s per query on CPU, so it stays off (§8).
- **Fine-tuning the embedding model did not help.** It improved the in-notebook dev check (Recall@5 0.687 → 0.754) but made the real evaluation worse (hybrid MRR 0.786 → 0.756, hybrid Recall@10 0.725 → 0.681). The hybrid Recall@10 drop is statistically significant (95% paired bootstrap CI [−0.098, −0.001]); the other drops are not. The base model stays in production.

## 2. Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (src/hr_assistant/ingestion)"]
        A[CV file<br/>PDF / DOCX / TXT] --> B[parser.py<br/>PyMuPDF, python-docx]
        B --> C[anonymizer.py<br/>regex + header-name heuristic]
        C --> D[sectioner.py<br/>EN/FR headings,<br/>≤400-token chunks, 50 overlap]
        C --> E[metadata_extractor.py<br/>1 LLM call per CV → JSON<br/>cached in data/processed]
        D --> F[indexer.py · CVIndex]
        E --> F
    end

    F --> G[(Qdrant in Docker · collection cv_chunks<br/>dense: E5 'passage:' embeddings<br/>sparse: FastEmbed BM25 + IDF<br/>payload: chunk metadata)]

    subgraph Retrieval["Retrieval (src/hr_assistant/retrieval/hybrid.py, LangChain QdrantVectorStore)"]
        Q[Query + optional filters<br/>min_years, category, skill] --> I[Qdrant payload filter]
        I --> J[Dense prefetch top-k]
        I --> K[Sparse BM25 prefetch top-k]
        G --> J
        G --> K
        J --> L[Qdrant RRF fusion, k=60<br/>RetrievalMode.HYBRID]
        K --> L
        L --> M[Group by candidate<br/>top 3 evidence chunks]
    end

    M --> N[rag/answer.py<br/>grounded prompt,<br/>cite every claim]
    N --> O[LLM via llm_client.py<br/>Groq / Gemini / Ollama]

    M --> P[MCP server<br/>4 tools, stdio]
    O --> P
    M --> S[Web app: FastAPI + React<br/>upload · search · ask · job match]
    O --> S
    S -- re-upload --> A
```

Code layout:

| Module | Role |
|---|---|
| `src/hr_assistant/ingestion/` | `download.py`, `subset.py` and `ingest_all.py` build the corpus; parse → anonymize → section/chunk → LLM metadata → Qdrant; `indexer.CVIndex` wraps the collection, `pipeline.ingest_cv` orchestrates and handles updates |
| `src/hr_assistant/retrieval/` | `embedder.py` (LangChain `HuggingFaceEmbeddings` with E5 `query:`/`passage:` prefixes, `FastEmbedSparse` BM25), `HybridRetriever` (Qdrant filters, DENSE / SPARSE / HYBRID modes, candidate grouping) |
| `src/hr_assistant/rag/` | grounded answer prompt; `llm_client.py` with rate-limit handling and provider fallback |
| `src/hr_assistant/eval/` | `retrieval.py`: candidate-level Recall@k / MRR for vector / BM25 / hybrid / reranked; `generation.py`: quality of the generated answers; `bootstrap.py`: significance test |
| `finetuning/` | Kaggle training notebook and the script that runs it and compares the results |
| `src/hr_assistant/mcp_server/` | FastMCP server exposing the tools, and a demo client |
| `src/hr_assistant/api/`, `frontend/` | FastAPI backend + React (Vite) web app: upload, search, ask, job match |
| `docker-compose.yml` | Qdrant server (ports 6333/6334, persistent volume, dashboard at `localhost:6333/dashboard`) |
| `tests/` | ingestion, retrieval, metrics, answer evaluation, MCP server, web API, fine-tuning leakage |

## 3. Dataset and the 150-CV subset

**Source.** Kaggle `snehaanbhawal/resume-dataset` (`src/hr_assistant/ingestion/download.py`): 2,484 PDF résumés in 24 job categories, plus `Resume.csv` with the same CVs as text. The CVs come from a US job site and are in English; the dataset already replaces most locations with "City , State".

**Subset.** `src/hr_assistant/ingestion/subset.py` picks **25 CVs from each of six categories** with a fixed seed (42): INFORMATION-TECHNOLOGY, ENGINEERING, HR, FINANCE, SALES, DESIGNER. That gives **150 CVs**, copied to `data/subset/` with a `manifest.csv` (`candidate_id, category, pdf_path`). The candidate ID is the dataset's numeric file ID, so no name is ever used as a key.

Why a subset: every CV costs one LLM call for metadata on a free-tier API, and every evaluation question has to be checked by hand against the CVs. 150 CVs is small enough to label carefully and large enough that retrieval is not trivial.

After ingestion (`src/hr_assistant/ingestion/ingest_all.py`): 150/150 CVs with metadata, **945 chunks** in Qdrant, each with a dense and a BM25 sparse vector.

## 4. Anonymization

`src/hr_assistant/ingestion/anonymizer.py` runs before anything is chunked, embedded or sent to an LLM. It removes:

| PII type | Method | Replacement |
|---|---|---|
| Labelled personal fields (name, address, age, gender, date of birth, nationality, marital status; EN + FR labels) | line regex | line removed |
| E-mail | regex | `[EMAIL]` |
| URL, LinkedIn, GitHub | regex | `[URL]` |
| Phone numbers | regex (8+ digits with separators) | `[PHONE]` |
| Street addresses, postal codes | regex (EN + FR street words) | `[ADDRESS]` |
| Names | heuristic: 2–3 capitalised words in the first 5 non-empty lines, not a job or heading word | line removed |

The anonymizer logs only the **type and count** of what it removed, never the values. On the 150 CVs, 61 had at least one removal: 69 phone numbers, 35 name lines, 12 addresses, 6 labelled fields and 3 URLs. Most CVs had nothing to remove because the source dataset is already partly redacted.

Defense in depth: the MCP server and the web app mask e-mails and URLs again before returning any text (`scrub()`), and candidates are only ever shown by `candidate_id`. The metadata prompt also tells the LLM not to output personal identifiers.

## 5. Ingestion and the update mechanism

`ingest_cv(path, candidate_id, category)` in `src/hr_assistant/ingestion/pipeline.py`:

1. extracts and anonymizes the text;
2. splits it into sections by detecting English and French headings (summary, experience, education, skills, languages, certifications, projects; anything before the first heading is `other`), then splits sections over ~400 tokens into chunks with a 50-token overlap;
3. extracts metadata with one LLM call: `years_experience`, up to 20 `skills`, `degree_level` (fixed list), `languages`, `job_titles`. The output is validated (years clamped to 0–60, unknown degree → `other`, lists de-duplicated) and cached in `data/processed/<id>.json`;
4. **deletes all existing chunks of that candidate** in Qdrant (a filter on `metadata.candidate_id`), then inserts the new ones. Each Qdrant point holds the chunk text, a dense vector, a sparse BM25 vector and the payload `chunk_id`, `candidate_id`, `section`, `category`, `years_experience`, `skills` and `upload_date`. Point ids are UUIDs derived from `candidate_id::section::index`.

The collection is created once with a named dense vector (`dense`, cosine) and a named sparse vector (`sparse`, with Qdrant's IDF modifier so it scores as BM25), plus payload indexes on `candidate_id`, `category`, `section` and `years_experience`.

**Updates.** Because step 4 deletes by `candidate_id` before inserting, re-uploading a CV replaces it instead of duplicating it. The upload endpoint of the web app (`POST /api/upload`) checks whether the candidate already has chunks; if so it passes `refresh_metadata=True` so the cached LLM metadata is recomputed, and reports "updated" instead of "added". Dense and sparse vectors are written in the same upsert, so there is no separate keyword index to rebuild and a running server sees new CVs immediately. Running `src/hr_assistant/ingestion/ingest_all.py` a second time shows this path for every CV, for example `Ingested 13014900: deleted 7 old, added 7 new chunks`.

## 6. Hybrid retrieval

`src/hr_assistant/retrieval/hybrid.py`:

Retrieval uses LangChain's `QdrantVectorStore` with `RetrievalMode.HYBRID`, the same approach as the course RAG labs:

- **Filters first.** Optional `category` and `min_years_experience` become Qdrant payload conditions (`MatchValue`, `Range(gte=…)` on `metadata.*`). `required_skill` is a substring match on the extracted skills ("sql" matches "SQL Server"), resolved to a `MatchAny` on `metadata.candidate_id`. Both prefetches run under the same filter.
- **Dense search.** The query is embedded with the `query: ` prefix and matched by cosine similarity against `passage: ` embeddings of the chunks.
- **Sparse BM25.** FastEmbed `Qdrant/bm25` turns text into term weights (English stop-word removal and stemming); Qdrant applies IDF at query time. Only chunks sharing at least one term are returned.
- **Fusion.** Qdrant fuses the two prefetch lists with Reciprocal Rank Fusion, `score = Σ 1 / (60 + rank)`. RRF uses only ranks, so the two very different score scales never need to be calibrated.
- **Candidate grouping.** Chunks are grouped by candidate; a candidate's score is its best chunk, and the top 3 chunks are returned as evidence.

The online retriever fuses the top 40 chunks from each side; the evaluation uses a pool of 50 for hybrid and ranks every chunk in the single modes.

**Grounded answers.** `src/hr_assistant/rag/answer.py` puts the evidence blocks, each labelled `[candidate_id, section]`, into a prompt that requires a citation after every claim, forbids outside knowledge and requires the exact reply "not found in the CVs" when the evidence does not answer the question. If retrieval returns nothing, the LLM is not called at all.

## 7. Evaluation set

This set measures **candidate-level retrieval**: given a question, are the right candidates ranked high? The same questions are reused to score the generated answers (end of §8).

**Drafting.** **70 questions** in seven types were drafted. For each, candidates were proposed from two independent sources, the LLM metadata and a keyword/regex search over the anonymized CV text, and every proposed candidate was stored with its evidence (`metadata`, `cv_text` or `both`, plus a snippet). The draft is explicitly not ground truth (`verified=false`).

**Review** (log in `eval/review_log.md`, 2026-11-15). Each question was checked by reading the evidence. The rules:

1. A candidate supported **only by LLM metadata** (the term is not in the CV text) was removed. The LLM sometimes adds skills that are not written in the CV.
2. **Keyword false positives** were removed after reading the snippet (for example a word matching in an unrelated context).
3. Questions whose ground truth exists **only in LLM metadata** were dropped.

Result: **68 verified questions**. Two were removed:

- **q027** "Which candidates' highest degree is an associate degree?" — "highest degree" can only be known from the LLM's `degree_level`, so it is not a fair retrieval question.
- **q028** "Sales candidates with no college degree." — a negation that is only defined by LLM metadata; no CV text can be retrieved as evidence for something absent.

Relevance lists were corrected in **23 of the 68 questions**, removing **73 labels** in total (633 → 560 relevant candidate entries). The biggest cuts were in paraphrased questions, where keyword matching is weakest: q047 13 → 5, q039 17 → 9, q046 17 → 10.

| Type | n | Example |
|---|---:|---|
| skill_lookup | 12 | "Which candidates know SQL?" |
| paraphrased | 12 | "Who has made sure company data could be restored after a system crash?" |
| experience_filter | 10 | "HR professionals with at least 15 years of experience." |
| single_candidate_detail | 10 | "Which candidate is Pega certified?" (1 relevant) |
| education | 8 (10 drafted) | "IT candidates with a master's degree." |
| language | 8 | "Which candidates speak Spanish?" |
| job_description_match | 8 | "Job: Staff Accountant. Bachelor's degree, general ledger and account reconciliation experience." |

The median question has 8 relevant candidates; 16 questions have exactly one.

**Metrics** (`src/hr_assistant/eval/metrics.py`). Chunk rankings are turned into candidate rankings by first appearance. Recall@k = relevant candidates in the top k / min(k, number relevant), so broad questions with 20+ relevant candidates can still reach 1.0. MRR = 1 / rank of the first relevant candidate.

## 8. Results: vector vs BM25 vs hybrid

Source: `results/baseline.md` (Qdrant collection `cv_chunks`, model `intfloat/multilingual-e5-small`, FastEmbed `Qdrant/bm25`, 68 questions, 945 chunks, 150 candidates, Qdrant RRF k=60 over the top 50 chunks per retriever).

### Overall

| Mode | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|
| vector | 0.557 | 0.637 | 0.713 |
| bm25 | 0.576 | 0.608 | 0.652 |
| **hybrid** | **0.696** | **0.725** | **0.786** |

Hybrid improves Recall@5 by 14 points over vector and 12 over BM25, and MRR by 7 points over vector.

### By question type

| Type | n | R@5 vector | R@5 BM25 | R@5 hybrid | MRR vector | MRR BM25 | MRR hybrid |
|---|---:|---:|---:|---:|---:|---:|---:|
| education | 8 | 0.554 | 0.290 | **0.579** | **0.812** | 0.487 | 0.681 |
| experience_filter | 10 | 0.327 | 0.310 | **0.418** | 0.609 | 0.473 | **0.664** |
| job_description_match | 8 | 0.475 | **0.775** | 0.700 | 0.604 | **0.875** | **0.875** |
| language | 8 | 0.758 | 0.746 | **0.838** | 0.807 | 0.775 | **0.875** |
| paraphrased | 12 | 0.417 | 0.333 | **0.450** | 0.695 | 0.444 | **0.706** |
| single_candidate_detail | 10 | 0.800 | **1.000** | **1.000** | 0.543 | **0.808** | 0.687 |
| skill_lookup | 12 | 0.611 | 0.633 | **0.900** | 0.903 | 0.757 | **1.000** |

What this shows:

- **The two retrievers fail on different questions**, which is why fusion helps. On skill lookups hybrid gains 29 points of Recall@5 over vector and 27 over BM25, and puts a relevant candidate first on every question (MRR 1.000).
- **BM25 wins on long job descriptions** (Recall@5 0.775). A JD contains many exact terms ("general ledger", "reconciliation"); a small embedding model compresses the whole JD into one vector and loses them. Hybrid is pulled down by the weaker vector ranking here.
- **Vector search is needed for paraphrased questions**: BM25 gets 0.333 Recall@5 because the words in the question are not in the CV. At Recall@10, vector alone (0.475) is better than hybrid (0.433): BM25 adds noise that pushes correct candidates out of the top 10.
- **Education is the one type where hybrid ranks worse than vector** (MRR 0.681 vs 0.812): degree words ("bachelor", "science", "management") are frequent, so BM25 matches many wrong CVs and RRF lets them in.
- **Experience filters are the hardest type** (best Recall@5 0.418). Neither retriever can reason about "at least 15 years"; the eval runs without the metadata filter, and the filter itself would depend on LLM-extracted years (see Limitations).
- **Single-candidate questions** reach 1.000 Recall@5 with hybrid, but MRR (0.687) is below BM25 (0.808): the one right CV is found, not always first.

### Cross-encoder reranking (course lab 16)

Reranking was tested as a fourth mode, `hybrid_rerank`: the top 50 hybrid chunks are re-scored by the cross-encoder `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, which reads the question and each chunk together, and the chunks are re-sorted by that score before grouping by candidate (`src/hr_assistant/retrieval/hybrid.py`, `Reranker`). Source: `results/baseline.md`, `results/bootstrap_baseline_hybrid_vs_baseline_hybrid_rerank.md`.

| Mode | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|
| hybrid | **0.696** | **0.725** | **0.786** |
| hybrid + rerank | 0.603 | 0.640 | 0.716 |
| Δ (95% CI) | −0.093 [−0.174, −0.015] | −0.085 [−0.141, −0.033] | −0.070 [−0.165, +0.025] |

**Reranking made retrieval worse**, significantly for Recall@5 and Recall@10. By type it is mixed:

| Type | R@5 hybrid | R@5 rerank | MRR hybrid | MRR rerank |
|---|---:|---:|---:|---:|
| education | 0.579 | **0.604** | 0.681 | **0.771** |
| experience_filter | 0.418 | **0.503** | 0.664 | **0.672** |
| job_description_match | 0.700 | 0.700 | **0.875** | 0.854 |
| language | **0.838** | 0.617 | **0.875** | 0.580 |
| paraphrased | **0.450** | 0.433 | **0.706** | 0.603 |
| single_candidate_detail | **1.000** | 0.700 | 0.687 | **0.689** |
| skill_lookup | **0.900** | 0.700 | **1.000** | 0.847 |

- **Where it helps:** education and experience questions, which are written as full sentences ("worked for more than 10 years in…") and are answered by prose in the experience or education sections. Reading the question and passage together is what a cross-encoder is good at.
- **Where it hurts:** skill, language and single-detail lookups. Their answers are often short keyword lines in a skills or languages section. The model was trained on MS MARCO, where good answers are full sentences, so it ranks such lines low, and replacing the hybrid score removes the exact-match signal that BM25 brought.
- **Cost:** it adds about 10 seconds per question on a laptop CPU (50 pairs of up to 400 tokens), against well under a second for hybrid search.

**Decision:** reranking stays **off** by default. It can be turned on with `RERANK=1` in `.env`. A better variant to try would fuse the reranker's ranking with the hybrid ranking (RRF) instead of replacing it, or rerank only the experience and education sections.

### Answer generation

Good retrieval does not guarantee a good answer, so the generated text is evaluated separately with `src/hr_assistant/eval/generation.py`. It sends each question through the same `answer_question()` function as the web app and the MCP server.

| Metric | How it is measured | What it detects |
|---|---|---|
| Citation validity | share of cited `[candidate_id, section]` pairs that were really retrieved | invented sources |
| Citation coverage | share of answer statements that carry a citation | unsourced claims |
| Candidate precision / recall | cited candidates against the verified relevant ones (recall capped at the 5 candidates given to the LLM) | wrong or missing people |
| Faithfulness | LLM judge: share of claims supported by the cited passages | hallucinated facts |
| Relevance | LLM judge: 1 to 5, rescaled to 0 to 1 | answers beside the question |
| Refusal accuracy | six questions on topics that appear in none of the 150 CVs (airline pilot, Swahili, Haskell…) must get "not found in the CVs" | made-up answers |
| False refusal rate | the same reply on questions that do have an answer | over-cautious answers |

The first three rows and the two refusal rows are computed without an LLM. By default the run covers two questions of each type plus the six unanswerable ones, to stay within a free-tier quota; `--per_type 0` runs all 68. The scores are in `results/generation.md` and every answer is kept in `results/generation.json`.

**First scores** (2026-12-16, `groq/openai/gpt-oss-20b`). These are partial: 12 of the 20 questions had been scored, and none of the unanswerable ones, so refusal accuracy is not known yet.

| Metric | Score (12 questions) |
|---|---:|
| Citation validity | 0.917 |
| Citation coverage | 0.847 |
| Candidate precision | 0.847 |
| Candidate recall | 0.517 |
| Faithfulness | 1.000 |
| Relevance | 0.979 |
| False refusal rate | 0.000 |

- **What the LLM writes is supported by the passages it cites**, but it misses people: it cites only about half of the candidates it could. On the Systems Administrator job description it named one candidate.
- **The benchmark found a bug.** On one question (q054) the model cited its sources as `【id, section】` instead of `[id, section]`. The citations were not recognized, so that question scored 0 on every citation metric, and the web app would not have shown its references. `answer_question()` now converts these brackets. The table above was measured before the fix.

Two cautions when reading the scores: the judge is the same model that writes the answers, so it may be lenient, and precision and recall also inherit retrieval errors, because the LLM can only cite candidates it was given.

## 9. Fine-tuning experiment

### Goal and setup

The question was whether domain fine-tuning of the embedding model would improve the vector side, and through it hybrid retrieval.

Training runs in a Kaggle GPU notebook (`finetuning/train_kaggle_resume_dataset.ipynb`) on the **rest of the same dataset**. A first attempt to write the training queries with Groq was dropped because the free-tier quota only allowed 58 pairs.

| Setting | Value (`models/hr-e5-finetuned/training_info.json`) |
|---|---|
| Data | `snehaanbhawal/resume-dataset`, **all 150 project CVs excluded** |
| CVs | 2,217 train, 116 dev |
| Training pairs | 19,068 |
| Query generation | `BeIR/query-gen-msmarco-t5-base-v1` (doc2query), 2 queries per chunk, up to 4 chunks per CV; plus "*job title* candidate" → later chunk of the same CV |
| Chunks | 150-word sliding windows (stride 120) over `Resume_str` |
| Hard negatives | yes: a chunk from a different CV ranked 10–30 by the base model |
| Loss | MultipleNegativesRankingLoss, no-duplicates batch sampler |
| Base model | `intfloat/multilingual-e5-small`, max_seq_length 256 |
| Training | 2 epochs, batch 64, lr 2e-5 |

Leakage control: the notebook excludes all 150 project CVs by ID before building any pair, and `tests/test_finetuning.py` checks that this list covers every candidate used in the evaluation questions.

### Results

**Dev check (held-out Kaggle CVs, synthetic queries)** — it improved:

| Metric | Before | After |
|---|---:|---:|
| Recall@5 | 0.687 | **0.754** |
| Recall@10 | 0.761 | **0.798** |
| MRR@10 | 0.723 | **0.735** |

**Real evaluation (68 verified questions)** — it got worse (`results/comparison.md`):

| Mode | Metric | Baseline | Fine-tuned | Δ |
|---|---|---:|---:|---:|
| vector | Recall@5 | 0.557 | 0.539 | −0.019 |
| vector | Recall@10 | 0.637 | 0.614 | −0.023 |
| vector | MRR | 0.713 | 0.681 | −0.032 |
| hybrid | Recall@5 | 0.696 | 0.689 | −0.007 |
| hybrid | Recall@10 | 0.725 | 0.681 | **−0.044** |
| hybrid | MRR | 0.786 | 0.756 | −0.030 |
| bm25 | all | — | — | 0.000 (sanity check: BM25 does not use the model) |

**Significance.** `src/hr_assistant/eval/bootstrap.py` runs a paired bootstrap over the 68 questions: it resamples the per-question differences from `results/baseline.json` and `results/finetuned.json` 10,000 times (seed 0) and takes the 2.5th and 97.5th percentiles of the mean. Output: `results/bootstrap_baseline_vs_finetuned.md`.

| Mode | Metric | Δ | 95% CI | Significant? |
|---|---|---:|---|---|
| vector | Recall@5 | −0.019 | [−0.113, +0.074] | No |
| vector | Recall@10 | −0.023 | [−0.096, +0.043] | No |
| vector | MRR | −0.032 | [−0.107, +0.045] | No |
| hybrid | Recall@5 | −0.007 | [−0.072, +0.051] | No |
| hybrid | **Recall@10** | **−0.044** | **[−0.098, −0.001]** | **Yes**: the whole interval is below 0 |
| hybrid | MRR | −0.030 | [−0.097, +0.034] | No |

The vector-only changes are within noise on 68 questions. For the hybrid system, which is what users get, Recall@10 is reliably worse: fewer relevant candidates reach the top 10. The other drops point the same way but are not significant on their own.

**Per type (vector MRR):** the model got slightly better on job_description_match (+0.042) and experience_filter (+0.005) and worse on everything else, most on education (−0.115), paraphrased (−0.049) and skill_lookup (−0.049). The clearest damage is on single_candidate_detail: vector Recall@5 fell from 0.800 to 0.500 and Recall@10 from 0.900 to 0.500 (`results/finetuned.md`).

### Why the dev check and the real evaluation disagree

1. **Query-style mismatch.** The training and dev queries were both written by a T5 model trained on MS MARCO web search, so they are short keyword-like phrases copied from the chunk. The dev check measures how well the model learned *that* query style. Real recruiter questions are different: full sentences, paraphrases ("restored after a system crash"), constraints ("at least 15 years"), and long job descriptions. Improving on the synthetic distribution did not transfer.
2. **Chunk-format mismatch.** Training passages were 150-word sliding windows over the CSV text. The production index holds section-aware chunks of up to ~400 tokens from PDF parsing, labelled by section. The model was tuned on a different passage shape than the one it has to rank, and `max_seq_length` 256 means longer production chunks are truncated.
3. **Forgetting of rare terms.** Contrastive training on ~19k pairs of common CV language shifted the embedding space towards frequent HR vocabulary. Rare, specific terms that the base model handled (a certification name like "Pega", "snow plowing", specific degrees) lost weight, which matches the drop on single_candidate_detail and education. In hybrid mode this also hurts the cases where vector and BM25 used to agree on the rare-term match.

**Decision:** keep `intfloat/multilingual-e5-small` in production. To try again, the training queries would need to look like the evaluation questions (LLM-written recruiter questions, given more quota), the passages should come from the same chunker as production, and some general retrieval data should be mixed in to limit forgetting.

## 10. MCP tools and demo

`src/hr_assistant/mcp_server/server.py` is a FastMCP server over stdio (details and demo script in `docs/04_mcp.md`):

| Tool | What it does |
|---|---|
| `search_candidates(query, min_years=0, category=None, top_k=5)` | Hybrid search with metadata filters; top 3 evidence chunks per candidate |
| `get_candidate_profile(candidate_id)` | Skills, years, degree, languages, job titles and indexed section names; no personal data |
| `match_job_description(job_description, top_k=5)` | Ranks candidates against a pasted job description |
| `ask_hr_assistant(question)` | Grounded answer with `[candidate_id, section]` citations |

Safety in the server: `candidate_id` must be numeric (no path tricks), `top_k` is clamped to 1–20, evidence is cut to 600 characters, e-mails and URLs are masked again, and all logging goes to stderr because stdout carries the protocol. The embedding model is loaded in the main thread before serving; loading native libraries from a worker thread on Windows deadlocked tool calls.

`src/hr_assistant/mcp_server/client.py` is a small MCP client that starts the server, lists the tools and calls them. The demo in Claude Desktop covers five scenarios: a filtered search (IT, ≥ 5 years, Python + SQL), a profile drill-down, matching a Senior Financial Analyst job description, a cited Q&A about HR onboarding experience, and a **hallucination guard** ("Which candidates are certified commercial airline pilots?" → "not found in the CVs"). A bonus prompt shows Claude chaining search → two profiles → comparison.

## 11. Limitations

- **Years of experience are LLM-extracted.** The `min_years` filter and the experience_filter questions depend on one LLM reading of each CV. Dates in CVs are messy (overlaps, missing end dates, part-time jobs), and the value was not hand-checked. This is the weakest type in the evaluation.
- **Duplicate CVs.** CVs **19147603** and **28398216** have identical text in the source dataset. Both are indexed, so they can take two top-5 slots for the same content, and the evaluation counts them as two candidates.
- **English, US-style CVs only.** All 150 CVs are in English from one US job site with a similar layout. The sectioner and anonymizer also support French, but this was not evaluated. Results may not hold for other languages, European CV formats, or scanned PDFs (no OCR).
- **Groq rate limits.** The free tier limited the project: metadata extraction needed pacing, retries honouring `retry-after`, and caching; LLM-written fine-tuning queries had to be replaced by T5 queries; and answer generation can fail under load.
- **Small, partly self-built evaluation.** 68 questions, 150 CVs, labelled by one person. Candidates were proposed by keyword and metadata matching, so a relevant CV that uses entirely different words may be missing from the labels, which can favour BM25. Confidence intervals are wide.
- **Anonymization is regex-based.** Name detection only looks at the header lines; names elsewhere in the text (references, signatures) can remain, and the phone pattern may also catch long number sequences.
- **Answer evaluation is small.** By default 14 answerable and 6 unanswerable questions are scored, and the LLM judge is the model under test. A different judge model and a manual check of a sample would make the scores stronger.

## 12. Ethics

**Bias.** Retrieval ranks people. If the embedding model or the LLM has learned associations between words and gender, age or origin, those can change who appears in the top 5. Removing names and labelled fields reduces direct signals, but proxies remain (university names, years of graduation that reveal age, gaps, hobbies, language lists). The fine-tuning experiment also showed that a model can quietly change *which kinds* of candidates it favours while a dev metric improves. Before real use, results should be audited by group on a labelled sample, and long-gap or older-graduation CVs should be checked for systematic down-ranking.

**Privacy.** CVs are personal data under the GDPR. The system minimises it: anonymization before indexing and before any LLM call, logs that record only counts, candidate IDs instead of names, and a second masking step in every output. But the CV text is still sent to a third-party LLM API (Groq) for metadata extraction and answers; for real data this needs a legal basis, a data processing agreement, or a local model (the code already supports Ollama). Retention and deletion are supported per candidate through the delete-then-insert update path.

**Human in the loop.** The tool is designed to help a recruiter find and read evidence, not to decide. Every answer cites the CV section it comes from, unsupported questions return "not found in the CVs", and the MCP tools return evidence passages rather than scores alone. Final shortlisting and rejection must stay with a human who reads the CVs.

**EU AI Act.** AI systems used for recruitment or selection, in particular to analyse and filter applications and to evaluate candidates, are listed as **high-risk** in Annex III of the EU AI Act. A production version would need a risk management system, data governance and bias checks on training and evaluation data, technical documentation and logging, transparency to candidates, human oversight, and accuracy and robustness testing. This project covers parts of that (documented evaluation, logging, citations, human review) but is a prototype and is not compliant as it stands.

## 13. Reproducing the results

```bash
docker compose up -d                     # Qdrant server, dashboard at http://localhost:6333/dashboard
python -m hr_assistant.ingestion.download
python -m hr_assistant.ingestion.subset
python -m hr_assistant.ingestion.ingest_all
python -m hr_assistant.eval.retrieval --run_name baseline
python -m hr_assistant.eval.retrieval --run_name finetuned --model models/hr-e5-finetuned
python -m hr_assistant.eval.bootstrap
python -m hr_assistant.eval.generation
python -m hr_assistant.mcp_server.client # starts the MCP server and calls its tools
python -m hr_assistant.api.main                   # web app at http://localhost:8000
pytest                                   # uses Qdrant's in-memory mode, no Docker needed
```

