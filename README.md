# HR CV Assistant

Ask questions about a pool of CVs in plain language and get answers that **cite the exact CV passages** they come from.

HR CV Assistant is a **hybrid RAG** (retrieval-augmented generation) system over 150 anonymized CVs. It combines
semantic search and keyword search, then lets an LLM answer **only** from the passages it found. It runs as a
**web app** and as an **MCP server** that AI assistants such as Claude Desktop can call.

> Decision support only: hiring decisions stay with a person who reads the CVs.

---

## Table of contents

1. [Features](#features)
2. [How it works](#how-it-works)
3. [Architecture](#architecture)
4. [Tech stack](#tech-stack)
5. [Models](#models)
6. [Project structure](#project-structure)
7. [Getting started](#getting-started)
8. [Configuration](#configuration)
9. [Usage](#usage)
10. [Evaluation and results](#evaluation-and-results)
11. [Fine-tuning experiment](#fine-tuning-experiment)
12. [Tests](#tests)
13. [Limitations](#limitations)
14. [Privacy and responsible use](#privacy-and-responsible-use)
15. [Documentation](#documentation)

---

## Features

| Feature | Description |
|---|---|
| **Ask a question** | Natural-language questions answered with `[candidate_id, section]` citations |
| **Search candidates** | Hybrid search with filters on category and years of experience |
| **Match a job post** | Paste a job description and rank the best-matching candidates |
| **Add CVs** | Upload PDF or DOCX files; uploading the same file name again updates that candidate |
| **Candidate profile** | Skills, experience, degree, languages and job titles, with no personal data |
| **Grounding guard** | Replies "not found in the CVs" instead of inventing an answer |
| **MCP server** | The same 4 functions exposed as tools for AI assistants |
| **Benchmarks** | Retrieval and answer-quality evaluations with significance tests |

---

## How it works

### 1. Indexing a CV

```
CV file ──► Parse ──► Anonymize ──► Split by section ──┬──► Embed (dense + BM25) ──► Qdrant
(PDF/DOCX)                                             └──► LLM extracts metadata ──┘
```

1. **Parse** – the text is extracted from the PDF or DOCX file.
2. **Anonymize** – e-mails, phone numbers, URLs, addresses, header names and personal fields are removed.
3. **Split** – the CV is cut by section (summary, experience, education, skills, languages…). Sections longer than
   400 words are split into overlapping 400-word passages (50-word overlap).
4. **Extract metadata** – one LLM call per CV returns years of experience, skills, degree, languages and job titles.
   The result is validated and cached.
5. **Index** – each passage is stored in Qdrant with a dense vector, a BM25 sparse vector and its metadata.
   Re-indexing a candidate deletes their old passages first, so there are never duplicates.

### 2. Answering a question

```
Question ──► Filters ──► Dense search ──┐
                     └─► BM25 search ───┴─► RRF fusion ──► Group by candidate ──► LLM ──► Cited answer
```

1. Optional filters (category, minimum years) are applied in Qdrant.
2. **Dense search** finds passages with the same meaning; **BM25** finds the exact words.
3. **Reciprocal Rank Fusion** (k = 60) merges both rankings using ranks only, so the two score scales never need
   calibrating.
4. Passages are grouped by candidate; a candidate's score is their best passage, and their 3 best passages are kept
   as evidence.
5. The top 5 candidates' passages are sent to the LLM, which must cite a source after every claim. If nothing is
   retrieved, the LLM is not called at all.

---

## Architecture

```mermaid
flowchart TB
    subgraph Access
        WEB[React web app]
        CLAUDE[MCP client<br/>e.g. Claude Desktop]
    end

    subgraph Services
        API[FastAPI backend<br/>/api routes]
        MCP[MCP server<br/>4 shared tools]
    end

    subgraph Core
        ING[Ingestion<br/>parse · anonymize · split · metadata]
        RET[Hybrid retrieval<br/>filters · dense + BM25 · RRF]
        RAG[Cited answers<br/>grounded prompt]
    end

    subgraph Data
        QD[(Qdrant in Docker<br/>dense + sparse vectors)]
        LLM[LLM<br/>Gemini · Groq · Ollama]
    end

    WEB -- HTTP/JSON --> API
    CLAUDE -- stdio --> MCP
    API -- reuses --> MCP
    API -- CV upload --> ING
    MCP --> RET
    MCP --> RAG
    RAG --> RET
    ING -- write --> QD
    RET -- read --> QD
    ING -- metadata --> LLM
    RAG -- prompt --> LLM
```

The web API calls the **same functions** as the MCP tools, so both always return the same results.

---

## Tech stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ |
| Web backend | FastAPI, Uvicorn, Pydantic |
| Frontend | React 18, Vite 5, plain CSS |
| CV parsing | PyMuPDF (PDF), python-docx (Word) |
| Vector database | Qdrant (Docker Compose) |
| RAG framework | LangChain (`langchain-qdrant`, `langchain-huggingface`) |
| Embeddings | sentence-transformers, FastEmbed |
| LLM providers | Google Gemini, Groq, Ollama (local) |
| AI tool protocol | MCP (FastMCP) |
| Fine-tuning | Kaggle GPU notebook, sentence-transformers |
| Tests | pytest, httpx |

---

## Models

| Model | Type | Where it is used | Status |
|---|---|---|---|
| `intfloat/multilingual-e5-small` | Dense embedding model | Embeds each passage at indexing and each question at search time (`retrieval/embedder.py`) | **Active** |
| `Qdrant/bm25` | Sparse keyword model (statistical) | Same places as E5, in parallel, for exact terms like "SQL" | **Active** |
| Gemini, Groq or Ollama LLM | Generative LLM | Metadata extraction, cited answers, and the evaluation judge (`rag/llm_client.py`) | **Active** (chosen in `.env`) |
| `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | Cross-encoder re-ranker | Optional re-ranking after hybrid search | **Off** – it lowered the scores |
| `BeIR/query-gen-msmarco-t5-base-v1` | Text-to-text (T5) | Writes synthetic training questions in the fine-tuning notebook | Training only |
| `hr-e5-finetuned` | Fine-tuned E5 | Compared against the base model | **Not used** – it scored lower |

Default LLMs: `gemini-2.0-flash` (Gemini), `openai/gpt-oss-20b` (Groq), `llama3.1` (Ollama).

| App action | E5 | BM25 | LLM |
|---|:---:|:---:|:---:|
| Add a CV | ✓ | ✓ | ✓ |
| Search / match a job post | ✓ | ✓ | – |
| Ask a question | ✓ | ✓ | ✓ |

Search and job matching keep working even when the LLM quota runs out.

---

## Project structure

```
HR-assistant/
├── src/hr_assistant/
│   ├── config.py              # settings loaded from .env
│   ├── ingestion/             # step 1: build the index
│   │   ├── download.py        #   download the Kaggle CV dataset
│   │   ├── subset.py          #   pick 150 CVs (25 per category, seed 42)
│   │   ├── parser.py          #   text from PDF / DOCX / TXT
│   │   ├── anonymizer.py      #   remove personal data
│   │   ├── sectioner.py       #   split by section, then into passages
│   │   ├── metadata_extractor.py  # LLM metadata, validated and cached
│   │   ├── indexer.py         #   Qdrant collection (dense + sparse)
│   │   ├── pipeline.py        #   ingest one CV (with updates)
│   │   └── ingest_all.py      #   ingest every CV, resumable
│   ├── retrieval/             # step 2: search
│   │   ├── embedder.py        #   E5 and BM25 models
│   │   └── hybrid.py          #   filters, hybrid search, RRF, re-ranker
│   ├── rag/                   # step 3: answers
│   │   ├── answer.py          #   grounded prompt with citations
│   │   └── llm_client.py      #   Gemini / Groq / Ollama, retries, fallback
│   ├── mcp_server/            # step 4: AI tool access
│   │   ├── server.py          #   4 MCP tools
│   │   └── client.py          #   demo client
│   ├── api/main.py            # step 5: FastAPI backend + serves the frontend
│   └── eval/                  # step 6: benchmarks
│       ├── retrieval.py       #   Recall@k and MRR
│       ├── generation.py      #   answer quality
│       ├── metrics.py         #   metric functions
│       └── bootstrap.py       #   significance test
├── frontend/                  # React app (dist/ = built version)
├── finetuning/                # Kaggle notebook + pipeline script
├── eval/                      # 68 verified questions + review log
├── results/                   # benchmark outputs
├── docs/                      # step-by-step docs, report, specification
├── tests/                     # pytest suite
├── data/                      # CVs and metadata (not in Git)
├── docker-compose.yml         # Qdrant service
├── run.bat                    # one-click launcher for Windows
├── requirements.txt
└── .env.example               # configuration template
```

---

## Getting started

### Requirements

- **Python 3.11 or newer**
- **[Docker Desktop](https://www.docker.com/products/docker-desktop/)**, started
- An API key for **Gemini** or **Groq**, or a local **Ollama** install
- A **Kaggle** account to download the CV dataset ([create an API token](https://www.kaggle.com/settings))
- Node.js 18+ only if you want to modify the frontend

### Option A – Windows, one click

Double-click **`run.bat`**. It does whatever is missing, then opens http://localhost:8000:

1. creates `.env` and opens it so you can add your LLM key;
2. starts Qdrant in Docker;
3. creates a virtual environment and installs the packages;
4. downloads the dataset, keeps 150 CVs and indexes them (first time only, one LLM call per CV);
5. starts the web app.

Run `run.bat eval` to run the tests and the answer benchmark instead.

### Option B – Any system, step by step

```bash
# 1. Environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .

# 2. Configuration
cp .env.example .env               # then add your LLM key

# 3. Vector database
docker compose up -d               # dashboard: http://localhost:6333/dashboard

# 4. Data and index
python -m hr_assistant.ingestion.download
python -m hr_assistant.ingestion.subset
python -m hr_assistant.ingestion.ingest_all    # resumable if interrupted

# 5. Web app
python -m hr_assistant.api.main                # http://localhost:8000
```

---

## Configuration

All settings live in `.env` (copy it from `.env.example`). It is ignored by Git.

| Variable | Purpose | Default |
|---|---|---|
| `LLM_PROVIDER` | `gemini`, `groq` or `ollama` | `gemini` |
| `GEMINI_API_KEY` / `GEMINI_MODEL` | Gemini access | `gemini-2.0-flash` |
| `GROQ_API_KEY` / `GROQ_MODEL` | Groq access | `openai/gpt-oss-20b` |
| `OLLAMA_BASE_URL` / `OLLAMA_MODEL` | Local Ollama server | `llama3.1` |
| `LLM_FALLBACK_PROVIDER` | Second provider used when the first hits its quota | empty |
| `LLM_CALL_DELAY_SECONDS` | Pause between LLM calls | `4` |
| `QDRANT_URL` / `QDRANT_COLLECTION` | Qdrant server and collection | `http://localhost:6333` / `cv_chunks` |
| `EMBEDDING_MODEL` / `SPARSE_MODEL` | Search models | E5-small / BM25 |
| `RERANK` | Turn on the cross-encoder re-ranker | `0` |

> If you change `EMBEDDING_MODEL`, rebuild the index: vectors from different models cannot be compared.

---

## Usage

### Web app

| Page | What it does | Endpoint |
|---|---|---|
| Ask a question | Cited answer with numbered references | `POST /api/ask` |
| Search candidates | Hybrid search with filters and highlighted words | `POST /api/search` |
| Match a job post | Ranks candidates against a job description | `POST /api/match` |
| Add CVs | Uploads PDF/DOCX files (10 MB max each) | `POST /api/upload` |
| Method and results | Pipeline and benchmark scores | `GET /api/results` |

Clicking a candidate opens their anonymized profile (`GET /api/candidates/{id}`).

To work on the interface:

```bash
cd frontend
npm install
npm run dev      # development server on port 5173, API calls proxied to port 8000
npm run build    # rebuild frontend/dist
```

### MCP server

| Tool | Purpose |
|---|---|
| `search_candidates(query, min_years, category, top_k)` | Filtered hybrid search with evidence passages |
| `get_candidate_profile(candidate_id)` | Structured, anonymized profile |
| `match_job_description(job_description, top_k)` | Rank candidates against a job post |
| `ask_hr_assistant(question)` | Grounded answer with citations |

Try it with the included demo client:

```bash
python -m hr_assistant.mcp_server.client          # search, profile, job matching
python -m hr_assistant.mcp_server.client --ask    # also cited answers (uses the LLM)
```

To connect **Claude Desktop**, add this to its config (Settings › Developer › Edit Config), replacing the paths:

```json
{
  "mcpServers": {
    "hr-cv-assistant": {
      "command": "C:\\path\\to\\HR-assistant\\.venv\\Scripts\\python.exe",
      "args": ["C:\\path\\to\\HR-assistant\\src\\hr_assistant\\mcp_server\\server.py"]
    }
  }
}
```

---

## Evaluation and results

The project evaluates **retrieval** and **generated answers** separately, on 68 questions checked by hand against the
CVs (7 types: skills, paraphrases, experience, education, languages, job descriptions, single-candidate details).

### Retrieval

| Method | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|
| Dense only (E5) | 0.557 | 0.637 | 0.713 |
| BM25 only | 0.576 | 0.608 | 0.652 |
| **Hybrid (RRF)** | **0.696** | **0.725** | **0.786** |
| Hybrid + cross-encoder re-ranking | 0.603 | 0.640 | 0.716 |

- **Recall@k**: share of the right candidates found in the top k results.
- **MRR**: how high the first right candidate is ranked.

Hybrid search wins because the two searches fail on different questions: BM25 is best on job descriptions, dense
search on paraphrases. Re-ranking lowered Recall@5 and Recall@10 significantly, so it is off.

### Answer generation

A custom RAG benchmark that combines **rule-based citation metrics** with an **LLM-as-a-judge**:

| Metric | Method | Score |
|---|---|---:|
| Citation validity – cited passages were really retrieved | Rule-based | 0.917 |
| Citation coverage – statements that carry a citation | Rule-based | 0.847 |
| Candidate precision – cited candidates are correct | Rule-based | 0.847 |
| Candidate recall – expected candidates are mentioned | Rule-based | 0.517 |
| Faithfulness – claims supported by the passages | LLM judge | 1.000 |
| Relevance – the answer addresses the question | LLM judge | 0.979 |
| False refusal rate (lower is better) | Rule-based | 0.000 |

These scores are **partial**: 12 of the 20 planned questions were scored with `openai/gpt-oss-20b`, and the 6
questions that should be refused are not scored yet.

### Statistical significance

`eval/bootstrap.py` resamples the 68 questions 10,000 times. A difference is significant when its 95% confidence
interval does not contain zero.

```bash
python -m hr_assistant.eval.retrieval --run_name baseline   # retrieval benchmark
python -m hr_assistant.eval.generation                      # answer benchmark
python -m hr_assistant.eval.bootstrap                       # significance test
```

Full results are in [`results/`](results/).

---

## Fine-tuning experiment

**Goal:** check whether teaching the embedding model CV vocabulary improves search.

**What was done** (Kaggle GPU, [`finetuning/`](finetuning/)):

1. The project's 150 CVs were **excluded** to keep the final test fair (2,217 CVs for training, 116 for a quick check).
2. CVs were cut into 150-word passages.
3. A T5 model wrote 2 search queries per passage; job titles were added as extra queries.
4. **Hard negatives** were added: similar passages from a different CV.
5. E5 was trained on **19,068 pairs** for 2 epochs (batch 64, learning rate 2e-5, MultipleNegativesRankingLoss).

**Results:**

| Test | Metric | Base | Fine-tuned |
|---|---|---:|---:|
| Quick check (synthetic questions) | Recall@5 | 0.687 | **0.754** |
| Real questions, hybrid search | Recall@5 | **0.696** | 0.689 |
| | Recall@10 | **0.725** | 0.681 |
| | MRR | **0.786** | 0.756 |

The model improved on synthetic questions but got worse on the real ones; the hybrid Recall@10 drop is statistically
significant. The likely causes: training queries look like short web searches rather than recruiter questions, and
training passages differ from the app's section-based passages. **The base model is kept.**

```bash
python finetuning/run_finetuning.py   # needs kaggle.json; runs every missing stage
```

---

## Tests

```bash
pytest
```

The suite covers ingestion, retrieval, metrics, answer evaluation, the MCP server, the web API and fine-tuning data
leakage. It uses Qdrant's in-memory mode, so it needs **no Docker, no API key and no model download**.

---

## Limitations

- **Experience years come from the LLM** and were not checked by hand.
- **Anonymization is pattern-based**: names are only searched in the first lines, and some year ranges such as
  `2010 - 2014` are masked as phone numbers.
- **English CVs only** were evaluated; French headings are supported but untested. Scanned PDFs need OCR, which is
  not included.
- **Small evaluation set**: 68 questions labelled by one person, and the answer judge is the same LLM that writes the
  answers.
- **No authentication**: the app listens on `127.0.0.1` only and must not be exposed publicly as it is.

---

## Privacy and responsible use

- CVs are anonymized **before** indexing and before any LLM call.
- Logs record only the **type and count** of removed data, never the values.
- Candidates are shown by numeric ID only, and outputs are masked a second time.
- CV text is still sent to the chosen LLM provider. With real data, use Ollama or a provider agreement.
- Recruitment AI is classified as **high-risk** under the EU AI Act. This is a prototype for decision support, not
  automated hiring.

---

## Documentation

| Document | Content |
|---|---|
| [1. Ingestion](docs/01_ingestion.md) | Parsing, anonymization, splitting, metadata |
| [2. Retrieval](docs/02_retrieval.md) | Hybrid search and RRF |
| [3. Answers](docs/03_answers.md) | Grounded prompt and citations |
| [4. MCP](docs/04_mcp.md) | Tools and Claude Desktop demo |
| [5. Interface](docs/05_interface.md) | Web pages and API |
| [6. Evaluation](docs/06_evaluation.md) | Benchmarks and metrics |
| [Technical report](docs/report.md) | Full report with analysis |
| [Cahier des charges](docs/Cahier%20des%20charges%20HR%20CV%20Assistant.docx) | Specification document (French) |

---

*AI Engineering course project.*
