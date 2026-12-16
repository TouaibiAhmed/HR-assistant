# Step 5: web interface

**Goal:** let a recruiter use the system without a terminal.

- **Backend:** `src/hr_assistant/api/main.py` (FastAPI). It calls the same functions as the MCP tools, so both give the
  same results.
- **Frontend:** `frontend/` (React + Vite). The built version in `frontend/dist/` is served by the backend.

| Page | What it does | Endpoint |
|---|---|---|
| Ask a question | Answer with numbered references to the CV passages | `POST /api/ask` |
| Search candidates | Hybrid search with filters and highlighted words | `POST /api/search` |
| Match a job post | Ranks candidates against a job description | `POST /api/match` |
| Add CVs | Uploads PDF or DOCX files; the same file name updates the candidate | `POST /api/upload` |
| Method and results | Pipeline and retrieval scores, read from `results/` | `GET /api/results` |

Selecting a candidate opens the anonymized profile (`GET /api/candidates/{id}`).

Start it with `run.bat`; the browser opens at http://localhost:8000. If another program already uses port 8000, the app
says so: stop that program and start again.

## Likely questions

- **Why are uploads limited to 10 MB and to PDF or DOCX?** To reject unexpected files before parsing them.
- **What does the user see when the LLM quota runs out?** A readable error; search and matching still work because they
  do not call the LLM.
