# React frontend

Vite + React 18, with Source Serif 4 and IBM Plex Sans bundled locally (works offline).

Views: **Ask a question** (answers with numbered references to CV passages), **Search candidates**
(hybrid search with filters), **Match a job post**, **Add CVs**, and **Method and results** (pipeline figure
and evaluation tables, read from `results/*.json` through `GET /api/results`). Selecting a candidate opens
its profile.

- `dist/` is the production build; the FastAPI backend (`src/api/main.py`) serves it at http://localhost:8000.
- On Windows: double-click `run_app.bat` in the project root.

Development (needs Node.js 18+):

```bash
cd frontend
npm install
npm run dev        # http://localhost:5173, /api is proxied to the backend on :8000
npm run build      # rebuilds dist/
```
