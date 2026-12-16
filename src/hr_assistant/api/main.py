"""REST API for the React frontend (FastAPI). Reuses the MCP server's tool functions.

Run:  python -m hr_assistant.api.main        -> http://localhost:8000
Serves the built React app (frontend/dist) at / and the JSON API under /api.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import sys
import tempfile
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
# The embedding model is cached locally: skip Hugging Face network checks (slow cold start).
# Offline only once the FastEmbed BM25 files are cached (first run downloads them).
os.environ.setdefault("HF_HUB_OFFLINE", "1" if (ROOT / "models" / "fastembed_cache").is_dir() else "0")
os.environ.setdefault("TRANSFORMERS_OFFLINE", os.environ["HF_HUB_OFFLINE"])

from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from hr_assistant.ingestion.pipeline import ingest_cv  # noqa: E402
from hr_assistant.mcp_server import server as tools  # noqa: E402  (same functions as the MCP tools)

DIST = ROOT / "frontend" / "dist"
DISCLAIMER = "Decision support only - final hiring decisions are made by humans."
CATEGORIES = ["DESIGNER", "ENGINEERING", "FINANCE", "HR", "INFORMATION-TECHNOLOGY", "SALES"]
ALLOWED_SUFFIXES = {".pdf", ".docx"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
PORT = 8000

app = FastAPI(title="HR CV Assistant API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])


class SearchIn(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    min_years: int = Field(0, ge=0, le=60)
    category: str | None = None
    top_k: int = Field(5, ge=1, le=20)


class MatchIn(BaseModel):
    job_description: str = Field(min_length=1, max_length=8000)
    top_k: int = Field(5, ge=1, le=20)


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


def candidate_id_for(filename: str) -> str:
    """Numeric anonymized ID: the file stem if numeric, else a stable hash of the stem.

    Re-uploading a file with the same name therefore updates the same candidate.
    """
    stem = Path(filename).stem.strip()
    if re.fullmatch(r"\d{1,20}", stem):
        return stem
    return str(int(hashlib.sha1(stem.lower().encode("utf-8")).hexdigest(), 16) % 10**8).zfill(8)


def _count_candidates() -> int:
    return len(tools.get_retriever().index.candidate_ids())


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "candidates": _count_candidates(), "categories": CATEGORIES,
            "disclaimer": DISCLAIMER}


@app.post("/api/search")
def search(body: SearchIn) -> dict:
    return tools.search_candidates(body.query, body.min_years, body.category, body.top_k)


@app.post("/api/match")
def match(body: MatchIn) -> dict:
    return tools.match_job_description(body.job_description, body.top_k)


@app.post("/api/ask")
def ask(body: AskIn) -> dict:
    try:
        return tools.ask_hr_assistant(body.question)
    except Exception as exc:  # LLM provider errors (rate limits, network) -> readable message
        raise HTTPException(status_code=503, detail=f"Answer generation failed: {type(exc).__name__}: {exc}")


@app.get("/api/results")
def results() -> dict:
    """Overall evaluation numbers from results/*.json, for the Method & results page."""
    def load(name: str) -> dict | None:
        path = ROOT / "results" / f"{name}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    base, ft = load("baseline"), load("finetuned")
    if not base:
        raise HTTPException(status_code=404, detail="No evaluation results yet. Run: python -m hr_assistant.eval.retrieval --run_name baseline")
    overall = lambda run: {m: v["overall"] for m, v in run["summary"].items()}
    by_type = {m: {t: r["mrr"] for t, r in v["by_type"].items()} for m, v in base["summary"].items()}
    return {"meta": {k: base["meta"].get(k) for k in ("n_questions", "n_chunks", "n_candidates", "model",
                                                      "sparse_model", "rerank_model", "pool", "timestamp")},
            "baseline": overall(base), "finetuned": overall(ft) if ft else None, "mrr_by_type": by_type}


@app.get("/api/candidates/{candidate_id}")
def profile(candidate_id: str) -> dict:
    res = tools.get_candidate_profile(candidate_id)
    if "error" in res:
        raise HTTPException(status_code=404 if res["error"] == "candidate not found" else 400,
                            detail=res["error"])
    return res


@app.post("/api/upload")
async def upload(files: list[UploadFile] = File(...), category: str = Form("")) -> dict:
    index = tools.get_retriever().index
    report, ok = [], 0
    for f in files:
        suffix = Path(f.filename or "").suffix.lower()
        if suffix not in ALLOWED_SUFFIXES:
            report.append({"file": f.filename, "status": "error", "detail": "only PDF or DOCX"})
            continue
        data = await f.read()
        if len(data) > MAX_UPLOAD_BYTES:
            report.append({"file": f.filename, "status": "error", "detail": "file larger than 10 MB"})
            continue
        cid = candidate_id_for(f.filename)
        exists = index.count_chunks(cid) > 0
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"{cid}{suffix}"
            path.write_bytes(data)
            try:
                res = ingest_cv(path, cid, category.strip().upper(), index=index,
                                refresh_metadata=exists)
            except Exception as exc:  # noqa: BLE001
                report.append({"file": f.filename, "status": "error", "detail": f"{type(exc).__name__}: {exc}"})
                continue
        ok += 1
        report.append({"file": f.filename, "candidate_id": cid, "status": "updated" if exists else "added",
                       "chunks": res["added"]})
    return {"results": report, "candidates": _count_candidates()}


# ---- React app (built files) ----
if (DIST / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")


@app.get("/{full_path:path}", include_in_schema=False)
def spa(full_path: str):
    index_html = DIST / "index.html"
    if full_path.startswith("api/") or not index_html.exists():
        raise HTTPException(status_code=404, detail="Not found (build the frontend: cd frontend, npm install, npm run build)")
    return FileResponse(index_html)


def main() -> None:
    import uvicorn

    with socket.socket() as s:  # another server on this port would answer instead of this app
        s.settimeout(1)
        if s.connect_ex(("127.0.0.1", PORT)) == 0:
            raise SystemExit(f"Port {PORT} is already used by another program (or this app is already running). "
                             "Stop it, then start again.")
    tools.warm_up()  # load models in the main thread first (avoids a Windows DLL deadlock)
    print(f"HR CV Assistant running at http://localhost:{PORT}", flush=True)
    if "--open" in sys.argv:
        threading.Timer(1.5, webbrowser.open, [f"http://localhost:{PORT}"]).start()
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="info")


if __name__ == "__main__":
    main()
