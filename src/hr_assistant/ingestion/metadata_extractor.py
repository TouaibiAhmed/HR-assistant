"""Extract structured CV metadata with one LLM call per CV, validated and cached."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

from hr_assistant import config

DEGREE_LEVELS = ["none", "high_school", "associate", "bachelor", "master", "phd", "other"]
MAX_CHARS = 8000  # fewer tokens per call = fewer rate-limit hits

PROMPT = """You extract structured data from an anonymized CV. Reply with ONLY a JSON object:
{{"years_experience": <integer, total years of professional experience, 0 if unknown>,
 "skills": [<up to 20 short skill strings>],
 "degree_level": one of {levels},
 "languages": [<spoken languages>],
 "job_titles": [<job titles held>]}}
Do not include any personal identifiers.

CV:
\"\"\"
{text}
\"\"\""""


def _cache_path(candidate_id: str, cache_dir: Path) -> Path:
    """Return the cache file path for a candidate."""
    return cache_dir / f"{candidate_id}.json"


def _parse_json(raw: str) -> dict:
    """Parse a JSON object from an LLM reply, tolerating code fences."""
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        raise ValueError("No JSON object in LLM reply")
    return json.loads(match.group(0))


def _str_list(value: object) -> list[str]:
    """Coerce a value into a de-duplicated list of non-empty strings."""
    if not isinstance(value, list):
        return []
    out = [str(v).strip() for v in value if str(v).strip()]
    return list(dict.fromkeys(out))


def validate_metadata(data: dict, candidate_id: str, category: str) -> dict:
    """Validate/normalise raw LLM output into the final metadata schema."""
    try:
        years = max(0, min(60, int(float(data.get("years_experience", 0)))))
    except (TypeError, ValueError):
        years = 0
    degree = str(data.get("degree_level", "other")).lower().replace(" ", "_")
    return {
        "candidate_id": candidate_id,
        "category": category,
        "years_experience": years,
        "skills": _str_list(data.get("skills")),
        "degree_level": degree if degree in DEGREE_LEVELS else "other",
        "languages": _str_list(data.get("languages")),
        "job_titles": _str_list(data.get("job_titles")),
    }


def extract_metadata(text: str, candidate_id: str, category: str,
                     cache_dir: Path | None = None,
                     llm: Callable[..., str] | None = None, use_cache: bool = True) -> dict:
    """Return validated metadata for a CV, calling the LLM only if not cached."""
    cache_dir = Path(cache_dir) if cache_dir else Path(config.PROCESSED_DIR)
    path = _cache_path(candidate_id, cache_dir)
    if use_cache and path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    if llm is None:
        from hr_assistant.rag.llm_client import generate as llm
    prompt = PROMPT.format(levels=DEGREE_LEVELS, text=text[:MAX_CHARS])
    meta = validate_metadata(_parse_json(llm(prompt, json_mode=True)), candidate_id, category)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta
