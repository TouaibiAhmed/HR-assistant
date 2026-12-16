"""Review the draft evaluation questions one by one.

    streamlit run scripts/review_questions.py

* Reads   data/evaluation/questions_draft.json  (never modified)
* Accepted (optionally edited) questions -> data/evaluation/questions.json  (verified=true)
* Every decision (accepted / rejected)   -> data/evaluation/review_state.json
  so you can stop and resume at any time.
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EVAL_DIR = ROOT / "data" / "evaluation"
DRAFT = EVAL_DIR / "questions_draft.json"
ACCEPTED = EVAL_DIR / "questions.json"
STATE = EVAL_DIR / "review_state.json"
PROCESSED = ROOT / "data" / "processed"
SUBSET = ROOT / "data" / "subset"

TYPES = ["skill_lookup", "experience_filter", "education", "language", "paraphrased",
         "job_description_match", "single_candidate_detail"]
SOURCE_BADGE = {"both": "🟢 both", "mixed": "🟡 mixed", "metadata_only": "🟠 metadata only",
                "cv_text_only": "🔵 CV text only"}


# ------------------------------------------------------------------------ storage
def read_json(path: Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data) -> None:
    """Atomic write so a crash never leaves a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def save_decision(q: dict, decision: str, edited: dict | None = None) -> None:
    state = read_json(STATE, {})
    accepted = {x["id"]: x for x in read_json(ACCEPTED, [])}
    if decision == "accepted":
        accepted[q["id"]] = {**edited, "verified": True}
    else:
        accepted.pop(q["id"], None)
    state[q["id"]] = {"decision": decision, "at": datetime.now().isoformat(timespec="seconds")}
    write_json(ACCEPTED, sorted(accepted.values(), key=lambda x: x["id"]))
    write_json(STATE, state)


# --------------------------------------------------------------------- candidates
@st.cache_data
def all_candidate_ids() -> list[str]:
    return sorted(p.stem for p in PROCESSED.glob("*.json"))


@st.cache_data
def candidate_meta(cid: str) -> dict:
    p = PROCESSED / f"{cid}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


@st.cache_data(show_spinner="Parsing CV...")
def candidate_text(cid: str) -> str:
    from src.ingestion.anonymizer import anonymize
    from src.ingestion.parser import extract_text
    pdf = SUBSET / f"{cid}.pdf"
    return anonymize(extract_text(pdf)).text if pdf.exists() else ""


# ----------------------------------------------------------------------------- UI
st.set_page_config(page_title="Review evaluation questions", layout="wide")

if not DRAFT.exists():
    st.error(f"{DRAFT.relative_to(ROOT)} not found. Run scripts/draft_eval_questions.py first.")
    st.stop()

draft: list[dict] = read_json(DRAFT, [])
state: dict = read_json(STATE, {})
accepted_by_id = {x["id"]: x for x in read_json(ACCEPTED, [])}

# Sidebar: progress + filters
n_acc = sum(1 for v in state.values() if v["decision"] == "accepted")
n_rej = sum(1 for v in state.values() if v["decision"] == "rejected")
st.sidebar.metric("Reviewed", f"{n_acc + n_rej} / {len(draft)}")
st.sidebar.write(f"✅ accepted: {n_acc}  ❌ rejected: {n_rej}")
st.sidebar.progress((n_acc + n_rej) / max(len(draft), 1))

status_filter = st.sidebar.radio("Show", ["Pending", "All", "Accepted", "Rejected"])
type_filter = st.sidebar.multiselect("Types", TYPES, default=TYPES)


def status_of(qid: str) -> str:
    return state.get(qid, {}).get("decision", "pending")


visible = [q for q in draft if q["type"] in type_filter and
           (status_filter == "All" or status_of(q["id"]) == status_filter.lower())]
if not visible:
    st.success("Nothing left to review with these filters. 🎉")
    st.stop()

ids = [q["id"] for q in visible]
if st.session_state.get("current") not in ids:
    st.session_state.current = ids[0]
pick = st.sidebar.selectbox("Question", ids, index=ids.index(st.session_state.current),
                            format_func=lambda i: f"{i} · {status_of(i)}")
st.session_state.current = pick
q = next(x for x in visible if x["id"] == pick)
# If already accepted, start from the edited version.
base = accepted_by_id.get(q["id"], q)

st.caption(f"{q['id']} · draft type: {q['type']} · status: **{status_of(q['id'])}**")
st.warning("Draft proposals come from metadata + keyword search. They are NOT ground truth: "
           "check every candidate against the CV before accepting.", icon="⚠️")
if q.get("notes"):
    st.info(q["notes"])

k = q["id"]  # widget keys are per-question so edits don't leak between questions
question_text = st.text_area("Question", base["question"], key=f"q_{k}")
qtype = st.selectbox("Type", TYPES, index=TYPES.index(base["type"]) if base["type"] in TYPES else 0, key=f"t_{k}")
relevant = st.multiselect("Relevant candidates (add or remove)", all_candidate_ids(),
                          default=[c for c in base["relevant_candidates"] if c in all_candidate_ids()],
                          key=f"r_{k}")
notes = st.text_input("Reviewer notes (optional)", base.get("reviewer_notes", ""), key=f"n_{k}")

c1, c2, c3, _ = st.columns([1, 1, 1, 4])
if c1.button("✅ Accept", type="primary", use_container_width=True, disabled=not relevant):
    edited = {"id": q["id"], "question": question_text.strip(), "type": qtype,
              "relevant_candidates": sorted(relevant),
              "evidence": [e for e in q["evidence"] if e["candidate_id"] in relevant],
              "reviewer_notes": notes}
    save_decision(q, "accepted", edited)
    st.toast(f"{q['id']} accepted")
    st.rerun()
if c2.button("❌ Reject", use_container_width=True):
    save_decision(q, "rejected")
    st.toast(f"{q['id']} rejected")
    st.rerun()
if c3.button("⏭ Skip", use_container_width=True):
    i = ids.index(q["id"])
    st.session_state.current = ids[(i + 1) % len(ids)]
    st.rerun()
if not relevant:
    st.caption("Accept is disabled until at least one relevant candidate is selected.")

# Evidence
st.subheader(f"Evidence ({len(q['evidence'])} proposed candidates)")
added = [c for c in relevant if c not in q["relevant_candidates"]]
if added:
    st.caption(f"Added by you (no draft evidence): {', '.join(added)}")
for ev in q["evidence"]:
    cid = ev["candidate_id"]
    mark = "☑" if cid in relevant else "☐"
    meta = candidate_meta(cid)
    with st.expander(f"{mark} {cid} · {SOURCE_BADGE.get(ev['match_source'], ev['match_source'])} · "
                     f"{meta.get('category', '')} · {meta.get('years_experience', '?')} yrs · "
                     f"{meta.get('degree_level', '?')}"):
        for chk in ev["checks"]:
            st.markdown(f"**{chk['condition']}** — matched in `{chk['source']}`")
            if chk.get("metadata"):
                st.code(chk["metadata"], language=None)
            if chk.get("cv_snippet"):
                st.markdown(f"> {chk['cv_snippet']}")

# Full-CV lookup for verification
st.subheader("Check a CV")
cv_id = st.selectbox("Candidate", [""] + all_candidate_ids(), key=f"cv_{k}")
if cv_id:
    find = st.text_input("Highlight term (regex, case-insensitive)", key=f"find_{k}")
    meta_col, text_col = st.columns([1, 2])
    meta_col.json(candidate_meta(cv_id))
    text = candidate_text(cv_id)
    if find:
        try:
            hits = len(re.findall(find, text, re.I))
            text_col.caption(f"{hits} match(es)")
            text = re.sub(f"({find})", r"**\1**", text, flags=re.I)
        except re.error as e:
            text_col.error(f"Bad regex: {e}")
    text_col.markdown(text.replace("\n", "  \n"))
