"""Evaluation of the generated answers (the RAG output, not only the retrieval).

    python -m hr_assistant.eval.generation                 # 2 questions per type + unanswerable ones
    python -m hr_assistant.eval.generation --per_type 0    # every verified question

Each question goes through the same answer_question() as the web app and the MCP server.

Computed without an LLM:
* citation_validity  - share of cited [candidate_id, section] pairs that were really retrieved
* citation_coverage  - share of answer statements that carry a citation
* candidate_precision / candidate_recall - cited candidates against the verified relevant ones
  (recall denominator capped at the 5 candidates given to the LLM)
* refusal accuracy   - "not found in the CVs" on questions that no CV can answer
* false refusal rate - the same reply on questions that do have an answer

Scored by an LLM judge (the configured LLM_PROVIDER; skip it with --no_judge):
* faithfulness - share of the claims in the answer that the cited passages support
* relevance    - how well the answer addresses the question (1-5, rescaled to 0-1)

Every answer is saved to results/generation.json as soon as it is scored, so after a rate limit
the same command continues where it stopped. The summary is written to results/generation.md.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from datetime import datetime

from hr_assistant import config
from hr_assistant.eval.metrics import mean
from hr_assistant.eval.retrieval import QUESTIONS_PATH, RESULTS_DIR, load_verified
from hr_assistant.rag.answer import answer_question, format_evidence
from hr_assistant.rag.llm_client import RateLimitError

TOP_CANDIDATES = 5
CITATION_RE = re.compile(r"\[\s*(\d{1,20})\s*,\s*([^\]]+?)\s*\]")
METRICS = ("citation_validity", "citation_coverage", "candidate_precision", "candidate_recall",
           "faithfulness", "relevance")

# Topics checked to appear in none of the 150 CVs: the right answer is "not found in the CVs".
UNANSWERABLE = [
    "Which candidates are certified commercial airline pilots?",
    "Who has worked as a veterinary doctor?",
    "Which candidates speak Swahili?",
    "Who has programmed in Haskell?",
    "Which candidate is a certified wine sommelier?",
    "Who has worked as a scuba diving instructor?",
]

JUDGE_PROMPT = """You check the answer of a recruitment assistant against its evidence.
1. Split the answer into factual claims about candidates. Count them, and count how many are
   directly supported by the evidence.
2. Rate from 1 (off topic) to 5 (fully answers) how well the answer addresses the question.
Reply with ONLY this JSON object: {{"claims": <int>, "supported": <int>, "relevance": <1-5>}}

Question: {question}

Evidence:
{evidence}

Answer:
{answer}
"""


# ------------------------------------------------------------------- scoring
def citations(answer: str) -> set[tuple[str, str]]:
    """(candidate_id, section) pairs cited in an answer."""
    return {(cid, section.lower()) for cid, section in CITATION_RE.findall(answer)}


def is_refusal(answer: str) -> bool:
    return "not found in the cvs" in answer.lower() and not citations(answer)


def citation_coverage(answer: str) -> float | None:
    """Share of lines that carry a citation; headings and lead-ins ending with ':' do not count."""
    lines = [ln.strip() for ln in answer.splitlines()]
    claims = [ln for ln in lines if len(ln.split()) >= 3 and not ln.rstrip("*").endswith(":")
              and not ln.startswith("#")]
    return mean(bool(CITATION_RE.search(ln)) for ln in claims) if claims else None


def score_answer(answer: str, candidates: list, relevant: list[str]) -> dict:
    """Metrics that need no LLM. A wrong refusal cites nobody, so its recall is 0."""
    if is_refusal(answer):
        return {"refused": True, "candidate_recall": 0.0}
    cited, rel = citations(answer), set(relevant)
    retrieved = {(h.candidate_id, h.section.lower()) for c in candidates for h in c.evidence}
    people = {cid for cid, _ in cited}
    return {"refused": False,
            "citation_validity": mean(c in retrieved for c in cited) if cited else 0.0,
            "citation_coverage": citation_coverage(answer),
            "candidate_precision": mean(p in rel for p in people) if people else 0.0,
            "candidate_recall": len(people & rel) / min(TOP_CANDIDATES, len(rel))}


def judge_answer(question: str, answer: str, candidates: list, llm) -> dict:
    """LLM-as-judge; it only sees the passages of the cited candidates (shorter prompt)."""
    people = {cid for cid, _ in citations(answer)}
    shown = [c for c in candidates if c.candidate_id in people] or candidates
    raw = llm(JUDGE_PROMPT.format(question=question, answer=answer, evidence=format_evidence(shown)),
              json_mode=True)
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        raise ValueError("the judge did not return JSON")
    data = json.loads(match.group(0))
    n, ok = int(data["claims"]), int(data["supported"])
    return {"faithfulness": min(max(ok, 0) / n, 1.0) if n > 0 else None,
            "relevance": (min(max(float(data["relevance"]), 1), 5) - 1) / 4}


def evaluate_one(q: dict, retriever, llm, judge: bool = True) -> dict:
    """Answer one question and score it."""
    res = answer_question(q["question"], retriever, top_candidates=TOP_CANDIDATES, llm=llm)
    row = {"id": q["id"], "type": q["type"], "question": q["question"], "answer": res["answer"]}
    if q["type"] == "unanswerable":
        return {**row, "refused": is_refusal(res["answer"])}
    row.update(score_answer(res["answer"], res["candidates"], q["relevant_candidates"]))
    if judge and not row["refused"]:
        row.update(judge_answer(q["question"], res["answer"], res["candidates"], llm))
    return row


# ------------------------------------------------------------------- reports
def summarize(rows: list[dict]) -> dict:
    def avg(group: list[dict]) -> dict:
        out: dict = {"n": len(group)}
        for m in METRICS:
            values = [r[m] for r in group if r.get(m) is not None]
            out[m] = round(mean(values), 4) if values else None
        return out

    answerable = [r for r in rows if r["type"] != "unanswerable"]
    trap = [r for r in rows if r["type"] == "unanswerable"]
    by_type = defaultdict(list)
    for r in answerable:
        by_type[r["type"]].append(r)
    return {"overall": avg(answerable), "by_type": {t: avg(g) for t, g in sorted(by_type.items())},
            "n_unanswerable": len(trap),
            "refusal_accuracy": round(mean(r["refused"] for r in trap), 4) if trap else None,
            "false_refusal_rate": round(mean(r["refused"] for r in answerable), 4) if answerable else None}


def to_markdown(meta: dict, s: dict) -> str:
    def f(x) -> str:
        return "-" if x is None else f"{x:.3f}"

    lines = ["# Answer generation evaluation", "", f"- Date: {meta['timestamp']}",
             f"- LLM (answers{' and judge' if meta['judge'] else ''}): `{meta['llm']}`",
             f"- Retrieval: hybrid, top {TOP_CANDIDATES} candidates, `{meta['embedding_model']}`",
             f"- Questions scored: {meta['done']} of {meta['planned']} "
             f"({s['overall']['n']} answerable, {s['n_unanswerable']} unanswerable)", "",
             "| Metric | Score |", "|---|---:|"]
    lines += [f"| {m.replace('_', ' ')} | {f(s['overall'][m])} |" for m in METRICS]
    lines += [f"| refusal accuracy (unanswerable questions) | {f(s['refusal_accuracy'])} |",
              f"| false refusal rate (answerable questions, lower is better) | {f(s['false_refusal_rate'])} |",
              "", "## By question type", "",
              "| Type | n | " + " | ".join(m.replace("_", " ") for m in METRICS) + " |",
              "|---|---:|" + "---:|" * len(METRICS)]
    lines += [f"| {t} | {r['n']} | " + " | ".join(f(r[m]) for m in METRICS) + " |"
              for t, r in s["by_type"].items()]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------- main
def select_questions(verified: list[dict], per_type: int) -> list[dict]:
    """The first per_type questions of each type (0 = all), then the unanswerable ones."""
    taken: dict[str, int] = defaultdict(int)
    out = []
    for q in verified:
        if per_type <= 0 or taken[q["type"]] < per_type:
            taken[q["type"]] += 1
            out.append(q)
    return out + [{"id": f"u{i:02d}", "type": "unanswerable", "question": text}
                  for i, text in enumerate(UNANSWERABLE, 1)]


def llm_name() -> str:
    models = {"groq": config.GROQ_MODEL, "gemini": config.GEMINI_MODEL, "ollama": config.OLLAMA_MODEL}
    return f"{config.LLM_PROVIDER}/{models.get(config.LLM_PROVIDER, '?')}"


def main(argv: list[str] | None = None, retriever=None, llm=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--per_type", type=int, default=2, help="Questions per type, 0 = all (default: 2)")
    ap.add_argument("--no_judge", action="store_true", help="Skip the LLM judge (half the LLM calls)")
    ap.add_argument("--restart", action="store_true", help="Ignore the answers already saved")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if llm is None:
        from hr_assistant.rag.llm_client import generate as llm
    if retriever is None:
        from hr_assistant.retrieval.hybrid import HybridRetriever
        retriever = HybridRetriever()
        if retriever.index.count_chunks() == 0:
            raise SystemExit("The Qdrant collection is empty. Run the ingestion first (run.bat).")

    questions = select_questions(load_verified(QUESTIONS_PATH), args.per_type)
    settings = {"llm": llm_name(), "embedding_model": config.EMBEDDING_MODEL, "judge": not args.no_judge}
    out = RESULTS_DIR / "generation.json"
    saved = {}
    if out.exists() and not args.restart:
        old = json.loads(out.read_text(encoding="utf-8"))
        if all(old["meta"].get(k) == v for k, v in settings.items()):  # never mix two setups
            # answers saved before answer_question() normalized 【】 citations are asked again
            saved = {r["id"]: r for r in old["per_question"] if "【" not in r["answer"]}

    def save() -> str:
        rows = [saved[q["id"]] for q in questions if q["id"] in saved]
        meta = {**settings, "timestamp": datetime.now().isoformat(timespec="seconds"),
                "planned": len(questions), "done": len(rows)}
        summary = summarize(rows)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"meta": meta, "summary": summary, "per_question": rows},
                                  indent=2, ensure_ascii=False), encoding="utf-8")
        md = to_markdown(meta, summary)
        out.with_suffix(".md").write_text(md, encoding="utf-8")
        return md

    failed = 0
    for i, q in enumerate(questions, 1):
        if q["id"] in saved:
            continue
        print(f"[{i}/{len(questions)}] {q['id']} {q['question'][:70]}", flush=True)
        try:
            saved[q["id"]] = evaluate_one(q, retriever, llm, judge=not args.no_judge)
        except RateLimitError as exc:
            print(f"\nLLM quota reached ({exc}).\nRun the same command later to continue.")
            return 1
        except Exception as exc:  # noqa: BLE001 - one bad reply must not lose the others
            failed += 1
            print(f"    failed, will be retried on the next run: {type(exc).__name__}: {exc}")
            continue
        save()
    if not saved:
        return 1
    print("\n" + save())
    print("Saved results/generation.json and results/generation.md")
    if failed:
        print(f"{failed} question(s) failed: run the same command again to retry them.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
