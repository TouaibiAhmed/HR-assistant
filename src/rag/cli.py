"""CLI: python -m src.rag.cli "Which candidates have experience with SQL?" """
from __future__ import annotations

import argparse
import sys

from src.rag.answer import answer_question
from src.retrieval.hybrid import Filters


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description="Ask questions about the indexed CVs.")
    p.add_argument("question")
    p.add_argument("--min-years", type=int, default=None, help="min years of experience")
    p.add_argument("--category", default=None, help="e.g. INFORMATION-TECHNOLOGY")
    p.add_argument("--skill", default=None, help="required skill")
    p.add_argument("--top", type=int, default=5, help="number of candidates")
    p.add_argument("--evidence", action="store_true", help="print retrieved evidence snippets")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run one question and print the answer plus the ranked candidates."""
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    a = parse_args(argv)
    filters = Filters(a.min_years, a.category, a.skill)
    res = answer_question(a.question, filters=filters, top_candidates=a.top)
    print(f"\nQ: {res['question']}\n\nA: {res['answer']}\n\nRetrieved candidates:")
    for c in res["candidates"]:
        sections = ", ".join(h.section for h in c.evidence)
        print(f"  {c.candidate_id}  [{c.category}]  score={c.score:.4f}  sections: {sections}")
        if a.evidence:
            for h in c.evidence:
                print(f"      ({h.section}) {h.text[:160]!r}")


if __name__ == "__main__":
    main()
