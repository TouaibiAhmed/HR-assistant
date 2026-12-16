"""Leakage check: the fine-tuning notebook must exclude every CV used by the evaluation."""
import json
import re

from hr_assistant import config
from hr_assistant.eval.retrieval import QUESTIONS_PATH

NOTEBOOK = config.ROOT / "finetuning" / "train_kaggle_resume_dataset.ipynb"


def test_project_cvs_are_excluded_from_training():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    excluded = set(re.findall(r'"(\d+)"', re.search(r"EXCLUDE_IDS = \{(.*?)\}", code, re.S).group(1)))
    assert len(excluded) == 150
    assert "~df[\"ID\"].isin(EXCLUDE_IDS)" in code  # the filter is really applied
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    assert {c for q in questions for c in q["relevant_candidates"]} <= excluded
