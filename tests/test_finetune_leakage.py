"""The fine-tuning pairs must not leak evaluation questions or TEST candidates."""
import importlib.util
from pathlib import Path

import pytest

from src.finetuning.data import PAIRS_PATH, SPLIT_PATH

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (PAIRS_PATH.exists() and SPLIT_PATH.exists()),
                    reason="no fine-tuning data generated yet")
def test_no_eval_leakage_in_pairs():
    spec = importlib.util.spec_from_file_location("leak", ROOT / "scripts" / "check_finetune_leakage.py")
    leak = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(leak)
    problems, n = leak.find_problems()
    assert n > 0
    assert not problems, "\n".join(problems[:20])
