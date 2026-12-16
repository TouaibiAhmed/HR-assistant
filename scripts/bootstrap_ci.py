"""Paired bootstrap confidence intervals for the change between two evaluation runs.

    python scripts/bootstrap_ci.py
    python scripts/bootstrap_ci.py --baseline baseline --candidate finetuned --resamples 10000

Reads results/<run>.json (written by src.evaluation.run_eval), pairs the per-question scores
of both runs by question id, resamples the 68 questions with replacement and reports the mean
difference (candidate - baseline) with a percentile CI for every mode and metric.
A difference is called significant when the CI does not contain 0.
Writes results/bootstrap_<baseline>_vs_<candidate>.json and .md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
MODES = ("vector", "bm25", "hybrid", "hybrid_rerank")
METRICS = ("recall@5", "recall@10", "mrr")


def load_scores(run: str) -> dict[tuple[str, str], dict[str, float]]:
    """Return {(mode, question_id): {metric: value}} from results/<run>.json."""
    path = RESULTS_DIR / f"{run}.json"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run: python -m src.evaluation.run_eval --run_name {run}")
    rows = json.loads(path.read_text(encoding="utf-8"))["per_question"]
    return {(r["mode"], r["id"]): r for r in rows}


def paired_bootstrap(diffs: np.ndarray, resamples: int, alpha: float,
                     rng: np.random.Generator) -> tuple[float, float]:
    """Percentile CI of the mean of diffs, resampling items with replacement."""
    idx = rng.integers(0, len(diffs), size=(resamples, len(diffs)))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def compare(base: dict, cand: dict, resamples: int, alpha: float, seed: int,
            pairs: list[tuple[str, str]] | None = None) -> list[dict]:
    """Compute mean difference and CI for every (baseline mode, candidate mode) x metric.

    By default each mode present in both runs is compared with itself.
    """
    rng = np.random.default_rng(seed)
    if pairs is None:
        base_modes, cand_modes = {m for m, _ in base}, {m for m, _ in cand}
        pairs = [(m, m) for m in MODES if m in base_modes and m in cand_modes]
    out = []
    for bmode, cmode in pairs:
        mode = bmode if bmode == cmode else f"{bmode} -> {cmode}"
        qids = sorted(q for m, q in base if m == bmode)
        missing = [q for q in qids if (cmode, q) not in cand]
        if missing:
            raise SystemExit(f"{cmode}: questions missing from candidate run: {missing[:5]}")
        for metric in METRICS:
            b = np.array([base[(bmode, q)][metric] for q in qids], dtype=float)
            c = np.array([cand[(cmode, q)][metric] for q in qids], dtype=float)
            d = c - b
            if not d.any():  # identical runs (e.g. BM25): CI is exactly [0, 0]
                lo = hi = 0.0
            else:
                lo, hi = paired_bootstrap(d, resamples, alpha, rng)
            out.append({"mode": mode, "metric": metric, "n": len(qids),
                        "baseline": round(float(b.mean()), 4), "candidate": round(float(c.mean()), 4),
                        "delta": round(float(d.mean()), 4), "ci_low": round(lo, 4),
                        "ci_high": round(hi, 4), "significant": bool(lo > 0 or hi < 0)})
    return out


def to_markdown(rows: list[dict], args: argparse.Namespace) -> str:
    level = round(100 * (1 - args.alpha))
    bmode, cmode = getattr(args, "baseline_mode", None), getattr(args, "candidate_mode", None)
    b_label = f"{args.baseline} {bmode}" if bmode else args.baseline
    c_label = f"{args.candidate} {cmode}" if cmode else args.candidate
    lines = [f"# Paired bootstrap: {b_label} vs {c_label}", "",
             f"- {rows[0]['n']} questions, {args.resamples} resamples, seed {args.seed}, "
             f"{level}% percentile CI of the mean difference ({c_label} - {b_label}).",
             "- Significant = the CI does not contain 0.", "",
             f"| Mode | Metric | {b_label} | {c_label} | Δ | {level}% CI | Significant |",
             "|---|---|---:|---:|---:|---|---|"]
    for r in rows:
        lines.append(f"| {r['mode']} | {r['metric']} | {r['baseline']:.3f} | {r['candidate']:.3f} | "
                     f"{r['delta']:+.3f} | [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] | "
                     f"{'yes' if r['significant'] else 'no'} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--baseline", default="baseline")
    ap.add_argument("--candidate", default="finetuned")
    ap.add_argument("--resamples", type=int, default=10000)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--baseline_mode", help="Compare this mode of --baseline ...")
    ap.add_argument("--candidate_mode", help="... with this mode of --candidate (e.g. hybrid vs hybrid_rerank)")
    args = ap.parse_args(argv)

    pairs = None
    stem = RESULTS_DIR / f"bootstrap_{args.baseline}_vs_{args.candidate}"
    if args.baseline_mode or args.candidate_mode:
        if not (args.baseline_mode and args.candidate_mode):
            ap.error("--baseline_mode and --candidate_mode go together")
        pairs = [(args.baseline_mode, args.candidate_mode)]
        stem = RESULTS_DIR / f"bootstrap_{args.baseline}_{args.baseline_mode}_vs_{args.candidate}_{args.candidate_mode}"
    rows = compare(load_scores(args.baseline), load_scores(args.candidate),
                   args.resamples, args.alpha, args.seed, pairs)
    meta = {k: getattr(args, k) for k in ("baseline", "candidate", "baseline_mode", "candidate_mode",
                                          "resamples", "alpha", "seed")}
    stem.with_suffix(".json").write_text(json.dumps({"meta": meta, "results": rows}, indent=2),
                                         encoding="utf-8")
    md = to_markdown(rows, args)
    stem.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
    print(f"Saved {stem.name}.json and {stem.name}.md in results/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
