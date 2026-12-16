"""One-command fine-tuning pipeline: baseline eval -> Kaggle training -> download -> eval -> comparison.

    python scripts/finetune_pipeline.py            # run every stage that is not done yet
    python scripts/finetune_pipeline.py --stage baseline|train|download|evaluate|compare

Kaggle credentials: put your kaggle.json (kaggle.com -> Settings -> API -> Create New Token)
in this project folder or in %USERPROFILE%\\.kaggle\\. It is git-ignored.
The training runs on Kaggle's GPU with finetune/kaggle_kernel/train_kaggle_resume_dataset.ipynb,
attached to the dataset snehaanbhawal/resume-dataset.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "results"
KERNEL_DIR = ROOT / "finetune" / "kaggle_kernel"
NOTEBOOK = "train_kaggle_resume_dataset.ipynb"
MODEL_DIR = ROOT / "models" / "hr-e5-finetuned"
DOWNLOAD_DIR = ROOT / "models" / "kaggle_output"
SLUG = "hr-e5-finetune"
DATASET = "snehaanbhawal/resume-dataset"
POLL_SECONDS, MAX_WAIT_MINUTES = 60, 150


def banner(msg: str) -> None:
    print("\n" + "=" * 70 + f"\n{msg}\n" + "=" * 70, flush=True)


def run_eval(run_name: str, model: str | None = None) -> None:
    from src.evaluation import run_eval as ev
    args = ["--run_name", run_name] + (["--model", model] if model else [])
    if ev.main(args) != 0:
        raise SystemExit(f"run_eval failed for {run_name}")


# ------------------------------------------------------------------ kaggle helpers
def kaggle_env() -> dict:
    env = dict(os.environ)
    if (ROOT / "kaggle.json").exists():
        env["KAGGLE_CONFIG_DIR"] = str(ROOT)
    cfg = Path(env.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle")) / "kaggle.json"
    if not cfg.exists() and not env.get("KAGGLE_API_TOKEN") and not env.get("KAGGLE_KEY"):
        raise SystemExit(
            "\nNo Kaggle credentials found.\n"
            "  1. kaggle.com -> click your profile picture -> Settings -> API -> 'Create New Token'\n"
            "  2. Put the downloaded kaggle.json in this folder: " + str(ROOT) + "\n"
            "  3. Run this script again (the baseline is already saved).\n")
    return env


def kaggle(*args: str, check: bool = True) -> str:
    exe = Path(sys.executable).with_name("kaggle.exe" if os.name == "nt" else "kaggle")
    if not exe.exists() or subprocess.run([sys.executable, "-c", "import six"]).returncode != 0:
        print("Installing the Kaggle CLI ...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kaggle", "six",
                        "python-slugify", "protobuf"], check=True)
    r = subprocess.run([str(exe), *args], capture_output=True, text=True, env=kaggle_env())
    out = (r.stdout or "") + (r.stderr or "")
    if check and r.returncode != 0:
        raise SystemExit(f"kaggle {' '.join(args)} failed:\n{out}")
    return out


def username() -> str:
    env = kaggle_env()
    if env.get("KAGGLE_USERNAME"):
        return env["KAGGLE_USERNAME"]
    cfg = Path(env.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle")) / "kaggle.json"
    return json.loads(cfg.read_text())["username"]


def kernel_id() -> str:
    return f"{username()}/{SLUG}"


# ------------------------------------------------------------------ stages
def stage_baseline() -> None:
    banner("STAGE 1/5  Baseline evaluation (multilingual-e5-small)")
    run_eval("baseline")


def stage_train() -> None:
    banner("STAGE 2/5  Training on Kaggle GPU")
    kaggle_env()
    meta = {"id": kernel_id(), "title": SLUG, "code_file": NOTEBOOK, "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
            "enable_internet": True, "dataset_sources": [DATASET],
            "competition_sources": [], "kernel_sources": []}
    (KERNEL_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(kaggle("kernels", "push", "-p", str(KERNEL_DIR)))
    print(f"Notebook pushed: https://www.kaggle.com/code/{kernel_id()}  (you can watch it there)")
    start = time.time()
    while True:
        time.sleep(POLL_SECONDS)
        status = kaggle("kernels", "status", kernel_id(), check=False).strip()
        mins = (time.time() - start) / 60
        print(f"[{mins:5.1f} min] {status}", flush=True)
        low = status.lower()
        if "complete" in low:
            return
        if "error" in low or "cancel" in low:
            raise SystemExit("Kaggle run failed. Open the link above -> 'Logs' to see why "
                             "(GPU/Internet need a phone-verified Kaggle account).")
        if mins > MAX_WAIT_MINUTES:
            raise SystemExit("Still running after the time limit: run the script again later "
                             "with --stage download")


def stage_download() -> None:
    banner("STAGE 3/5  Downloading the fine-tuned model")
    if DOWNLOAD_DIR.exists():
        shutil.rmtree(DOWNLOAD_DIR)
    DOWNLOAD_DIR.mkdir(parents=True)
    print(kaggle("kernels", "output", kernel_id(), "-p", str(DOWNLOAD_DIR)))
    src = DOWNLOAD_DIR / "hr-e5-finetuned"
    if not (src / "config.json").exists():
        z = DOWNLOAD_DIR / "hr-e5-finetuned.zip"
        if not z.exists():
            raise SystemExit(f"Model not found in Kaggle output ({DOWNLOAD_DIR}).")
        src = DOWNLOAD_DIR / "unzipped"
        zipfile.ZipFile(z).extractall(src)
    if MODEL_DIR.exists():
        shutil.rmtree(MODEL_DIR)
    shutil.copytree(src, MODEL_DIR)
    for extra in ("pairs_generated.jsonl",):
        if (DOWNLOAD_DIR / extra).exists():
            shutil.copy(DOWNLOAD_DIR / extra, ROOT / "results" / extra)
    print(f"Model ready in {MODEL_DIR}")


def stage_evaluate() -> None:
    banner("STAGE 4/5  Evaluating the fine-tuned model")
    run_eval("finetuned", str(MODEL_DIR))


def stage_compare() -> None:
    banner("STAGE 5/5  Comparison")
    b = json.loads((RESULTS / "baseline.json").read_text(encoding="utf-8"))
    f = json.loads((RESULTS / "finetuned.json").read_text(encoding="utf-8"))
    info_path = MODEL_DIR / "training_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    L = ["# Baseline vs fine-tuned embedding model", "",
         f"- Baseline: `{b['meta']['model']}`", f"- Fine-tuned: `{f['meta']['model']}`",
         f"- Verified questions: {b['meta']['n_questions']} · candidates: {b['meta']['n_candidates']}"]
    if info:
        L.append(f"- Training: {info.get('train_pairs')} pairs from {info.get('train_cvs')} CVs of "
                 f"`{info.get('dataset')}` ({info.get('excluded_project_cvs')} project CVs excluded), "
                 f"{info.get('epochs')} epochs, batch {info.get('batch_size')}, lr {info.get('lr')}")
    L += ["", "## Overall", "", "| Mode | Metric | Baseline | Fine-tuned | Δ |", "|---|---|---:|---:|---:|"]
    for mode in ("vector", "hybrid", "bm25"):
        for m in ("recall@5", "recall@10", "mrr"):
            x, y = b["summary"][mode]["overall"][m], f["summary"][mode]["overall"][m]
            L.append(f"| {mode} | {m} | {x:.3f} | {y:.3f} | {y - x:+.3f} |")
    L += ["", "BM25 does not use the embedding model, so its rows are identical by design (sanity check).",
          "", "## Vector search by question type (MRR)", "",
          "| Type | n | Baseline | Fine-tuned | Δ |", "|---|---:|---:|---:|---:|"]
    for t, row in b["summary"]["vector"]["by_type"].items():
        y = f["summary"]["vector"]["by_type"][t]["mrr"]
        L.append(f"| {t} | {row['n']} | {row['mrr']:.3f} | {y:.3f} | {y - row['mrr']:+.3f} |")
    if info.get("dev_before"):
        L += ["", "## In-notebook dev check (held-out Kaggle CVs, synthetic queries)", "",
              "| Metric | Before | After |", "|---|---:|---:|"]
        for k, v in info["dev_before"].items():
            L.append(f"| {k} | {v:.3f} | {info['dev_after'][k]:.3f} |")
    out = RESULTS / "comparison.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\nSaved {out}")


STAGES = {"baseline": stage_baseline, "train": stage_train, "download": stage_download,
          "evaluate": stage_evaluate, "compare": stage_compare}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=list(STAGES))
    a = ap.parse_args()
    if a.stage:
        STAGES[a.stage]()
        return
    if not (RESULTS / "baseline.json").exists():
        stage_baseline()
    else:
        print("Baseline already done (results/baseline.md).")
    if not (MODEL_DIR / "config.json").exists():
        stage_train()
        stage_download()
    else:
        print(f"Fine-tuned model already present ({MODEL_DIR}).")
    stage_evaluate()
    stage_compare()
    banner("ALL DONE  ->  results/comparison.md")


if __name__ == "__main__":
    main()
