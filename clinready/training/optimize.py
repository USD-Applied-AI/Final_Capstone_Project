"""Model optimisation: hyper-parameter / backbone sweep, best-model selection, rule-based comparator.

    python -m clinready.training.optimize            # run the default grid, select + install the best model
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from itertools import product
from pathlib import Path

import pandas as pd

from .. import textutil as tu
from .dataset import LABEL2ID, LABELS, load_split
from .train import DATA, MODELS, metrics, train_transformer

# larger backbones are trained on Colab (notebooks/colab_model_sweep.ipynb); tiny-biobert also runs on a 2 GB laptop GPU
DEFAULT_BACKBONES = ["nlpie/distil-biobert", "distilbert-base-uncased", "microsoft/MiniLM-L12-H384-uncased"]
LOCAL_BACKBONES = ["nlpie/tiny-biobert", "nreimers/MiniLM-L6-H384-uncased"]  # fit a 2 GB laptop GPU
DEFAULT_LRS = [5e-5, 3e-5]
BEST_DIR = MODELS / "readiness_classifier"


def run_name(model: str, lr: float, max_len: int) -> str:
    """Directory name of a sweep run, e.g. readiness_distilbert-base-uncased_lr5e-05_len256."""
    return f"readiness_{model.split('/')[-1]}_lr{lr:g}_len{max_len}"


def sweep(backbones=DEFAULT_BACKBONES, lrs=DEFAULT_LRS, max_lens=(256,), epochs: int = 3, skip_existing: bool = True,
          time_budget_min: float | None = None, **kw) -> pd.DataFrame:
    """Train (backbone, lr, max_len) combinations; results are cached in models/<run>/results.json.

    Runs are ordered by priority: every backbone at the first learning rate, then the remaining learning rates.
    With `time_budget_min`, no new run is started once the budget is used (a started run always finishes).
    """
    import time

    rows, t0 = [], time.time()
    order = [(m, lr, L) for lr, m, L in product(lrs, backbones, max_lens)]
    for model, lr, max_len in order:
        out = MODELS / run_name(model, lr, max_len)
        if skip_existing and (out / "results.json").exists():
            res = json.loads((out / "results.json").read_text(encoding="utf-8"))
        elif time_budget_min is not None and (time.time() - t0) / 60 >= time_budget_min:
            print(f"time budget reached - skipping {out.name}")
            continue
        else:
            res = train_transformer(model, out_dir=out, lr=lr, epochs=epochs, max_len=max_len, **kw)
            print(f"finished {out.name}: val macro-F1 {res['val']['macro_f1']} "
                  f"({(time.time() - t0) / 60:.1f} min elapsed)")
        rows.append(summarise(res, out))
    return pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False) if rows else pd.DataFrame()


def summarise(res: dict, out: Path) -> dict:
    """One comparison-table row from a run's results.json."""
    return {"run": out.name, "model": res["model"], "lr": res["lr"], "max_len": res["max_len"],
            "params_m": res.get("params_millions"), "epochs_run": res.get("epochs_run"),
            "train_min": round(res.get("train_seconds", 0) / 60, 1),
            "hardware": res.get("hardware", res.get("device", "")),
            "val_macro_f1": res["val"]["macro_f1"], "val_accuracy": res["val"]["accuracy"],
            "test_macro_f1": res["test"]["macro_f1"], "test_binary_f1": res["test"]["binary_not_ready_f1"],
            "ms_per_chunk": res["test"]["ms_per_chunk"]}


def collect_results() -> pd.DataFrame:
    """All finished transformer runs under models/."""
    rows = []
    for p in sorted(MODELS.glob("readiness_*")):
        f = p / "results.json"
        if f.exists() and p.name != BEST_DIR.name:
            rows.append(summarise(json.loads(f.read_text(encoding="utf-8")), p))
    return pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False) if rows else pd.DataFrame()


def has_weights(p: Path) -> bool:
    """Whether a model directory contains trained weights."""
    return any(p.glob("*.safetensors")) or any(p.glob("*.bin"))


def install_best(table: pd.DataFrame) -> Path:
    """Copy the run with the best VALIDATION macro-F1 (never test) to models/readiness_classifier.

    Runs trained on Colab ship only results.json, except the winner, which arrives pre-installed in
    models/readiness_classifier - in that case the installed copy is kept.
    """
    best = table.sort_values("val_macro_f1", ascending=False).iloc[0]
    src = MODELS / best["run"]
    sel = BEST_DIR / "selected_from.json"
    if not has_weights(src):
        if sel.exists() and json.loads(sel.read_text(encoding="utf-8")).get("run") == best["run"] and has_weights(BEST_DIR):
            return BEST_DIR
        raise FileNotFoundError(f"Best run {best['run']} has no weights locally - copy them from the Colab results.")
    if BEST_DIR.exists():
        shutil.rmtree(BEST_DIR)
    shutil.copytree(src, BEST_DIR)
    (BEST_DIR / "selected_from.json").write_text(json.dumps(best.to_dict(), indent=2, default=str), encoding="utf-8")
    return BEST_DIR


# ------------------------------------------------------------------ rule-based comparator (no learning)
def rule_based_predict(text: str) -> int:
    """Hand-written rules mirroring the classic DQ agent, applied per chunk."""
    if any(h["severity"] == "high" for h in tu.detect_phi(text)):
        return LABEL2ID["phi"]
    integ = tu.text_integrity(text)
    if integ["garbage_token_ratio"] > 0.03:
        return LABEL2ID["ocr_noise"]
    stripped = text.strip()
    if stripped[:1].islower() or not re.search(r"[.!?:;)\]]\s*$", stripped):
        return LABEL2ID["fragment"]
    return LABEL2ID["clean"]  # shuffled sentences are invisible to these rules


def evaluate_rules(split: str = "test", data_dir: Path = DATA) -> dict:
    """Metrics of the rule-based comparator on one split."""
    rows = load_split(data_dir / f"readiness_{split}.jsonl")
    return metrics([r["label_id"] for r in rows], [rule_based_predict(r["text"]) for r in rows])


def main() -> int:
    """Command-line entry point: run the sweep and install the best model."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--backbones", nargs="+", default=DEFAULT_BACKBONES)
    ap.add_argument("--lrs", nargs="+", type=float, default=DEFAULT_LRS)
    a = ap.parse_args()
    table = sweep(a.backbones, a.lrs, epochs=a.epochs)
    print(table.to_string(index=False))
    print("best ->", install_best(table))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
