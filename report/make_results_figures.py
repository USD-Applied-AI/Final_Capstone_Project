"""Figures + statistics for the Results section (Assignment 6).

    python report/make_results_figures.py   -> report/figures/fig_res_*.png, report/figures/results_stats.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from clinready.training.dataset import LABELS  # noqa: E402
from clinready.training.optimize import BEST_DIR, collect_results, evaluate_rules  # noqa: E402

OUT = ROOT / "report" / "figures"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.titlesize": 8.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": .6,
                     "savefig.dpi": 300, "savefig.bbox": "tight", "legend.frameon": False})
SHORT = {"nlpie/tiny-biobert": "TinyBioBERT", "nreimers/MiniLM-L6-H384-uncased": "MiniLM-L6",
         "microsoft/MiniLM-L12-H384-uncased": "MiniLM-L12", "distilbert-base-uncased": "DistilBERT",
         "nlpie/distil-biobert": "DistilBioBERT"}


def load(p):
    """Read a JSON file."""
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main() -> int:
    """Create the Results figures and statistics."""
    stats: dict = {}
    best = load(BEST_DIR / "results.json")
    base = load(ROOT / "models/baseline_tfidf_lr/results.json")
    rules = evaluate_rules("test")
    table = collect_results()
    table["short"] = table.model.map(SHORT)
    stats["sweep"] = table.drop(columns=["run"]).round(4).to_dict(orient="records")
    stats["best"] = {"model": best["model"], "lr": best["lr"], "hardware": best.get("hardware"),
                     "val": {k: best["val"][k] for k in ("accuracy", "macro_f1", "binary_not_ready_f1")},
                     "test": {k: best["test"][k] for k in ("accuracy", "macro_f1", "binary_not_ready_f1", "ms_per_chunk")},
                     "per_class_test": {l: round(best["test"]["per_class"][l]["f1-score"], 3) for l in LABELS},
                     "history": best["history"]["epoch_eval"], "train_seconds": best["train_seconds"]}
    tiny = load(ROOT / "models/readiness_tiny-biobert_lr0.0001_len256/results.json")
    comp = {"Rule-based": rules, "TF-IDF + LR": base["test"], "TinyBioBERT": tiny["test"], "DistilBERT": best["test"]}
    stats["comparison"] = {n: {"macro_f1": round(r["macro_f1"], 3), "accuracy": round(r["accuracy"], 3),
                               "binary_f1": round(r["binary_not_ready_f1"], 3),
                               "per_class": {l: round(r["per_class"][l]["f1-score"], 3) for l in LABELS}}
                           for n, r in comp.items()}

    # --- Fig 5.1 learning curves of the selected model ------------------------------------------------
    h = best["history"]
    steps, ev = pd.DataFrame(h["step"]), pd.DataFrame(h["epoch_eval"])
    fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.65))
    if len(steps):
        spe = steps.step.max() / steps.epoch.max()
        ax[0].plot(steps.step / spe, steps.train_loss, color=SERIES[0], lw=1.4, label="train")
    ax[0].plot(ev.epoch, ev.val_loss, "o-", color=SERIES[1], lw=1.4, ms=4, label="validation")
    ax[0].set_title("Cross-entropy loss"); ax[0].set_xlabel("epoch"); ax[0].legend(fontsize=6)
    ax[1].plot(ev.epoch, ev.val_macro_f1, "o-", color=SERIES[2], lw=1.4, ms=4, label="macro-F1")
    ax[1].plot(ev.epoch, ev.val_accuracy, "s-", color=SERIES[0], lw=1.4, ms=4, label="accuracy")
    ax[1].set_ylim(0.5, 1); ax[1].set_title("Validation"); ax[1].set_xlabel("epoch"); ax[1].legend(fontsize=6)
    for a in ax:
        a.set_xticks([1, 2, 3])
    plt.tight_layout(w_pad=1.2)
    fig.savefig(OUT / "fig_res_1_learning_curves.png"); plt.close(fig)

    # --- Fig 5.2 per-class F1 of the four approaches ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    x = np.arange(len(LABELS)); wdt = 0.2
    for i, (n, r) in enumerate(comp.items()):
        vals = [r["per_class"][l]["f1-score"] for l in LABELS]
        ax.bar(x + (i - 1.5) * wdt, vals, wdt, color=SERIES[i], label=n, edgecolor="white", linewidth=.6)
    ax.set_xticks(x); ax.set_xticklabels(LABELS); ax.set_ylim(0, 1.05); ax.set_ylabel("test F1")
    ax.legend(ncol=4, fontsize=5.8, loc="lower center", bbox_to_anchor=(.5, 1.0), handlelength=1)
    fig.savefig(OUT / "fig_res_2_per_class.png"); plt.close(fig)

    # --- Fig 5.3 confusion matrix of the selected model -------------------------------------------------
    cm = np.array(best["test"]["confusion_matrix"]); norm = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(2.7, 2.3))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1); ax.grid(False)
    ax.set_xticks(range(5)); ax.set_xticklabels(LABELS, rotation=35, ha="right")
    ax.set_yticks(range(5)); ax.set_yticklabels(LABELS)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6.5, color="white" if norm[i, j] > .55 else "#191919")
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    fig.savefig(OUT / "fig_res_3_confusion.png"); plt.close(fig)

    # --- Fig 5.4 sweep: val macro-F1 per configuration ----------------------------------------------------
    t = table.copy()
    t["label"] = t.short + " " + t.lr.map(lambda v: f"{v:.0e}".replace("e-0", "e-")) + " · " + t.max_len.astype(str)
    t = t.sort_values("val_macro_f1")
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    colors = [SERIES[0] if "T4" in str(hw) else SERIES[1] for hw in t.hardware]
    ax.barh(t.label, t.val_macro_f1, color=colors, edgecolor="white")
    for y, v in enumerate(t.val_macro_f1):
        ax.text(v + .005, y, f"{v:.3f}", va="center", fontsize=5.8)
    ax.set_xlim(0.3, 0.85); ax.set_xlabel("validation macro-F1"); ax.tick_params(axis="y", labelsize=6)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=SERIES[0], label="Colab T4"), Patch(color=SERIES[1], label="laptop MX450")],
              fontsize=6, loc="lower right")
    fig.savefig(OUT / "fig_res_4_sweep.png"); plt.close(fig)

    # --- gate + RAG evaluation (if available) -------------------------------------------------------------
    runs = ROOT / "data/eval/runs"
    g = {n: load(runs / n / "summary.json") for n in ("gate_offline_no_neural", "gate_offline_with_neural")
         if (runs / n / "summary.json").exists()}
    if g:
        stats["gate"] = g
        variants = ["ocr_noise", "missing_sections", "truncated", "phi_injected", "shuffled", "structure_lost", "scanned"]
        fig, ax = plt.subplots(figsize=(3.4, 1.9))
        x = np.arange(len(variants)); wdt = 0.38
        for i, (n, lab) in enumerate([("gate_offline_no_neural", "rules only"), ("gate_offline_with_neural", "+ neural agent")]):
            if n not in g:
                continue
            pv = g[n]["per_variant"]
            vals = [(pv[v]["n"] - pv[v]["approved"]) / pv[v]["n"] if v in pv else np.nan for v in variants]
            ax.bar(x + (i - .5) * wdt, vals, wdt, color=SERIES[i], label=lab, edgecolor="white")
            for xx, v in zip(x + (i - .5) * wdt, vals):
                ax.text(xx, v + .02, f"{v:.2g}", ha="center", fontsize=5)
        short = {"ocr_noise": "OCR\nnoise", "missing_sections": "missing\nsections", "truncated": "trunc-\nated",
                 "phi_injected": "PHI", "shuffled": "shuf-\nfled", "structure_lost": "layout\nlost", "scanned": "scanned"}
        ax.set_xticks(x); ax.set_xticklabels([short[v] for v in variants], fontsize=5.8)
        ax.set_ylim(0, 1.05); ax.set_ylabel("share kept out of vector DB"); ax.legend(fontsize=6, ncol=2, loc="lower center", bbox_to_anchor=(.5, 1.0))
        fig.savefig(OUT / "fig_res_5_gate_variants.png"); plt.close(fig)
    rag_p = runs / "rag_test_docs" / "rag_summary.json"
    if rag_p.exists():
        rag = load(rag_p); stats["rag"] = rag
        metrics = ["context_precision", "context_recall", "answer_correctness", "faithfulness"]
        fig, ax = plt.subplots(figsize=(3.4, 1.7))
        x = np.arange(len(metrics)); wdt = .38
        for i, kb in enumerate(["gated", "ungated"]):
            vals = [rag[kb][m] for m in metrics]
            ax.bar(x + (i - .5) * wdt, vals, wdt, color=SERIES[i], label=kb, edgecolor="white")
            for xx, v in zip(x + (i - .5) * wdt, vals):
                ax.text(xx, v + .02, f"{v:.2f}", ha="center", fontsize=5.5)
        ax.set_xticks(x); ax.set_xticklabels([m.replace("_", "\n") for m in metrics], fontsize=6)
        ax.set_ylim(0, 1.1); ax.legend(fontsize=6, ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.18))
        fig.savefig(OUT / "fig_res_6_rag.png"); plt.close(fig)

    (OUT / "results_stats.json").write_text(json.dumps(stats, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k in ("best", "comparison")}, indent=1, default=str)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
