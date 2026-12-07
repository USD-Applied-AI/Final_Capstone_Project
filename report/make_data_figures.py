"""Figures + statistics for the report's Data Summary section (Assignment 3).

    python report/make_data_figures.py      -> report/figures/fig_data_*.png, report/figures/data_stats.json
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
from clinready import textutil as tu  # noqa: E402
from clinready.training.dataset import LABELS  # noqa: E402

OUT = ROOT / "report" / "figures"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
CLASS_COLORS = {"clean": "#008a17", "ocr_noise": "#f47230", "shuffled": "#6a4ce2", "phi": "#ec4647", "fragment": "#f2a600"}
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": .6,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})


def main() -> int:
    """Create the Data Summary figures and statistics."""
    OUT.mkdir(parents=True, exist_ok=True)
    corpus = pd.read_json(ROOT / "data/processed_corpus/corpus.jsonl", lines=True)
    clean_rep = pd.read_csv(ROOT / "data/processed_corpus/cleaning_report.csv")
    gt = pd.read_json(ROOT / "data/raw/ctgov/ground_truth.jsonl", lines=True)
    corpus["words"] = corpus.text.str.split().str.len()
    corpus["headings_per_1k"] = corpus.headings / (corpus.words / 1000)
    import textstat

    feats = []
    for r in corpus.itertuples():
        integ = tu.text_integrity(r.text)
        phi = tu.detect_phi(r.text)
        feats.append({"pages": r.pages, "words": r.words, "headings per 1k words": r.headings_per_1k,
                      "reading ease": textstat.flesch_reading_ease(r.text[:60000]),
                      "garbled-token ratio": integ["garbage_token_ratio"],
                      "function-word ratio": integ["stopword_ratio"],
                      "repeated paragraphs": tu.paragraph_duplication(r.text)["duplicate_ratio"],
                      "contact details": sum(h["count"] for h in phi if h["severity"] == "low"),
                      "high-risk PHI": sum(h["count"] for h in phi if h["severity"] == "high"),
                      "doc_type": r.doc_type})
    f = pd.DataFrame(feats)

    # --- Figure 1: size by document type (full width) ---------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.85))
    types = ["protocol", "sap", "icf"]
    for i, (col, label) in enumerate([("pages", "pages per document"), ("headings per 1k words", "headings per 1,000 words")]):
        data = [f[f.doc_type == t][col] for t in types]
        bp = ax[i].boxplot(data, tick_labels=["Prot", "SAP", "ICF"], patch_artist=True, widths=.55,
                           medianprops=dict(color="#191919"))
        for patch, c in zip(bp["boxes"], SERIES):
            patch.set_facecolor(c); patch.set_alpha(.75); patch.set_edgecolor("#666666")
        ax[i].set_title(label)
    plt.tight_layout()
    fig.savefig(OUT / "fig_data_1_size.png"); plt.close(fig)

    # --- Figure 2: correlation heatmap (column width) --------------------------------------------------
    cols = ["pages", "words", "headings per 1k words", "reading ease", "garbled-token ratio", "function-word ratio",
            "repeated paragraphs", "contact details"]
    corr = f[cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=50, ha="right", fontsize=6.5)
    ax.set_yticks(range(len(cols))); ax.set_yticklabels(cols, fontsize=6.5); ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = corr.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.5, color="white" if abs(v) > .6 else "#191919")
    fig.colorbar(im, fraction=.046, pad=.03).ax.tick_params(labelsize=6)
    fig.savefig(OUT / "fig_data_2_correlation.png"); plt.close(fig)

    # --- Figure 3: training data by split and class (column width) ---------------------------------
    summ = json.loads((ROOT / "data/training/dataset_summary.json").read_text())
    counts = pd.DataFrame(summ["examples"]).T[LABELS].loc[["train", "val", "test"]]
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    left = np.zeros(len(counts))
    for lab in LABELS:
        ax.barh(counts.index, counts[lab], left=left, color=CLASS_COLORS[lab], label=lab, edgecolor="white", linewidth=1)
        left += counts[lab].values
    for i, tot in enumerate(left):
        ax.text(tot + 40, i, f"{int(tot):,}", va="center", fontsize=7)
    ax.invert_yaxis(); ax.set_xlabel("labelled chunks"); ax.set_xlim(0, left.max() * 1.15)
    ax.legend(ncol=5, fontsize=6, loc="lower center", bbox_to_anchor=(.5, 1.0), frameon=False, handlelength=1)
    fig.savefig(OUT / "fig_data_3_training_classes.png"); plt.close(fig)

    # --- statistics for the text ------------------------------------------------------------------------
    train = pd.read_json(ROOT / "data/training/readiness_train.jsonl", lines=True)
    train["chars"] = train.text.str.len()
    stats = {
        "docs_downloaded": int(len(gt)), "trials": int(gt.nct_id.nunique()), "docs_kept": int(len(corpus)),
        "docs_unusable": int(len(gt) - len(corpus)),
        "doc_types": corpus.doc_type.value_counts().to_dict(),
        "pages": {"median": float(corpus.pages.median()), "min": int(corpus.pages.min()), "max": int(corpus.pages.max()),
                  "total": int(corpus.pages.sum())},
        "words": {"median": float(corpus.words.median()), "max": int(corpus.words.max()), "total": int(corpus.words.sum())},
        "headings_per_1k_median": round(float(corpus.headings_per_1k.median()), 1),
        "reading_ease": {"median": round(float(f["reading ease"].median()), 1),
                         "by_type": f.groupby("doc_type")["reading ease"].median().round(1).to_dict()},
        "garbled_ratio": {"median": round(float(f["garbled-token ratio"].median()), 4),
                          "max": round(float(f["garbled-token ratio"].max()), 4)},
        "docs_with_contacts": int((f["contact details"] > 0).sum()), "docs_with_high_phi": int((f["high-risk PHI"] > 0).sum()),
        "cleaning": {"median_boilerplate_lines": float(clean_rep.boilerplate_lines.median()),
                     "max_boilerplate_lines": int(clean_rep.boilerplate_lines.max()),
                     "total_boilerplate_lines": int(clean_rep.boilerplate_lines.sum()),
                     "total_page_numbers": int(clean_rep.page_numbers.sum()),
                     "total_hyphen_fixes": int(clean_rep.hyphen_fixes.sum()),
                     "median_pct_removed": float(clean_rep.pct_removed.median())},
        "gt_completeness": {c: round(float(gt[c].map(lambda v: v not in (None, [], "") and not (isinstance(v, float) and np.isnan(v))).mean()), 3)
                            for c in ["sponsor", "phase", "conditions", "interventions", "primary_endpoints", "target_enrollment", "document_date"]},
        "corr_top": sorted([(a, b, round(float(corr.loc[a, b]), 2)) for i, a in enumerate(cols) for b in cols[i + 1:]],
                           key=lambda x: -abs(x[2]))[:6],
        "training": {"examples": summ["examples"], "documents": summ["documents"],
                     "mean_chars_by_class": train.groupby("label").chars.mean().round(0).to_dict()},
    }
    (OUT / "data_stats.json").write_text(json.dumps(stats, indent=2, default=str), encoding="utf-8")
    print(json.dumps(stats, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
