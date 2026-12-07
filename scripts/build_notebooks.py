"""Generate the six submission notebooks (one per required code element) as .ipynb files.

    python scripts/build_notebooks.py            # writes notebooks/0*.ipynb
    jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb

The heavy lifting lives in the `clinready` package; notebooks narrate, run and visualise it.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks"

SETUP = """# --- setup: run from the project root so relative paths (data/, models/) resolve ---
import os, sys, json, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
import pandas as pd, numpy as np, matplotlib.pyplot as plt
pd.set_option("display.max_colwidth", 80); pd.set_option("display.width", 160)
# validated categorical palette (fixed order) + status colours used throughout the project
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e7e7e7", "axes.prop_cycle": plt.cycler(color=SERIES)})
print("project root:", ROOT)"""


def md(text: str) -> dict:
    """Markdown notebook cell."""
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text: str) -> dict:
    """Code notebook cell."""
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")}


def notebook(cells: list[dict]) -> dict:
    """Notebook JSON structure from a list of cells."""
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


NB = {}

# =========================================================================================== 01
NB["01_data_collection_and_cleaning"] = [
    md("""# 01 · Data Collection & Cleaning
**Project element:** *Data Cleaning*

ClinReady's corpus is real clinical-trial documentation published on **ClinicalTrials.gov**. Since the 2017
Final Rule (42 CFR Part 11), sponsors of applicable trials upload the full protocol, statistical analysis plan (SAP)
and sometimes the informed consent form (ICF). The registry's structured record for each trial (sponsor, phase,
conditions, interventions, endpoints, enrollment) is kept as **ground truth** for evaluating metadata extraction.

In a live deployment the same documents would arrive from a sponsor's eTMF / regulatory document-management system.

This notebook: (1) downloads documents + registry metadata, (2) inspects raw extraction quality, (3) applies the
cleaning step used by the ingestion agent, (4) filters unusable documents and (5) saves the cleaned corpus."""),
    code(SETUP),
    md("## 1. Download documents and registry ground truth\nSkipped automatically if the corpus already exists (`scripts/fetch_ctgov.py` is idempotent)."),
    code("""raw_dir = Path("data/raw/ctgov")
if len(list(raw_dir.glob("*.pdf"))) < 40:
    !python scripts/fetch_ctgov.py --n 40 --max-mb 6
gt = pd.read_json(raw_dir / "ground_truth.jsonl", lines=True)
print(f"{len(gt)} documents from {gt.nct_id.nunique()} trials")
gt[["local_file", "nct_id", "doc_type", "phase", "sponsor", "target_enrollment", "document_date"]].head(10)"""),
    md("## 2. Registry metadata completeness\nMissing ground-truth fields limit which extraction fields can be scored later."),
    code("""fields = ["title", "sponsor", "phase", "conditions", "interventions", "primary_endpoints", "target_enrollment", "document_date"]
present = {f: gt[f].map(lambda v: v not in (None, [], "") and not (isinstance(v, float) and np.isnan(v))).mean() for f in fields}
ax = pd.Series(present).sort_values().plot.barh(color=SERIES[0], figsize=(6, 3.2))
ax.set_xlim(0, 1); ax.set_xlabel("share of documents with value"); ax.set_title("Registry ground-truth completeness")
plt.tight_layout(); plt.show()
gt.doc_type.value_counts().rename("documents").to_frame()"""),
    md("""## 3. Raw extraction vs cleaned text
Every document is parsed twice - raw, and with `clinready.cleaning.clean_pages`, which removes:
running headers/footers (lines repeated on ≥40% of pages), page-number lines, hyphenated line breaks,
control/zero-width characters and redundant whitespace."""),
    code("""from clinready.parsing import parse_file
rows, corpus = [], []
for pdf in sorted(raw_dir.glob("*.pdf")):
    raw = parse_file(pdf, table_scan_pages=0, clean=False)
    cln = parse_file(pdf, table_scan_pages=0, clean=True)
    rep = cln.cleaning
    rows.append({"file": pdf.name, "pages": cln.n_pages, "raw_chars": len(raw.full_text), "clean_chars": len(cln.full_text),
                 "boilerplate_lines": rep["boilerplate_lines_removed"], "page_numbers": rep["page_number_lines_removed"],
                 "hyphen_fixes": rep["hyphen_breaks_fixed"], "pct_removed": rep["chars_removed_pct"],
                 "headings": len(cln.headings)})
    corpus.append({"file": pdf.name, "text": cln.full_text, "pages": cln.n_pages, "headings": len(cln.headings),
                   "low_text_pages": sum(1 for p in cln.pages if p.chars < 200)})
clean_report = pd.DataFrame(rows)
clean_report.describe().round(1)"""),
    code("""ex = clean_report.sort_values("boilerplate_lines", ascending=False).iloc[0]
print("Most boilerplate:", ex.file)
print("Repeated lines removed (examples):", parse_file(raw_dir / ex.file, table_scan_pages=0).cleaning["examples"])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
clean_report.boilerplate_lines.plot.hist(bins=20, ax=ax[0], color=SERIES[0]); ax[0].set_title("Header/footer lines removed per doc")
clean_report.pct_removed.plot.hist(bins=20, ax=ax[1], color=SERIES[1]); ax[1].set_title("% of characters removed")
plt.tight_layout(); plt.show()"""),
    md("## 4. Filter unusable documents\nDocuments with almost no extractable text (scanned without OCR) cannot be used as *clean* training text."),
    code("""corpus_df = pd.DataFrame(corpus)
corpus_df["chars"] = corpus_df.text.str.len()
corpus_df["low_text_share"] = corpus_df.low_text_pages / corpus_df.pages
unusable = corpus_df[(corpus_df.chars < 5000) | (corpus_df.low_text_share > 0.5)]
print(f"{len(unusable)} unusable document(s):", unusable.file.tolist())
corpus_df = corpus_df.drop(unusable.index)
print(f"{len(corpus_df)} documents kept")"""),
    md("## 5. Save the cleaned corpus"),
    code("""out = Path("data/processed_corpus"); out.mkdir(parents=True, exist_ok=True)
merged = corpus_df.merge(gt, left_on="file", right_on="local_file", how="left")
merged.drop(columns=["local_file"]).to_json(out / "corpus.jsonl", orient="records", lines=True)
clean_report.to_csv(out / "cleaning_report.csv", index=False)
print("saved", len(merged), "documents ->", out / "corpus.jsonl")"""),
]

# =========================================================================================== 02
NB["02_exploratory_data_analysis"] = [
    md("""# 02 · Exploratory Data Analysis
**Project element:** *Exploratory Data Analysis*

Questions: How large and how structured are the documents? Which quality issues occur naturally? How do the
document-level features relate to each other? And what does the classifier's training data look like?"""),
    code(SETUP),
    code("""corpus = pd.read_json("data/processed_corpus/corpus.jsonl", lines=True)
corpus["words"] = corpus.text.str.split().str.len()
corpus["headings_per_1k_words"] = corpus.headings / (corpus.words / 1000)
print(len(corpus), "documents")
corpus[["pages", "words", "headings", "headings_per_1k_words", "low_text_pages"]].describe().round(1)"""),
    md("## 1. Document size and type"),
    code("""fig, ax = plt.subplots(1, 3, figsize=(13, 3.3))
corpus.doc_type.value_counts().plot.bar(ax=ax[0], color=SERIES[0]); ax[0].set_title("Documents by type"); ax[0].tick_params(axis="x", rotation=0)
corpus.pages.plot.hist(bins=20, ax=ax[1], color=SERIES[0]); ax[1].set_title("Pages per document"); ax[1].set_xlabel("pages")
corpus.words.plot.hist(bins=20, ax=ax[2], color=SERIES[0]); ax[2].set_title("Words per document"); ax[2].set_xlabel("words")
plt.tight_layout(); plt.show()
corpus.groupby("doc_type")[["pages", "words", "headings"]].median()"""),
    md("## 2. Naturally occurring quality signals\nComputed with the same functions the Classic DQ agent uses."),
    code("""from clinready import textutil as tu
import textstat
sig = []
for r in corpus.itertuples():
    integ = tu.text_integrity(r.text)
    phi = tu.detect_phi(r.text)
    ncts = tu.nct_ids(r.text)
    sig.append({"file": r.file, "doc_type": r.doc_type,
                "garbage_ratio": integ["garbage_token_ratio"], "stopword_ratio": integ["stopword_ratio"],
                "reading_ease": textstat.flesch_reading_ease(r.text[:60000]),
                "dup_paragraph_ratio": tu.paragraph_duplication(r.text)["duplicate_ratio"],
                "phi_high": sum(h["count"] for h in phi if h["severity"] == "high"),
                "contacts": sum(h["count"] for h in phi if h["severity"] == "low"),
                "distinct_ncts": len(ncts), "pages": r.pages, "words": r.words, "headings_per_1k": r.headings_per_1k_words})
sig = pd.DataFrame(sig)
sig.describe().round(3)"""),
    code("""fig, ax = plt.subplots(1, 3, figsize=(13, 3.3))
for t, g in sig.groupby("doc_type"):
    ax[0].hist(g.reading_ease, bins=12, alpha=.75, label=t)
ax[0].set_title("Flesch reading ease"); ax[0].legend()
sig.garbage_ratio.plot.hist(bins=20, ax=ax[1], color=SERIES[1]); ax[1].set_title("Garbled-token ratio (OCR proxy)")
sig.headings_per_1k.plot.hist(bins=20, ax=ax[2], color=SERIES[2]); ax[2].set_title("Headings per 1k words")
plt.tight_layout(); plt.show()
print("documents with high-risk PHI patterns:", (sig.phi_high > 0).sum(), "| with contact details:", (sig.contacts > 0).sum())
print("documents referencing >1 NCT id:", (sig.distinct_ncts > 1).sum())"""),
    md("## 3. Relationships between features"),
    code("""num = sig[["pages", "words", "headings_per_1k", "reading_ease", "garbage_ratio", "stopword_ratio", "dup_paragraph_ratio", "contacts"]]
corr = num.corr(method="spearman")
fig, ax = plt.subplots(figsize=(6.5, 5.2))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=45, ha="right")
ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
fig.colorbar(im, fraction=.046); ax.set_title("Spearman correlation of document features"); ax.grid(False)
plt.tight_layout(); plt.show()"""),
    md("## 4. Classifier training data (weak supervision)\nBuilt by `clinready.training.dataset`: clean chunks + one corrupted copy each, split **by document**."),
    code("""from clinready.training.dataset import build, LABELS
if not Path("data/training/readiness_train.jsonl").exists():
    build(Path("data/raw/ctgov"), Path("data/training"))
summary = json.loads(Path("data/training/dataset_summary.json").read_text())
counts = pd.DataFrame(summary["examples"]).T[LABELS]
print("documents per split:", summary["documents"])
ax = counts.plot.bar(stacked=True, figsize=(7, 3.3), color=[SERIES[5], SERIES[1], SERIES[6], SERIES[7], SERIES[3]])
ax.set_title("Training examples by split and class"); ax.tick_params(axis="x", rotation=0); plt.tight_layout(); plt.show()
counts"""),
    code("""train = pd.read_json("data/training/readiness_train.jsonl", lines=True)
train["chars"] = train.text.str.len()
print(train.groupby("label").chars.describe().round(0))
for lab in LABELS:
    print(f"\\n--- {lab} ---\\n", train[train.label == lab].text.iloc[3][:400])"""),
]

# =========================================================================================== 03
NB["03_pipeline_design_and_build"] = [
    md("""# 03 · Model / Pipeline Design & Building
**Project element:** *Model/Pipeline Design and Building*

ClinReady is a multi-agent pipeline orchestrated as a **LangGraph state machine**. Each agent reads the shared
state, adds its result and writes a trace step (status, summary, details, duration) and - for LLM/neural agents -
a metered call record (model, tokens, latency, cost).

```
registry ─exact dup─────────────────────────────────────────────────────► reuse ─► finalize
   └► ingestion (+cleaning) ─► dedup ─near dup─────────────────────────► reuse ─► finalize
                                  └► extraction ─► classic_dq ─► context_dq ─► neural_dq ─► scoring
                                                     approved ─► vectorization ─► finalize
                                                     remediate / rejected ─────► finalize (human review queue)
```"""),
    code(SETUP),
    code("""from clinready import config as cfg
from clinready.agents.base import AGENT_INFO
from clinready.orchestrator import PIPELINE_ORDER
pd.DataFrame([{"agent": a, "name": AGENT_INFO[a]["label"], "uses LLM": AGENT_INFO[a].get("uses_llm"),
               "responsibility": AGENT_INFO[a]["role"]} for a in PIPELINE_ORDER])"""),
    md("## Key configuration\nAll tunables live in `config/settings.yaml` and are snapshotted with every run."),
    code("""s = cfg.load_settings()
print("LLM provider:", s["llm"]["provider"], "| models:", {k: v["model"] for k, v in s["agents"].items()})
print("score weights:", {k: s["scoring"][k] for k in ("classic_weight", "context_weight", "neural_weight")})
print("thresholds:", {k: s["scoring"][k] for k in ("approve_threshold", "remediate_threshold")})
pd.Series(s["classic_dq"]["weights"], name="classic DQ weights").to_frame().T"""),
    md("## Run the pipeline on a real document and on degraded variants\nAn isolated workspace is used so the app's registry is untouched."),
    code("""import shutil, tempfile
from clinready.db import Store
from clinready.vectorstore import VectorStore
from clinready.orchestrator import run_pipeline
from clinready.eval.degrade import ocr_noise, inject_phi
from clinready.parsing import parse_file

work = Path(tempfile.mkdtemp())
store, vs = Store(work / "nb.db"), VectorStore(s, path=work / "vs")
src = sorted(Path("data/raw/ctgov").glob("*Prot*.pdf"))[0]
text = parse_file(src).full_text
(work / "ocr.txt").write_text(ocr_noise(text, rate=0.15), encoding="utf-8")
(work / "phi.txt").write_text(inject_phi(text), encoding="utf-8")
results = {}
for f in [src, src, work / "ocr.txt", work / "phi.txt"]:
    r = run_pipeline(f, f.name, settings=s, store=store, vectorstore_factory=lambda: vs, copy_upload=False)
    results[f.name + ("#2" if f.name in results else "")] = r
    rd = r.get("readiness") or {}
    print(f"{f.name:<40} -> {r['final_status']:<10} score={rd.get('score')}  hard rules={rd.get('hard_rules')}")"""),
    md("## Agent trace for the clean document"),
    code("""first = list(results.values())[0]
steps = pd.DataFrame(store.run_steps(first["run_id"]))[["seq", "agent", "status", "duration_ms", "summary"]]
steps.style.format({"duration_ms": "{:.0f}"})"""),
    code("""rd = first["readiness"]
dims = {**{f"classic·{k}": v["score"] for k, v in first["classic_dq"]["dimensions"].items()},
        **{f"context·{k}": v["score"] for k, v in first["context_dq"]["criteria"].items()}}
if first.get("neural_dq"): dims["neural·classifier"] = first["neural_dq"]["score"]
ax = pd.Series(dims).sort_values().plot.barh(figsize=(7, 5), color=SERIES[0])
ax.axvline(rd["thresholds"]["approve"], color="#191919", lw=1, ls="--"); ax.set_xlim(0, 100)
ax.set_title(f"Readiness profile - {first['filename']} (score {rd['score']}, {rd['decision']})"); plt.tight_layout(); plt.show()"""),
    md("## Throughput"),
    code("""t = store.df("SELECT agent, AVG(duration_ms) AS mean_ms, COUNT(*) AS n FROM agent_steps GROUP BY agent ORDER BY mean_ms DESC")
runs = store.df("SELECT filename, duration_ms/1000.0 AS seconds, decision FROM runs")
display(t.round(0)); display(runs.round(2))
shutil.rmtree(work, ignore_errors=True)"""),
]

# =========================================================================================== 04
NB["04_model_training"] = [
    md("""# 04 · Model Training
**Project element:** *Model Training*

Task: classify a chunk of clinical-document text into **clean / ocr_noise / shuffled / phi / fragment**.
A chunk that is not *clean* should not be embedded as-is.

Two model families on identical splits (split by document):

| | Model | Notes |
|---|---|---|
| Baseline | TF-IDF (word 1-2-grams + char 2-5-grams) → logistic regression | traditional ML |
| Neural | TinyBioBERT (14M params, biomedical) fine-tuned end-to-end | 4 transformer layers, 312 hidden, 12 heads, GELU; pooled [CLS] → dropout → linear(5); cross-entropy; AdamW (lr 1e-4, wd 0.01); linear warm-up 10% → decay; fp16; grad-clip 1.0; batch 16; ≤3 epochs, early stopping on val macro-F1 |"""),
    code(SETUP),
    code("""import torch
from clinready.training.dataset import LABELS, build
from clinready.training.train import train_baseline, train_transformer
print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
if not Path("data/training/readiness_train.jsonl").exists():
    build(Path("data/raw/ctgov"), Path("data/training"))"""),
    md("## 1. Baseline - TF-IDF + logistic regression"),
    code("""base = train_baseline()
print(f"trained in {base['train_seconds']} s | test macro-F1 {base['test']['macro_f1']} | binary not-ready F1 {base['test']['binary_not_ready_f1']}")
pd.DataFrame(base["test"]["per_class"]).T.loc[LABELS, ["precision", "recall", "f1-score", "support"]].round(3)"""),
    md("## 2. Fine-tune TinyBioBERT\n(~8-10 min on a 2 GB laptop GPU; results are cached in `models/` so re-running the notebook is fast.)"),
    code("""from clinready.training.optimize import run_name, MODELS
out = MODELS / run_name("nlpie/tiny-biobert", 1e-4, 256)
if (out / "results.json").exists():
    res = json.loads((out / "results.json").read_text())
else:
    res = train_transformer("nlpie/tiny-biobert", out_dir=out, lr=1e-4, epochs=3, batch_size=16, grad_accum=1, max_len=256)
print(f"params {res['params_millions']}M | epochs {res['epochs_run']} | {res['train_seconds']/60:.1f} min on {res['device']}")
print(f"test accuracy {res['test']['accuracy']} | macro-F1 {res['test']['macro_f1']} | binary not-ready F1 {res['test']['binary_not_ready_f1']}")"""),
    md("## 3. Learning curves\nTraining loss per logging step and validation loss / macro-F1 per epoch - used to check for over/under-fitting."),
    code("""h = res["history"]
steps, ev = pd.DataFrame(h["step"]), pd.DataFrame(h["epoch_eval"])
spe = steps.step.max() / steps.epoch.max()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
ax[0].plot(steps.step / spe, steps.train_loss, color=SERIES[0], lw=2, label="train loss")
ax[0].plot(ev.epoch, ev.val_loss, "o-", color=SERIES[1], lw=2, ms=8, label="validation loss")
ax[0].set_xlabel("epoch"); ax[0].set_title("Loss"); ax[0].legend()
ax[1].plot(ev.epoch, ev.val_macro_f1, "o-", color=SERIES[2], lw=2, ms=8, label="val macro-F1")
ax[1].plot(ev.epoch, ev.val_accuracy, "s-", color=SERIES[0], lw=2, ms=8, label="val accuracy")
ax[1].set_xlabel("epoch"); ax[1].set_ylim(min(.5, ev.val_macro_f1.min() - .05), 1); ax[1].set_title("Validation metrics"); ax[1].legend()
plt.tight_layout(); plt.show()"""),
    md("## 4. Test-set errors"),
    code("""def plot_cm(cm, title, ax):
    cm = np.array(cm); norm = cm / cm.sum(1, keepdims=True)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(LABELS))); ax.set_xticklabels(LABELS, rotation=40, ha="right")
    ax.set_yticks(range(len(LABELS))); ax.set_yticklabels(LABELS)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if norm[i, j] > .5 else "#191919", fontsize=8)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title); ax.grid(False)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
plot_cm(base["test"]["confusion_matrix"], "TF-IDF + LR", ax[0]); plot_cm(res["test"]["confusion_matrix"], "TinyBioBERT (fine-tuned)", ax[1])
plt.tight_layout(); plt.show()
pd.DataFrame(res["test"]["per_class"]).T.loc[LABELS, ["precision", "recall", "f1-score", "support"]].round(3)"""),
]

# =========================================================================================== 05
NB["05_model_optimization"] = [
    md("""# 05 · Model Optimization
**Project element:** *Model Optimization*

Search space (each run: 3 epochs max, early stopping on validation macro-F1, batch 8 × grad-accum 2, fp16):

* **Backbone** - TinyBioBERT (14M, biomedical), MiniLM-L6 (23M), MiniLM-L12 (33M), DistilBERT (66M), DistilBioBERT (65M, biomedical)
* **Learning rate** - 5e-5, 1e-4 for the compact models (local GPU); 3e-5, 5e-5 for the larger ones (Colab T4)
* **Max sequence length** - 256 vs 128 tokens (TinyBioBERT); MiniLM-L6 at 128 tokens (GPU memory)

Selection uses **validation** macro-F1 only; the test split is reported but never used for choosing.
The selected model is installed at `models/readiness_classifier`, where the Neural DQ agent loads it."""),
    code(SETUP),
    md("""### Compute
The local laptop GPU (NVIDIA MX450, 2 GB) trains the compact backbones (TinyBioBERT, MiniLM-L6); 33-66M-parameter
models spill out of its memory (~16 s/step for DistilBERT), so they were trained with identical code, data and seeds
on a Colab T4 GPU (`notebooks/colab_model_sweep.ipynb`), whose `results.json` files (and the winner's weights) were
copied into `models/`. The `hardware` column records where each run was trained; latency is only comparable within
the same hardware."""),
    code("""from clinready.training.optimize import (sweep, install_best, collect_results, run_name, MODELS,
                                         DEFAULT_BACKBONES, LOCAL_BACKBONES, has_weights)
from clinready.training.train import train_transformer
sweep(LOCAL_BACKBONES[:1], lrs=[5e-5, 1e-4], epochs=3, batch_size=16, grad_accum=1)            # TinyBioBERT, 256 tokens
sweep(LOCAL_BACKBONES[1:], lrs=[5e-5, 1e-4], max_lens=(128,), epochs=3, batch_size=16, grad_accum=1)  # MiniLM-L6, 128 tokens
table = collect_results()                                                       # + Colab runs
table"""),
    md("## Sequence-length ablation for the best configuration"),
    code("""best = table.iloc[0]
abl = MODELS / run_name(best.model, best.lr, 128)
if (abl / "results.json").exists():
    print("ablation already available")
else:
    # ablation on the local backbone (the Colab sweep is time-boxed and skips it)
    lb = table[table.model.isin(LOCAL_BACKBONES)].iloc[0]
    abl = MODELS / run_name(lb.model, lb.lr, 128)
    if not (abl / "results.json").exists():
        train_transformer(lb.model, out_dir=abl, lr=lb.lr, epochs=3, max_len=128, batch_size=16, grad_accum=1)
table = collect_results()
table"""),
    code("""fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
t = table.copy(); t["label"] = t.model.str.split("/").str[-1] + "\\nlr=" + t.lr.astype(str) + " len=" + t.max_len.astype(str)
t = t.sort_values("val_macro_f1")
ax[0].barh(t.label, t.val_macro_f1, color=SERIES[0]); ax[0].set_xlim(t.val_macro_f1.min() - .05, 1)
ax[0].set_title("Validation macro-F1 by configuration"); ax[0].tick_params(axis="y", labelsize=7)
for m, g in table.groupby("model"):
    ax[1].scatter(g.ms_per_chunk, g.test_macro_f1, s=80, label=m.split("/")[-1], edgecolor="white", linewidth=2)
ax[1].set_xlabel("inference ms / chunk"); ax[1].set_ylabel("test macro-F1"); ax[1].set_title("Quality vs speed"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()"""),
    md("## Install the selected model"),
    code("""path = install_best(table)
print("installed:", path)
print(json.loads((path / "selected_from.json").read_text()))"""),
]

# =========================================================================================== 06
NB["06_evaluation_and_analysis"] = [
    md("""# 06 · Model / Pipeline Analysis & Discussion
**Project element:** *Model/Pipeline Analysis and Discussion*

1. **Chunk level** - rule-based checks vs TF-IDF baseline vs fine-tuned transformer (test split).
2. **Document level (H1/H3)** - does the readiness gate catch degraded documents and duplicates? Evaluated on
   documents from the classifier's *test* split only (no leakage), with and without the neural agent.
3. **Knowledge-base level (H2)** - RAG quality of a gated vs an ungated vector store.
4. Cost / latency and error analysis."""),
    code(SETUP),
    md("## 1. Chunk-level comparison"),
    code("""from clinready.training.dataset import LABELS, load_split
from clinready.training.optimize import evaluate_rules, BEST_DIR
from clinready.training.model import load_classifier
rules = evaluate_rules("test")
base = json.loads(Path("models/baseline_tfidf_lr/results.json").read_text())
best = json.loads((BEST_DIR / "results.json").read_text())
cmp = pd.DataFrame([
    {"model": "Rule-based checks", "macro_f1": rules["macro_f1"], "accuracy": rules["accuracy"], "binary_not_ready_f1": rules["binary_not_ready_f1"], "ms/chunk": None},
    {"model": "TF-IDF + LR", "macro_f1": base["test"]["macro_f1"], "accuracy": base["test"]["accuracy"], "binary_not_ready_f1": base["test"]["binary_not_ready_f1"], "ms/chunk": base["test_ms_per_chunk"]},
    {"model": f"Fine-tuned {best['model'].split('/')[-1]}", "macro_f1": best["test"]["macro_f1"], "accuracy": best["test"]["accuracy"], "binary_not_ready_f1": best["test"]["binary_not_ready_f1"], "ms/chunk": best["test"]["ms_per_chunk"]},
])
display(cmp)
per = pd.DataFrame({name: {l: r["per_class"][l]["f1-score"] for l in LABELS} for name, r in
                    [("Rules", rules), ("TF-IDF+LR", base["test"]), ("Transformer", best["test"])]})
ax = per.plot.bar(figsize=(9, 3.4), color=SERIES[:3]); ax.set_ylim(0, 1.05); ax.set_title("Test F1 per class"); ax.tick_params(axis="x", rotation=0)
plt.tight_layout(); plt.show()"""),
    md("### Error analysis - what does the transformer still get wrong?"),
    code("""clf = load_classifier(BEST_DIR)
test = load_split(Path("data/training/readiness_test.jsonl"))
probs = clf.predict_proba([r["text"] for r in test])
pred = probs.argmax(1)
err = pd.DataFrame([{"true": r["label"], "pred": LABELS[p], "p_pred": round(float(probs[i].max()), 3), "text": r["text"][:220]}
                    for i, (r, p) in enumerate(zip(test, pred)) if r["label_id"] != p])
print(len(err), "errors of", len(test))
display(err.groupby(["true", "pred"]).size().rename("n").sort_values(ascending=False).to_frame())
err.sort_values("p_pred", ascending=False).head(8)"""),
    md("## 2. Document-level gate evaluation (held-out test documents)"),
    code("""eval_set = Path("data/eval/test_docs")
if not (eval_set / "labels.csv").exists():
    !python scripts/build_eval_set.py --split-file data/training/dataset_summary.json --split test --max-docs 20 --out data/eval/test_docs
for name, extra in [("gate_offline_no_neural", "--no-neural"), ("gate_offline_with_neural", "")]:
    if not Path(f"data/eval/runs/{name}/summary.json").exists():
        !python scripts/evaluate_gate.py --set data/eval/test_docs --name {name} {extra}
g = {n: json.loads(Path(f"data/eval/runs/{n}/summary.json").read_text()) for n in ["gate_offline_no_neural", "gate_offline_with_neural"]}
pd.DataFrame({n: {k: v[k] for k in ["gate_precision", "gate_recall", "gate_f1", "degraded_kept_out_of_vector_db",
                                    "clean_content_available_in_vector_db", "exact_duplicate_detection",
                                    "cross_format_duplicate_detection", "mean_seconds_per_doc", "total_cost_usd"]} for n, v in g.items()})"""),
    code("""pv = pd.DataFrame({n: {k: d["flagged_not_ready"] / d["n"] for k, d in v["per_variant"].items()} for n, v in g.items()})
ax = pv.drop(index=[i for i in ["clean_converted", "exact_copy"] if i in pv.index]).plot.bar(figsize=(9, 3.4), color=SERIES[:2])
ax.set_ylim(0, 1.05); ax.set_title("Share of each variant flagged as not ready"); ax.tick_params(axis="x", rotation=25)
plt.tight_layout(); plt.show()
pd.DataFrame({n: v["metadata_field_accuracy"] for n, v in g.items()})"""),
    md("""### LLM-agent runs
With a provider configured (e.g. `GROQ_API_KEY` in `.env`), run the same evaluation per candidate model and they
appear below automatically:
```
python scripts/evaluate_gate.py --set data/eval/test_docs --name gate_groq_llama70b --provider groq --model llama-3.3-70b-versatile
```"""),
    code("""runs = {p.parent.name: json.loads(p.read_text()) for p in Path("data/eval/runs").glob("gate_*/summary.json")}
pd.DataFrame({n: {"provider": v["provider"], "gate_f1": v["gate_f1"], "recall": v["gate_recall"], "precision": v["gate_precision"],
                  "sec/doc": v["mean_seconds_per_doc"], "cost $": v["total_cost_usd"]} for n, v in runs.items()}).T"""),
    md("## 3. Gated vs ungated knowledge base (RAG)"),
    code("""if not Path("data/eval/runs/rag_test_docs/rag_summary.json").exists():
    !python scripts/evaluate_rag.py --set data/eval/test_docs --name rag_test_docs
rag = json.loads(Path("data/eval/runs/rag_test_docs/rag_summary.json").read_text())
r = pd.DataFrame({"gated": rag["gated"], "ungated": rag["ungated"]})
display(r.assign(delta=r.gated - r.ungated).round(3)); print("chunks:", rag["chunks"], "| questions:", rag["n_questions"])
ax = r.plot.bar(figsize=(8, 3.4), color=[SERIES[0], SERIES[1]]); ax.set_ylim(0, 1.05); ax.tick_params(axis="x", rotation=0)
ax.set_title("RAG quality: gated vs ungated knowledge base"); plt.tight_layout(); plt.show()"""),
    md("""## 4. Discussion
*(Summarise here after running: which signal - rules, neural classifier, LLM judge - contributes most; where each
fails; cost/latency trade-offs; limitations - synthetic corruptions approximate real defects, small number of source
documents, pilot-scale RAG question set; next steps.)*"""),
]


NB["colab_model_sweep"] = [
    md("""# Colab · Transformer sweep on a T4 GPU
Runs the larger backbones of the optimisation sweep with the **same code and data** as the local project
(the laptop GPU is too small for them). Steps:

1. *Runtime → Change runtime type → T4 GPU*.
2. Run the first cell and upload `dist/clinready_colab_bundle.zip` (create it locally with
   `python scripts/make_colab_bundle.py`).
3. Run all. The sweep is **time-boxed to 12 minutes** (runs start in priority order: Distil-BioBERT, DistilBERT,
   MiniLM at lr 5e-5, then lr 3e-5 if time remains), so the notebook finishes in ~10-15 minutes.
   Results are also copied to your Google Drive (`MyDrive/clinready_results/`).
4. Download `colab_results.zip` and extract it into the project root (it contains `models/...`), then run
   notebook 05 locally."""),
    code("""!nvidia-smi --query-gpu=name,memory.total --format=csv
from google.colab import files
uploaded = files.upload()          # choose clinready_colab_bundle.zip
!mkdir -p /content/proj && unzip -q -o clinready_colab_bundle.zip -d /content/proj
%cd /content/proj
!pip -q install transformers scikit-learn pyyaml python-dotenv datasketch textstat"""),
    code("""import torch
assert torch.cuda.is_available(), ("No GPU attached! Runtime -> Change runtime type -> T4 GPU, then re-run from the top. "
                                   "On CPU this sweep takes many hours.")
print("GPU:", torch.cuda.get_device_name(0))
import sys, json; sys.path.insert(0, "/content/proj")
from transformers import logging; logging.set_verbosity_error()
from clinready.training.optimize import sweep, collect_results, install_best, run_name, MODELS, DEFAULT_BACKBONES
from clinready.training.train import train_transformer
table = sweep(DEFAULT_BACKBONES, lrs=[5e-5, 3e-5], epochs=3, batch_size=16, grad_accum=1, time_budget_min=12)
table = collect_results(); install_best(table)
table"""),
    code("""# package: results.json of every run + full weights of the selected best model only
import shutil, zipfile, pathlib
with zipfile.ZipFile("colab_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in pathlib.Path("models").rglob("*"):
        if p.is_file() and (p.name == "results.json" or p.parts[1] == "readiness_classifier"):
            z.write(p, p.as_posix())
print(round(pathlib.Path("colab_results.zip").stat().st_size / 1e6, 1), "MB")
try:
    from google.colab import drive; drive.mount("/content/drive")
    pathlib.Path("/content/drive/MyDrive/clinready_results").mkdir(parents=True, exist_ok=True)
    shutil.copy("colab_results.zip", "/content/drive/MyDrive/clinready_results/colab_results.zip")
except Exception as e:
    print("Drive copy skipped:", e)
files.download("colab_results.zip")"""),
]


NB["colab_evaluation"] = [
    md("""# Colab · Held-out evaluation (gate + RAG) on a GPU
Runs Notebook 06's experiments on a Colab GPU: the readiness gate with and without the neural agent, and the gated vs
ungated RAG comparison, on the documents the classifier never saw. **~15-20 minutes on a T4.**

1. *Runtime → Change runtime type → T4 GPU* (check the top-right shows a GPU).
2. Run all. When asked, upload `dist/clinready_eval_bundle.zip`. The trained model is read from
   `MyDrive/clinready_results/colab_results.zip` if the sweep notebook saved it there; otherwise you are asked to upload
   `colab_results.zip`.
3. *(Optional)* To include the LLM agents, add your Groq key as a Colab **Secret** named `GROQ_API_KEY`
   (key icon in the left sidebar) before running - never paste keys into a cell.
4. `eval_results.zip` downloads at the end - put it in the project root."""),
    code("""import torch
assert torch.cuda.is_available(), "No GPU attached! Runtime -> Change runtime type -> T4 GPU, then re-run."
print("GPU:", torch.cuda.get_device_name(0))
from google.colab import files
print("Upload clinready_eval_bundle.zip")
up = files.upload()
!mkdir -p /content/proj && unzip -q -o clinready_eval_bundle.zip -d /content/proj
%cd /content/proj
!pip -q install chromadb langgraph pymupdf python-docx python-pptx datasketch textstat python-dotenv openai pyyaml"""),
    code("""# trained readiness classifier: from Google Drive if available, otherwise upload colab_results.zip
import os, zipfile, pathlib
src = None
try:
    from google.colab import drive; drive.mount("/content/drive")
    cand = pathlib.Path("/content/drive/MyDrive/clinready_results/colab_results.zip")
    src = cand if cand.exists() else None
except Exception as e:
    print("Drive not mounted:", e)
if src is None:
    print("Upload colab_results.zip (the file from the sweep notebook)")
    up = files.upload(); src = pathlib.Path(list(up)[0])
zipfile.ZipFile(src).extractall("/content/proj")
print("model files:", sorted(p.name for p in pathlib.Path("models/readiness_classifier").iterdir()))"""),
    code("""# optional: Groq key from Colab Secrets (enables the LLM agents for one extra run)
try:
    from google.colab import userdata
    os.environ["GROQ_API_KEY"] = userdata.get("GROQ_API_KEY")
    HAVE_GROQ = bool(os.environ["GROQ_API_KEY"])
except Exception:
    HAVE_GROQ = False
print("Groq LLM run:", HAVE_GROQ)"""),
    code("""SET = "data/eval/test_docs"; EMB = "--embedding sentence_transformers"
!python scripts/evaluate_gate.py --set {SET} --name gate_offline_with_neural {EMB}
!python scripts/evaluate_gate.py --set {SET} --name gate_offline_no_neural --no-neural {EMB}
!python scripts/evaluate_rag.py --set {SET} --name rag_test_docs {EMB}
if HAVE_GROQ:
    !python scripts/evaluate_gate.py --set {SET} --name gate_groq_llama70b --provider groq --model llama-3.3-70b-versatile {EMB}"""),
    code("""# package the result files (summaries + per-file CSVs; no databases / vector stores)
with zipfile.ZipFile("eval_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in pathlib.Path("data/eval/runs").rglob("*"):
        if p.is_file() and p.suffix in (".json", ".csv"):
            z.write(p, p.as_posix())
print(sorted(z.namelist() for z in [zipfile.ZipFile("eval_results.zip")])[0])
files.download("eval_results.zip")"""),
]


def main() -> int:
    """Write all notebooks."""
    OUT.mkdir(exist_ok=True)
    for name, cells in NB.items():
        (OUT / f"{name}.ipynb").write_text(json.dumps(notebook(cells), indent=1), encoding="utf-8")
        print("wrote", OUT / f"{name}.ipynb")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
