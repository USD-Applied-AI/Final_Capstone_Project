# ClinReady — An Agentic AI-Readiness Gateway for Clinical Trial Document RAG

*AAI-590 Capstone · M.S. Applied Artificial Intelligence · University of San Diego*

ClinReady decides whether a clinical trial document (protocol, statistical analysis plan, consent form, …) is
**fit for AI use before it is vectorized**, and maintains one shared, quality-gated vector store that every team
reuses instead of re-embedding the same documents.

A multi-agent pipeline parses any format (PDF / Word / PowerPoint / text), cleans it, detects duplicates, extracts
business metadata with an LLM, and scores readiness with three independent signals: **classic data-quality
dimensions**, an **LLM-as-a-judge context assessment**, and a **fine-tuned transformer** that classifies every chunk
as clean / OCR-noise / shuffled / PHI / fragment. Approved documents are embedded once into ChromaDB and served
through a cited RAG assistant; everything else goes to a human review queue with remediation advice.

```
Upload ─► Registry ─► Ingestion+Cleaning ─► Near-dup ─► Metadata extraction (LLM)
                                                  │
           Classic DQ (9 dims) ─► Context DQ (LLM judge) ─► Neural DQ (fine-tuned DistilBERT-class model)
                                                  │
                         Readiness scoring ─► approve ─► Vectorize ─► shared vector DB ─► RAG assistant
                                          └─► remediate ─► human review queue   └─► reject
           (exact / near duplicates short-circuit to "reuse existing vectors")
```

---

## Where each required project element lives

| Guideline element | Notebook (narrative + results) | Implementation |
|---|---|---|
| **Data Cleaning** | [`notebooks/01_data_collection_and_cleaning.ipynb`](notebooks/01_data_collection_and_cleaning.ipynb) | `scripts/fetch_ctgov.py`, `clinready/cleaning.py`, `clinready/parsing.py` |
| **Exploratory Data Analysis** | [`notebooks/02_exploratory_data_analysis.ipynb`](notebooks/02_exploratory_data_analysis.ipynb) | `clinready/textutil.py`, `clinready/training/dataset.py` |
| **Model/Pipeline Design and Building** | [`notebooks/03_pipeline_design_and_build.ipynb`](notebooks/03_pipeline_design_and_build.ipynb) | `clinready/orchestrator.py`, `clinready/agents/*` |
| **Model Training** | [`notebooks/04_model_training.ipynb`](notebooks/04_model_training.ipynb) | `clinready/training/train.py` |
| **Model Optimization** | [`notebooks/05_model_optimization.ipynb`](notebooks/05_model_optimization.ipynb) | `clinready/training/optimize.py` |
| **Model/Pipeline Analysis and Discussion** | [`notebooks/06_evaluation_and_analysis.ipynb`](notebooks/06_evaluation_and_analysis.ipynb) | `scripts/evaluate_gate.py`, `scripts/evaluate_rag.py` |

PDF exports of all executed notebooks are in [`notebooks/pdf/`](notebooks/pdf/).

---

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu126   # or the CPU build from PyPI
pip install -r requirements.txt

python scripts/make_demo_docs.py          # synthetic demo documents covering every pipeline path
streamlit run app/app.py                  # http://localhost:8501 -> "Ingest & Process" -> "Process demo set"
```

Reproduce the data, model and results end-to-end by running notebooks `01` → `06` in order
(`jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb`). Trained weights are not committed
(GitHub's 100 MB limit); notebooks 04–05 recreate them in `models/`.

### LLM provider

The default provider is `offline` (deterministic heuristics, no key, $0) so everything runs out of the box. For the
LLM agents, put `GROQ_API_KEY=...` in `.env` (see `.env.example`) or run a local model with Ollama, then choose the
provider and a model per agent in **⚙️ Configuration**. Every LLM agent falls back to its heuristic if a call fails;
the failure is visible in the trace.

---

## UI (Streamlit)

| Tab | Content |
|---|---|
| 🏠 Overview | KPIs, pipeline diagram, readiness distribution, recent activity |
| 📤 Ingest & Process | Upload; live per-agent progress; readiness gauge; classic / context / neural breakdowns; reasons; remediation |
| 🔍 Agent Trace Explorer | Path through the agent graph, timeline, every step's output, every LLM/model call (prompt, response, tokens, latency, cost), config snapshot |
| 📚 Document Registry & Review | Shared registry, filters, export; human-in-the-loop review queue (approve & vectorize / reject); per-document report and stored chunks |
| 💬 RAG Assistant | Query-planner → filtered hybrid retrieval → cited answers with source readiness scores |
| 📊 Data Quality Dashboard | Decisions by type, classic vs context scatter, dimension heatmap, weakest dimensions, recurring issues, section coverage |
| 💰 Agent Cost Monitoring | Spend by agent / model / day, tokens, latency p50/p95, failures, cost per document, dedup savings, what-if model re-pricing, budget projection, insights, call ledger |
| ⚙️ Configuration & Agents | Provider & API key, model per agent, neural classifier, thresholds, weights, pricing, agent catalog with prompts, data reset |

---

## Repository map (every file)

```
README.md                      this file
requirements.txt               Python dependencies (torch installed separately, see Quick start)
.env.example                   template for API keys (.env is git-ignored)
.gitignore                     excludes venv, generated data, model weights, secrets
.streamlit/config.toml         UI theme and upload limit

app/                           Streamlit user interface
  app.py                       entry point; page navigation and sidebar provider status
  common.py                    shared UI helpers: cached store, palette, chart styling, gauge, neural panel
  views/overview.py            landing page KPIs, pipeline diagram, readiness histogram, recent activity
  views/ingest.py              upload + live agent progress + per-document result cards
  views/trace.py               agent trace explorer (graph path, timeline, step details, LLM calls, config)
  views/registry.py            document registry, human review queue, document detail, re-run / delete
  views/chat.py                RAG assistant with retrieval filters and cited sources
  views/quality.py             portfolio data-quality dashboard
  views/costs.py               agent cost / latency / token monitoring, savings, projections
  views/settings.py            configuration editor, agent catalog with prompts, admin reset

clinready/                     core Python package
  __init__.py                  package version
  config.py                    load/save settings.yaml and schema; API-key lookup from environment
  db.py                        SQLite store: documents, runs, agent steps, LLM call ledger, dedup savings
  llm.py                       provider-agnostic LLM client (Groq/Ollama/OpenAI-compatible) with token & cost metering
  prompts.py                   prompt templates of all LLM agents
  parsing.py                   PDF / DOCX / PPTX / TXT parsers, heading detection, section splitting
  cleaning.py                  data cleaning: running headers/footers, page numbers, hyphenation, whitespace
  textutil.py                  hashing, MinHash, text-integrity signals, PHI patterns, dates, chunking
  vectorstore.py               ChromaDB wrapper (+ dependency-free hashing embedder for tests)
  orchestrator.py              LangGraph state machine wiring the agents; human approval; deletion
  rag.py                       RAG chat agent: query planning, filtered retrieval, hybrid re-ranking, cited answers
  agents/base.py               agent context/result types and the agent catalog shown in the UI
  agents/registry.py           Registry agent (exact fingerprint) and Near-duplicate agent (MinHash)
  agents/ingestion.py          Ingestion agent: parse + clean + structure statistics
  agents/extraction.py         Metadata extraction agent: regex pre-extraction + LLM extraction with evidence
  agents/classic_dq.py         Classic DQ agent: 9 dimensions incl. structure and PHI privacy
  agents/context_dq.py         Context DQ agent: LLM-as-a-judge + deterministic section coverage
  agents/neural_dq.py          Neural DQ agent: fine-tuned chunk classifier as a readiness signal
  agents/scoring.py            Readiness scoring: weighted score, hard rules, decision, remediation advice
  agents/vectorization.py      Section-aware chunking with contextual headers -> vector DB
  eval/degrade.py              controlled document degradations used to build labeled evaluation sets
  training/dataset.py          weakly-supervised chunk dataset (clean + 4 corruption classes), split by document
  training/train.py            TF-IDF+LR baseline and transformer fine-tuning loop (fp16, warm-up, early stopping)
  training/optimize.py         backbone / learning-rate / sequence-length sweep, best-model selection, rule comparator
  training/model.py            cached inference wrapper used by the Neural DQ agent

config/
  settings.yaml                all tunables: provider, models, weights, thresholds, pricing, paths
  clinical_schema.yaml         business metadata schema and expected sections per document type (ICH E3/E6, 21 CFR 50.25)

scripts/
  fetch_ctgov.py               download protocols/SAPs/ICFs + registry ground truth from ClinicalTrials.gov API v2
  build_eval_set.py            build a labeled document-level evaluation set (clean, converted, degraded, duplicates)
  evaluate_gate.py             H1/H3: readiness-gate precision/recall, duplicate detection, metadata accuracy, cost
  evaluate_rag.py              H2: gated vs ungated knowledge base, RAGAS-style metrics
  make_demo_docs.py            synthetic demo documents (fictional trial) covering every pipeline path
  build_notebooks.py           generates the six submission notebooks and the Colab sweep notebook
  make_colab_bundle.py         packages code + training data for the Colab sweep (dist/clinready_colab_bundle.zip)

notebooks/                     01–06 submission notebooks (see table above); pdf/ holds their PDF exports
  colab_model_sweep.ipynb      time-boxed transformer sweep for the larger backbones on a Colab T4 GPU

report/                        capstone report generation (template-based, reproducible)
  content.py                   text of every report section + APA bibliography
  build_report.py              fills the AAI-590 Word template (styles, two columns, captions, Works Cited)
  build_all.py                 builds each weekly draft + the full draft (.docx and .pdf via Word)
  make_data_figures.py         Data Summary figures and statistics (figures/data_stats.json)
  make_method_figures.py       pipeline architecture diagram
  make_pm_plan.py              project management plan (Gantt, Scrum/Kanban board, task table) as PDF
  figures/                     generated report figures
models/                        trained models (weights git-ignored; results.json + configs kept)
  readiness_classifier/        the selected best model loaded by the Neural DQ agent
tests/                         pytest suite (offline: heuristic agents, hashing embedder, TF-IDF model)
  conftest.py                  fixtures: synthetic samples in all formats, isolated store/vector DB
  test_units.py                parsers, dedup, PHI, integrity, chunking, extraction, LLM cost accounting
  test_pipeline.py             end-to-end decisions for every document variant, human approval, RAG retrieval
  test_neural.py               dataset corruptions, classifier training, Neural DQ agent integration
data/                          generated at runtime (git-ignored): raw docs, cleaned corpus, training data,
                               eval sets/results, registry DB, vector store, uploads
```

---

## Experiments

```powershell
python scripts/fetch_ctgov.py --n 40 --max-mb 6                        # real documents + ground truth
python -m clinready.training.dataset                                   # weakly-supervised chunk dataset
python -m clinready.training.train baseline                            # TF-IDF + LR
python -m clinready.training.optimize                                  # transformer sweep + install best
python scripts/build_eval_set.py --split-file data/training/dataset_summary.json --split test --out data/eval/test_docs
python scripts/evaluate_gate.py --set data/eval/test_docs --name gate_offline_with_neural
python scripts/evaluate_gate.py --set data/eval/test_docs --name gate_offline_no_neural --no-neural
python scripts/evaluate_gate.py --set data/eval/test_docs --name gate_groq_llama70b --provider groq --model llama-3.3-70b-versatile
python scripts/evaluate_rag.py  --set data/eval/test_docs --name rag_test_docs
```

The document-level evaluation uses only documents from the classifier's **test split**, so the neural agent is
never evaluated on text it was trained on.

## Tests

```powershell
python -m pytest -q
```

## Limitations

- Training labels come from synthetic corruptions of real text; they approximate, not reproduce, real-world defects.
- The corpus is ~45 public documents; sponsor-internal documents (eTMF) would be the production source.
- Scanned pages are detected but not OCR'd; adding OCR (Tesseract / Docling) is a natural extension.
- LLM pricing in `config/settings.yaml` is approximate; verify against the provider's price list.
- Demo documents are synthetic; the ZX-101 trial, sponsor and identifiers are fictional.
