# ClinReady: An Agentic AI-Readiness Gateway for Clinical Trial Document RAG

This project is a part of the AAI-590 (Capstone) course in the Applied Artificial Intelligence Program at the
University of San Diego (USD).

**-- Project Status: Completed**

---

## Installation

Tested on Windows 11 and Python 3.12. A CUDA GPU is optional (used for model training and faster inference).
Full step-by-step instructions, including troubleshooting, are in [setup.md](setup.md).

```powershell
git clone https://github.com/USD-Applied-AI/Final_Capstone_Project.git
cd Final_Capstone_Project
python -m venv .venv
.venv\Scripts\activate                     # macOS/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu126   # or `pip install torch` for CPU only
pip install -r requirements.txt

python scripts/make_demo_docs.py           # synthetic demo documents covering every pipeline path
streamlit run app/app.py                   # open http://localhost:8501 -> "Ingest & Process" -> "Process demo set"
python -m pytest -q                        # 26 automated tests (fully offline)
```

The app runs without any API key (the LLM agents fall back to deterministic heuristics). To enable the LLM agents,
copy `.env.example` to `.env`, add a `GROQ_API_KEY`, and select the provider in the **Configuration** tab.

---

## Project Intro/Objective

Pharmaceutical teams increasingly use retrieval-augmented generation (RAG) to question large clinical-trial
documents such as protocols, statistical analysis plans and consent forms. These documents are usually embedded into
a vector database **without any check that they are fit for AI use** (scanned pages, OCR errors, boilerplate, missing
sections, patient identifiers), and different teams re-embed the same files again and again.

The main purpose of this project is to build **ClinReady**, a multi-agent gateway that decides *before
vectorization* whether a clinical document is AI-ready, embeds each approved document once into a shared vector
store, routes borderline documents to a human reviewer, and makes every agent decision, LLM call and cost visible.
The potential impact is fewer hallucinated answers in regulated settings, lower duplicated processing cost, and a
shared, governed knowledge base for every team.

---

## Methods Used

- Natural Language Processing (NLP)
- Deep Learning: transformer fine-tuning (DistilBERT, TinyBioBERT, MiniLM, DistilBioBERT)
- Machine Learning: TF-IDF + logistic regression baseline, hyperparameter optimization
- Weak supervision (programmatically generated labels)
- Large Language Models: LLM-as-a-judge, schema-constrained metadata extraction
- Agentic AI / multi-agent orchestration
- Retrieval-Augmented Generation (RAG) and RAGAS-style evaluation
- Data quality assessment, data cleaning and deduplication (MinHash)
- Data visualization and dashboards
- Ethics for AI: PHI/PII detection, human-in-the-loop review

---

## Technologies

- Python 3.12
- PyTorch, Hugging Face Transformers, scikit-learn
- LangGraph (agent orchestration)
- ChromaDB (vector database), sentence-transformers all-MiniLM-L6-v2 embeddings
- Groq API / Ollama / any OpenAI-compatible endpoint for open-source LLMs
- Streamlit and Plotly (user interface and dashboards)
- SQLite (registry, agent traces, cost ledger)
- PyMuPDF, python-docx, python-pptx (document parsing)
- Jupyter Notebooks, Matplotlib, pytest
- Google Colab (T4 GPU) for the larger model runs

---

## Project Description

### Pipeline

![ClinReady agent graph](report/figures/fig_method_1_pipeline.png)

A LangGraph orchestrator runs nine agents: a **registry** agent (file fingerprint), an **ingestion** agent (parsing
and cleaning of PDF/DOCX/PPTX/TXT), a **near-duplicate** agent (MinHash), a **metadata extraction** agent (LLM with
evidence quotes), and three independent readiness judges:

1. **Classic DQ:** nine rule-based dimensions (completeness, validity, accuracy, consistency, uniqueness, timeliness,
   readability, structure, privacy).
2. **Context DQ:** an LLM-as-a-judge plus section coverage against ICH guidance.
3. **Neural DQ:** a fine-tuned transformer that classifies each chunk.

A **scoring** agent combines the three into an AI-Readiness Score (0–100) with hard rules and decides *approve*,
*remediate* (human review) or *reject*. A **vectorization** agent embeds approved documents once into ChromaDB.

### Dataset

- **Source:** [ClinicalTrials.gov API v2](https://clinicaltrials.gov/data-api/api), whose documents are public under
  the 2017 Final Rule. In a live system, documents would come from a sponsor's eTMF or document-management system.
- **Size:** 46 documents from 31 trials. 4 are image-only scans, leaving 42 usable documents (22 protocols,
  6 statistical analysis plans and 14 consent forms) totalling 1,627 pages and about 496,000 words.
- **Ground truth:** each trial's structured registry record (sponsor, phase, conditions, interventions, endpoints,
  enrollment).
- **Training data:** 3,774 labelled text chunks created by weak supervision. Each clean chunk is paired with a copy
  carrying one defect (OCR noise, shuffled sentences, patient identifiers or fragment). Splits are made by document:
  32 documents for training, 6 for validation and 8 for test.

**Data dictionary**

| Level | Variable | Description |
|---|---|---|
| Document | doc_type | protocol, statistical analysis plan (SAP) or informed consent form (ICF) |
| Document | pages, words | document length after cleaning |
| Document | headings per 1,000 words | structural density |
| Document | reading ease | Flesch reading ease of the text |
| Document | garbled-token ratio | share of tokens that look like OCR or encoding damage |
| Document | function-word ratio | share of common words such as "the" or "of" (low = fragmented text) |
| Document | repeated paragraphs | share of duplicated paragraphs |
| Document | PHI / contact matches | patient identifiers (high risk) and contact details (low risk) |
| Registry | nct_id, sponsor, phase | trial identifier, lead sponsor, trial phase |
| Registry | conditions, interventions | diseases studied and treatments tested |
| Registry | primary / secondary endpoints | outcome measures |
| Registry | target_enrollment, document_date | planned participants and document date |
| Chunk | text | about 1,000 characters of document text |
| Chunk | label | clean, ocr_noise, shuffled, phi or fragment |

### Questions and hypotheses

1. Can the gateway separate AI-ready from degraded documents, and does a fine-tuned transformer beat rule-based and
   bag-of-words baselines at recognising defective text?
2. Does a RAG assistant built on the *gated* corpus retrieve better context than one built on an *ungated* corpus?
3. Does the registry prevent redundant vectorization of documents already processed?

### Analysis, visualization and modeling

- Cleaning removed 3,465 running header/footer lines, 506 page numbers and 183 broken words; the median document
  lost 16% of its characters as boilerplate.
- 11 fine-tuning configurations (5 backbones × learning rates × sequence length) were trained, and the final model
  was selected on validation macro-F1. **DistilBERT** won (validation 0.760, test **0.777**), with the 5× smaller
  TinyBioBERT at 0.758.

![Per-class F1](report/figures/fig_res_2_per_class.png)

| Result (held-out data) | Value |
|---|---|
| Chunk classifier macro-F1: rules / TF-IDF / DistilBERT | 0.646 / 0.543 / **0.777** |
| Readiness gate precision / recall (with neural agent) | **0.80 / 0.75** (recall 0.69 without it) |
| Degraded documents kept out of the vector store | 12 of 16 |
| RAG context precision: gated vs ungated | **0.29** vs 0.24 (pilot, 35 questions) |
| Throughput | ~4 s per document (T4), 2.4 ms per chunk classification |

### Roadblocks and challenges

- **A length shortcut in the training data.** EDA showed fragment chunks were 40% shorter than clean ones, so models
  could learn length instead of content. Corruptions were made length-preserving.
- **Limited compute.** The laptop GPU (2 GB) could only train compact models, so the larger backbones were trained
  on a Colab T4 with identical code and data.
- **Defects that are hard to see.** Shuffled sentences (F1 0.09) and missing or truncated sections are nearly
  invisible at chunk level; they need document-level judges.
- **Format conversion breaks duplicate detection.** Converting a PDF to PPTX/TXT changes the text enough that only
  2 of 7 converted copies were recognised as duplicates; text normalisation before hashing is the next step.

---

## Repository structure and required project elements

| Required element | Notebook (narrative + results; PDF in `notebooks/pdf/`) | Implementation |
|---|---|---|
| Data Cleaning | [01_data_collection_and_cleaning](notebooks/01_data_collection_and_cleaning.ipynb) | `scripts/fetch_ctgov.py`, `clinready/cleaning.py`, `clinready/parsing.py` |
| Exploratory Data Analysis | [02_exploratory_data_analysis](notebooks/02_exploratory_data_analysis.ipynb) | `clinready/textutil.py`, `clinready/training/dataset.py` |
| Model/Pipeline Design and Building | [03_pipeline_design_and_build](notebooks/03_pipeline_design_and_build.ipynb) | `clinready/orchestrator.py`, `clinready/agents/` |
| Model Training | [04_model_training](notebooks/04_model_training.ipynb) | `clinready/training/train.py` |
| Model Optimization | [05_model_optimization](notebooks/05_model_optimization.ipynb) | `clinready/training/optimize.py`, `notebooks/colab_model_sweep.ipynb` |
| Model/Pipeline Analysis and Discussion | [06_evaluation_and_analysis](notebooks/06_evaluation_and_analysis.ipynb) | `scripts/evaluate_gate.py`, `scripts/evaluate_rag.py` |

```
README.md / setup.md / LICENSE      project overview, setup guide, MIT licence
requirements.txt                    Python dependencies (install torch first, see setup.md)
.env.example                        template for API keys (.env itself is git-ignored)
.streamlit/config.toml              UI theme and upload limit

app/                                Streamlit user interface
  app.py                            entry point; page navigation and sidebar provider status
  common.py                         shared helpers: cached store, palette, chart styling, gauge, neural panel
  views/overview.py                 KPIs, pipeline diagram, readiness histogram, recent activity
  views/ingest.py                   upload + live per-agent progress + result cards
  views/trace.py                    agent trace explorer (graph path, timeline, step details, LLM calls, config)
  views/registry.py                 document registry, human review queue, document detail, re-run / delete
  views/chat.py                     RAG assistant with retrieval filters and cited sources
  views/quality.py                  portfolio data-quality dashboard
  views/costs.py                    agent cost / latency / token monitoring, savings, projections
  views/settings.py                 configuration editor, agent catalogue with prompts, admin reset

clinready/                          core Python package
  config.py                         load/save settings and schema; API-key lookup from the environment
  db.py                             SQLite store: documents, runs, agent steps, LLM call ledger, savings
  llm.py                            provider-agnostic LLM client (Groq/Ollama/OpenAI-compatible) with cost metering
  prompts.py                        prompt templates of all LLM agents
  parsing.py                        PDF / DOCX / PPTX / TXT parsers, heading detection, section splitting
  cleaning.py                       data cleaning: running headers/footers, page numbers, hyphenation, whitespace
  textutil.py                       hashing, MinHash, text-integrity signals, PHI patterns, dates, chunking
  vectorstore.py                    ChromaDB wrapper (ONNX / GPU sentence-transformers / hashing embedder)
  orchestrator.py                   LangGraph state machine wiring the agents; human approval; deletion
  rag.py                            RAG agent: query planning, filtered retrieval, hybrid re-ranking, cited answers
  agents/                           registry, ingestion, extraction, classic_dq, context_dq, neural_dq,
                                    scoring, vectorization agents (+ base.py: shared types and agent catalogue)
  eval/degrade.py                   controlled document degradations for the labelled evaluation sets
  training/dataset.py               weakly supervised chunk dataset (5 classes), split by document
  training/train.py                 TF-IDF+LR baseline and transformer fine-tuning loop (fp16, warm-up, early stopping)
  training/optimize.py              backbone / learning-rate / length sweep, best-model selection, rule comparator
  training/model.py                 cached inference wrapper used by the Neural DQ agent

config/settings.yaml                all tunables: provider, models, weights, thresholds, pricing, paths
config/clinical_schema.yaml         metadata schema and expected sections per document type (ICH E3/E6, 21 CFR 50.25)

scripts/
  fetch_ctgov.py                    download protocols/SAPs/ICFs + registry ground truth (ClinicalTrials.gov API v2)
  build_eval_set.py                 labelled document-level evaluation set (clean, converted, degraded, duplicates)
  evaluate_gate.py                  readiness-gate precision/recall, duplicate detection, metadata accuracy, cost
  evaluate_rag.py                   gated vs ungated knowledge base, RAGAS-style metrics
  make_demo_docs.py                 synthetic demo documents (fictional trial) for every pipeline path
  build_notebooks.py                generates the submission and Colab notebooks
  run_notebooks.py                  executes the notebooks and exports them to PDF
  make_colab_bundle.py              packages code + training data for the Colab sweep
  make_colab_eval_bundle.py         packages code + test documents for the Colab evaluation

notebooks/                          01–06 submission notebooks, pdf/ exports, two Colab notebooks
models/                             per-run results.json + selected model config/tokenizer (weights git-ignored)
report/                             report/presentation generation: content.py, build_report.py, build_all.py,
                                    make_*_figures.py, make_pm_plan.py, build_deck.js, figures/
tests/                              pytest suite: conftest.py, test_units.py, test_pipeline.py, test_neural.py
data/                               generated at runtime (git-ignored); data/samples/ holds the synthetic demo files
```

Model weights (up to 268 MB) exceed GitHub's file limit and are not committed. Notebooks 04–05 (or
`notebooks/colab_model_sweep.ipynb`) recreate them; see [setup.md](setup.md).

---

## License

This project is released under the [MIT License](LICENSE). ClinicalTrials.gov documents are public records provided
by the U.S. National Library of Medicine; the demo documents in `data/samples/` are synthetic and fictional.

---

## Acknowledgments

Thanks to the AAI-590 instructor and the faculty of the University of San Diego M.S. Applied Artificial Intelligence
program for their guidance and feedback throughout the course, and to the U.S. National Library of Medicine for
making ClinicalTrials.gov data openly available.
