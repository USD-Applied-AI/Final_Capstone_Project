# Setup guide

Step-by-step instructions to install, run and reproduce ClinReady.

## 1. Requirements

- Python 3.12 (3.10+ should work)
- Git
- About 3 GB of disk space (PyTorch, models, vector store)
- Optional: an NVIDIA GPU with CUDA for training (inference also runs on CPU)
- Optional: a Groq API key (free tier) or a local [Ollama](https://ollama.com) install for the LLM agents
- Optional, Windows only: Microsoft Edge (preinstalled) for exporting notebooks to PDF, and Microsoft Word for
  exporting the report to PDF

## 2. Install

```powershell
git clone https://github.com/USD-Applied-AI/Final_Capstone_Project.git
cd Final_Capstone_Project
python -m venv .venv
.venv\Scripts\activate                 # macOS/Linux: source .venv/bin/activate

# PyTorch first: GPU build (CUDA 12.6) or CPU build
pip install torch --index-url https://download.pytorch.org/whl/cu126
# pip install torch

pip install -r requirements.txt
python -m ipykernel install --user --name clinready --display-name "ClinReady (.venv)"
```

Check the installation:

```powershell
python -m pytest -q          # expected: 26 passed
```

## 3. Run the application

```powershell
python scripts/make_demo_docs.py     # writes 8 synthetic documents to data/samples/
streamlit run app/app.py             # http://localhost:8501
```

In the browser, open **Ingest & Process** and click **Process demo set**. Then explore the Agent Trace Explorer, the
Document Registry & Review page, the RAG Assistant, and the Data Quality and Agent Cost Monitoring dashboards.

The first run downloads the all-MiniLM-L6-v2 embedding model (about 80 MB).

## 4. Enable the LLM agents (optional)

1. Copy `.env.example` to `.env` and set `GROQ_API_KEY=...`. The `.env` file is git-ignored; never commit keys.
2. In the app, open **Configuration & Agents**, set the provider to `groq` (or `ollama` / `openai_compatible`), pick a
   model per agent, click **Test LLM connection**, then **Save**.

Without a key, every LLM agent uses its deterministic fallback, so the full pipeline still runs.

## 5. Reproduce the data, model and results

Run the notebooks in order (each one is also exported to PDF in `notebooks/pdf/`):

```powershell
python scripts/run_notebooks.py      # executes notebooks 01-06 and exports PDFs
```

Or run the individual steps:

```powershell
python scripts/fetch_ctgov.py --n 40 --max-mb 6                  # documents + registry ground truth
python -m clinready.training.dataset                             # weakly supervised training data
python -m clinready.training.train baseline                      # TF-IDF + logistic regression
python -m clinready.training.optimize --backbones nlpie/tiny-biobert --lrs 5e-5 1e-4   # small-GPU sweep
python scripts/build_eval_set.py --split-file data/training/dataset_summary.json --split test --out data/eval/test_docs
python scripts/evaluate_gate.py --set data/eval/test_docs --name gate_offline_with_neural
python scripts/evaluate_gate.py --set data/eval/test_docs --name gate_offline_no_neural --no-neural
python scripts/evaluate_rag.py  --set data/eval/test_docs --name rag_test_docs
```

### Training the larger backbones on Google Colab

GPUs with less than about 4 GB of memory cannot train the 66M-parameter backbones efficiently.

1. Run `python scripts/make_colab_bundle.py` to create `dist/clinready_colab_bundle.zip`.
2. Open `notebooks/colab_model_sweep.ipynb` in Colab and select *Runtime → Change runtime type → T4 GPU*.
3. Run all and upload the bundle when prompted. The sweep is time-boxed to about 12 minutes.
4. Extract the downloaded `colab_results.zip` into the project root. Every run's `results.json` and the selected
   model's weights land in `models/`.

The held-out evaluation can also run on Colab: use `scripts/make_colab_eval_bundle.py` with
`notebooks/colab_evaluation.ipynb`.

## 6. Rebuild the report and presentation (optional)

```powershell
python report/make_data_figures.py
python report/make_results_figures.py
python report/build_all.py           # weekly drafts + full report (.docx, and .pdf via Word)
node report/build_deck.js Presentation/deck.pptx   # needs: npm install pptxgenjs react react-dom react-icons sharp
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `torch.cuda.is_available()` is False | Install the CUDA build of PyTorch (step 2), or train on Colab |
| Training is extremely slow on a small GPU | The model does not fit in GPU memory; use TinyBioBERT locally or Colab for larger models |
| A notebook uses the wrong Python | Select the kernel **ClinReady (.venv)** (registered in step 2) |
| "API key missing" in the trace | Add the key to `.env` or switch the provider back to `offline` |
| Changing the embedding model breaks search | Configuration → Admin → reset data, then re-process the documents |
