"""Report text (all sections) and bibliography for the ClinReady capstone report.

Blocks: ("p", text) paragraph · ("h2", text) sub-heading · ("fig", file, "Figure n.m", caption)
        ("table", "Table n.m", caption, header, rows, col_widths_in)
Citations inside text are plain APA strings; each section lists the reference keys it cites so the Works Cited
contains exactly the sources used by the included sections.
"""
from __future__ import annotations

import json
from pathlib import Path

FIG = Path(__file__).resolve().parent / "figures"
STATS = json.loads((FIG / "data_stats.json").read_text(encoding="utf-8")) if (FIG / "data_stats.json").exists() else {}

TITLE = "ClinReady"
SUBTITLE = "An Agentic AI-Readiness Gateway for Retrieval-Augmented Generation over Clinical Trial Documents"
AUTHOR = "Gaurav Kulkarni"
KEYWORDS = ("Agentic AI, Multi-Agent Systems, Large Language Models, Retrieval-Augmented Generation, Data Quality, "
            "AI Readiness, Transformer Fine-Tuning, Clinical Trials, Vector Databases")

ABSTRACT = [
    ("p", "Clinical trial documents such as protocols, statistical analysis plans, and informed consent forms are "
          "increasingly indexed for retrieval-augmented generation (RAG), yet they are typically vectorized without "
          "any assessment of whether they are fit for AI use, and the same documents are often embedded repeatedly by "
          "different teams. This project presents ClinReady, an agentic AI-readiness gateway evaluated on protocols, "
          "statistical analysis plans, and consent forms published on ClinicalTrials.gov, together with controlled "
          "degraded variants that serve as labeled examples of documents that are not AI-ready."),
    ("p", "ClinReady coordinates specialized agents through a LangGraph orchestrator. Registry and near-duplicate "
          "agents prevent redundant processing, an ingestion agent parses and cleans PDF, Word, PowerPoint, and text "
          "files, and an extraction agent uses an open-source large language model to capture business metadata. "
          "Readiness is then assessed by three independent signals: classical data-quality dimensions, an "
          "LLM-as-a-judge assessment of contextual quality, and a compact biomedical transformer fine-tuned to "
          "classify text chunks as clean or affected by OCR noise, sentence shuffling, patient identifiers, or "
          "fragmentation. A scoring agent combines these into an AI-Readiness Score that determines whether a "
          "document is embedded into a shared vector database. [Results to be added: classifier performance, gate "
          "precision and recall, and gated versus ungated RAG quality.]"),
]

# ============================================================================================ 1 INTRODUCTION
INTRO = [
    ("p", "Clinical trial documentation is one of the largest and most valuable bodies of unstructured knowledge in the "
          "life sciences industry. A single study produces a protocol, a statistical analysis plan (SAP), informed "
          "consent forms (ICFs), investigator brochures, and a clinical study report, each often running to hundreds "
          "of pages, and protocols have grown steadily more complex over the past two decades (Getz & Campo, 2017). "
          "Sponsors and contract research organizations increasingly want to make this knowledge accessible through "
          "large language models (LLMs) using retrieval-augmented generation (RAG), in which documents are split into "
          "chunks, converted into vector embeddings, and retrieved at query time to ground the model’s answers "
          "(Lewis et al., 2020)."),
    ("p", "In practice, two problems undermine this goal. First, there is no systematic way to determine whether a "
          "document is “AI-ready” before it is vectorized. Clinical documents arrive in heterogeneous formats (native "
          "and scanned PDF, Word, PowerPoint, and plain text) and frequently contain optical character recognition "
          "errors, running headers and footers, broken tables, missing or out-of-order sections, outdated versions, "
          "inconsistent metadata, and occasionally personally identifiable health information. These defects pass "
          "silently into the vector store and later surface as incomplete or hallucinated answers. Second, different "
          "functions such as clinical operations, regulatory affairs, biostatistics, and pharmacovigilance often "
          "ingest and embed the same documents independently, which duplicates processing cost, produces "
          "inconsistent versions across teams, and leaves no shared view of data quality."),
    ("p", "This project addresses the question of whether a multi-agent, AI-driven pipeline can reliably assess the AI "
          "readiness of clinical trial documents before vectorization, and whether gating ingestion on that "
          "assessment produces a higher-quality, reusable knowledge base than ungated ingestion. The problem matters "
          "because poor input data is now recognized as a leading reason why enterprise AI initiatives fail; Gartner "
          "(2025) predicts that organizations will abandon 60% of AI projects that are not supported by AI-ready data. "
          "In a domain governed by Good Clinical Practice, where data integrity and traceability are explicit "
          "expectations (International Council for Harmonisation [ICH], 2025), an answer grounded in a corrupted or "
          "outdated document is not merely inconvenient but a compliance and patient-safety risk. A shared, "
          "quality-gated vector repository also has a direct operational benefit: each document is processed once "
          "and reused by every downstream team."),
    ("p", "The system has two groups of end users. Data and AI platform teams, including data stewards and governance "
          "leads, operate the gateway, review readiness reports, and decide how to handle borderline documents. "
          "Downstream consumers, namely clinical operations staff, regulatory writers, biostatisticians, and data "
          "scientists, query the shared knowledge base through a conversational RAG assistant or reuse the stored "
          "embeddings and metadata in their own applications."),
    ("p", "The project uses publicly available documents from ClinicalTrials.gov, maintained by the U.S. National "
          "Library of Medicine. Under the 2017 Final Rule, sponsors of applicable trials must upload the full protocol "
          "and SAP alongside results (Clinical Trials Registration and Results Information Submission, 2016), so the "
          "registry hosts thousands of real protocols, SAPs, and ICFs. The registry’s structured records, retrieved "
          "through the ClinicalTrials.gov API (National Library of Medicine, 2025), provide ground truth for metadata "
          "such as sponsor, phase, conditions, interventions, endpoints, and planned enrollment. To exercise the full "
          "range of formats and quality issues, documents are converted to Word, PowerPoint, and text formats, and "
          "controlled degraded variants are generated by simulating scanning noise, removing sections, truncating, "
          "shuffling, and injecting synthetic patient identifiers. In a live deployment, documents would instead flow "
          "from a sponsor’s electronic trial master file or regulatory document-management system and be processed "
          "automatically on upload."),
    ("p", "The final product, ClinReady, is an agentic document gateway with a web interface. An orchestrator agent "
          "coordinates registry and near-duplicate agents that reuse documents already processed, an ingestion agent "
          "that parses and cleans any supported format, and an extraction agent that uses an open-source LLM to "
          "capture business metadata against a clinical schema. Readiness is assessed by three independent signals: "
          "classical data-quality dimensions (Wang & Strong, 1996), an LLM-as-a-judge assessment of contextual "
          "quality and expected section coverage (ICH, 1995), and a transformer model fine-tuned in this project to "
          "recognize text chunks that would harm retrieval. A scoring agent combines the signals into an "
          "AI-Readiness Score and decides whether to approve, remediate, or reject the document, escalating borderline "
          "cases to a human reviewer. Approved documents are embedded once into a shared vector database exposed "
          "through a RAG assistant, a data-quality dashboard, and an agent cost-monitoring dashboard. Open-source "
          "models served through the Groq inference platform are compared empirically before the final model for "
          "each agent is chosen."),
    ("p", "The central hypothesis is that gating ingestion on the AI-Readiness Score improves downstream RAG "
          "performance. Specifically, it is expected that (1) the gate will separate ready from degraded documents "
          "with high precision and recall, and the fine-tuned classifier will outperform rule-based and bag-of-words "
          "baselines at recognizing defective text; (2) a RAG assistant built on the gated corpus will achieve higher "
          "faithfulness, answer relevance, and context precision, as measured with RAGAS-style metrics (Es et al., "
          "2024), than an identical assistant built on an ungated corpus; and (3) the registry will eliminate "
          "redundant vectorization of documents already in the repository."),
]
INTRO_CITES = ["getz", "lewis", "gartner", "ich_e6", "cfr", "nlm_api", "wang_strong", "ich_e3", "es_ragas"]

# ============================================================================================ 2 DATA SUMMARY
S = STATS
_dt = S.get("doc_types", {})
_cl = S.get("cleaning", {})
_tr = S.get("training", {}).get("examples", {})
_tot = {k: sum(v.values()) for k, v in _tr.items()}
DATA = [
    ("p", f"The corpus consists of {S.get('docs_downloaded', 46)} documents from {S.get('trials', 31)} clinical trials, "
          "downloaded through the ClinicalTrials.gov API version 2 by selecting studies with uploaded protocol, SAP, "
          "or consent documents (National Library of Medicine, 2025). Each document is paired with the trial’s "
          f"structured registry record. {S.get('docs_unusable', 4)} documents were image-only scans without a text "
          f"layer and were excluded from analysis, leaving {S.get('docs_kept', 42)} documents "
          f"({_dt.get('protocol', 22)} protocols, including combined protocol-and-SAP files, {_dt.get('sap', 6)} SAPs, and "
          f"{_dt.get('icf', 14)} consent forms) with {S.get('pages', {}).get('total', 1627):,} pages and roughly "
          f"{round(S.get('words', {}).get('total', 495892) / 1000):,} thousand words. The data are used at three "
          "levels, summarized in Table 2.1: document-level quality signals computed by the pipeline, registry "
          "metadata that serves as ground truth for the extraction agent, and labeled text chunks used to train the "
          "neural readiness classifier."),
    ("table", "Table 2.1", "Variables used in the project, grouped by level.",
     ["Level", "Variables (plain language)"],
     [["Document", "document type; page and word count; section headings per 1,000 words; reading ease; share of "
                   "garbled tokens; share of common function words; share of repeated paragraphs; number of contact "
                   "details and patient-identifier patterns"],
      ["Registry (ground truth)", "trial identifier; sponsor; phase; conditions; interventions; primary and secondary "
                                  "endpoints; planned enrollment; document date"],
      ["Chunk (training)", "about 1,000 characters of document text; one of five labels: clean, OCR noise, shuffled "
                           "sentences, patient identifiers (PHI), fragment"]],
     [1.0, 2.25]),
    ("p", "Several data issues were found. The most pervasive was running boilerplate: sponsor names, protocol numbers, "
          "confidentiality notices, and page numbers repeated on every page. A cleaning step removes lines that recur "
          f"on at least 40% of pages, page-number lines, and hyphenated line breaks; across the corpus it removed "
          f"{_cl.get('total_boilerplate_lines', 3465):,} header or footer lines (median {int(_cl.get('median_boilerplate_lines', 33))} "
          f"per document, maximum {_cl.get('max_boilerplate_lines', 562)}), {_cl.get('total_page_numbers', 506)} page "
          f"numbers, and {_cl.get('total_hyphen_fixes', 183)} broken words, reducing the median document by "
          f"{_cl.get('median_pct_removed', 15.9):.0f}% of its characters. Left in place, this text would appear in "
          "almost every chunk and dominate the embeddings. Scanned documents were excluded from training and are "
          "detected and rejected by the pipeline; a production system would add an optical character recognition "
          "stage. Registry metadata was nearly complete: every field was present for all documents except trial phase "
          f"({S.get('gt_completeness', {}).get('phase', 0.957):.1%}), which is not applicable to some device and "
          "behavioral studies, so phase accuracy is scored only where it exists. Two documents referenced more than one "
          "trial identifier, and combined protocol-and-SAP files mix two document types; both are reported by the "
          "consistency checks rather than silently corrected. No high-risk patient identifiers were found in the "
          f"public documents, while {S.get('docs_with_contacts', 27)} of {S.get('docs_kept', 42)} contained investigator "
          "or sponsor contact details, which the privacy rule therefore treats as low risk."),
    ("fig", "fig_data_1_size.png", "Figure 2.1",
     "Document length and structural density by document type (Prot = protocol, SAP = statistical analysis plan, "
     "ICF = informed consent form)."),
    ("p", "The variables relate directly to the readiness decision. Document types differ sharply (Figure 2.1): "
          f"protocols are the longest (median {int(S.get('pages', {}).get('median', 17))} pages overall, with a long tail "
          f"to {S.get('pages', {}).get('max', 239)}), while consent forms are short and use far fewer section "
          "headings per 1,000 words. Consent forms are also the most readable (median Flesch reading ease "
          f"{S.get('reading_ease', {}).get('by_type', {}).get('icf', 44.6)} versus "
          f"{S.get('reading_ease', {}).get('by_type', {}).get('protocol', 31.3)} for protocols; Flesch, 1948), consistent "
          "with their lay audience. Fixed thresholds would therefore misjudge whole document types, so readability "
          "targets and structural expectations in the pipeline are type-specific. Naturally occurring extraction "
          f"noise is present but low (median garbled-token share {S.get('garbled_ratio', {}).get('median', 0.0118):.1%}, "
          f"maximum {S.get('garbled_ratio', {}).get('max', 0.1277):.1%}), which means real defects are too rare to train "
          "a classifier on and motivates the controlled corruptions described below."),
    ("fig", "fig_data_2_correlation.png", "Figure 2.2",
     "Spearman correlation between document-level quality signals (n = 42 documents)."),
    ("p", "Figure 2.2 shows how the document-level signals relate to each other. Page and word counts are almost "
          "perfectly correlated (ρ = 0.96), so only one size measure is needed. Heading density is negatively correlated "
          "with the share of function words (ρ = −0.57): heavily structured, list- and table-rich documents naturally "
          "contain fewer words such as “the” and “of”, so a rule that treats a low function-word share as a sign of "
          "garbled text would falsely flag well-structured documents. Longer documents also repeat more paragraphs "
          "(ρ ≈ 0.55), reflecting repeated boilerplate in long protocols. These interactions argue against simply "
          "adding up hand-written rules and in favor of a learned model that sees the text itself, while the "
          "rule-based dimensions are weighted so that correlated signals are not double-counted."),
    ("fig", "fig_data_3_training_classes.png", "Figure 2.3",
     "Labeled chunks for the readiness classifier by split and class; splits are made by document."),
    ("p", "Because real defects are rare, training labels are created by weak supervision. Each document’s cleaned text "
          "is split into sentence-aligned chunks of about 1,000 characters (the unit later embedded by the pipeline), "
          "and every clean chunk is paired with a copy carrying one realistic defect: OCR-style character noise, "
          "shuffled sentence order, inserted synthetic patient identifiers, or a fragment cut mid-word across a chunk "
          f"boundary. This yields {sum(_tot.values()):,} labeled chunks, half of them clean (Figure 2.3). Documents rather "
          f"than chunks are assigned to the training, validation, and test splits ({S.get('training', {}).get('documents', {}).get('train', 32)}, "
          f"{S.get('training', {}).get('documents', {}).get('val', 6)}, and {S.get('training', {}).get('documents', {}).get('test', 8)} "
          "documents), so no text appears in more than one split. Exploratory analysis of the first version of this "
          "data revealed a shortcut: fragment chunks were about 40% shorter than clean chunks, so a model could have "
          "learned length instead of content. All corruptions were then made length-preserving, and the class mean "
          "lengths now lie within 2% of each other (891–903 characters)."),
]
DATA_CITES = ["nlm_api", "flesch"]

# ============================================================================================ 3 LITERATURE REVIEW
LIT = [
    ("p", "Retrieval-augmented generation was introduced by Lewis et al. (2020), who combined a dense retriever with a "
          "sequence-to-sequence generator and showed that grounding generation in retrieved passages improves "
          "performance on knowledge-intensive tasks while making answers traceable to sources. Subsequent surveys "
          "describe RAG as a pipeline of indexing, retrieval, and generation, and identify the quality of the indexed "
          "corpus and of chunking as major determinants of answer quality (Gao et al., 2023). In medicine, Xiong et "
          "al. (2024) benchmarked RAG systems across several corpora and retrievers and found that RAG improved the "
          "accuracy of multiple LLMs by up to 18% relative to chain-of-thought prompting, but that results depended "
          "strongly on which corpus was indexed. Zakka et al. (2024) showed with Almanac that grounding clinical "
          "answers in curated sources improved factuality compared with unaugmented models. For evaluation, Es et al. "
          "(2024) proposed RAGAS, a reference-free framework that scores faithfulness, answer relevance, and context "
          "relevance with an LLM. These studies establish that retrieval quality depends on what is indexed, but they "
          "assume the corpus is already fit for use."),
    ("p", "Data quality has long been treated as multidimensional. Wang and Strong (1996) derived fifteen dimensions, "
          "grouped into intrinsic, contextual, representational, and accessibility categories, from a survey of data "
          "consumers, establishing that quality means fitness for a specific use. Batini et al. (2009) compared "
          "assessment methodologies and showed that dimensions such as completeness, accuracy, consistency, and "
          "timeliness are measured in practice through rules over structured data. More recent data-centric AI work "
          "argues that data validation and cleaning, rather than model changes, often determine the success of deep "
          "learning systems (Whang et al., 2023). Commercial data-quality and catalog tools follow the rule-based "
          "tradition and target tables, while document-processing tools such as Docling convert PDFs and office files "
          "into structured text with layout, table, and reading-order recovery (Auer et al., 2024). Neither category "
          "certifies whether a document’s content is fit to be embedded for retrieval."),
    ("p", "The closest analogue to an AI-readiness gate comes from the construction of LLM pre-training corpora. CCNet "
          "filtered web text using the perplexity of a language model trained on high-quality data (Wenzek et al., "
          "2020), and the FineWeb-Edu corpus was built by training a small classifier on quality annotations "
          "produced by a large LLM and using it to filter billions of documents (Penedo et al., 2024), demonstrating "
          "that compact learned classifiers can transfer an expensive judge’s notion of quality to scale. Lee et al. "
          "(2022) showed that removing near-duplicate text identified with MinHash, a locality-sensitive hashing "
          "scheme for estimating document resemblance (Broder, 1997), reduces memorization and lets models reach "
          "equal or better quality with less training. Extraction errors matter as well: van Strien et al. (2020) "
          "measured how OCR noise degrades a range of downstream NLP tasks, with the size of the effect depending on "
          "the task. Weak supervision offers a way to obtain labels for such defects without manual annotation; "
          "Ratner et al. (2017) showed with Snorkel that programmatically generated, noisy labels can train models "
          "competitive with hand-labeled data."),
    ("p", "LLMs are increasingly used as evaluators. Zheng et al. (2023) found that strong LLM judges agree with human "
          "preferences more than 80% of the time, comparable to agreement between humans, while documenting position, "
          "verbosity, and self-enhancement biases that motivate structured rubrics and low-temperature, "
          "schema-constrained outputs. Agentic systems build on this by decomposing tasks among specialized "
          "components: ReAct interleaves reasoning with tool calls (Yao et al., 2023), and AutoGen composes multiple "
          "conversing agents with distinct roles (Wu et al., 2023). Graph-based orchestration frameworks such as "
          "LangGraph make such workflows explicit as state machines with conditional routing, which suits auditable "
          "pipelines in regulated settings."),
    ("p", "The neural component of this project builds on transformer encoders (Vaswani et al., 2017). BERT introduced "
          "bidirectional pre-training followed by task-specific fine-tuning of a small classification head (Devlin "
          "et al., 2019). Knowledge distillation produced smaller models: DistilBERT retains about 97% of BERT’s "
          "language-understanding performance while being 40% smaller and 60% faster (Sanh et al., 2019), and MiniLM "
          "distills the self-attention behavior of the teacher into a compact student (Wang et al., 2020). Domain "
          "pre-training matters for biomedical text: BioBERT improved biomedical named-entity recognition, relation "
          "extraction, and question answering over general BERT (Lee et al., 2020), PubMedBERT showed further gains "
          "from pre-training on biomedical text from scratch (Gu et al., 2021), and Rohanian et al. (2023) showed "
          "that compact distilled biomedical models such as TinyBioBERT and DistilBioBERT remain competitive with "
          "their larger teachers at a fraction of the cost, which is attractive when every chunk of every document "
          "must be scored."),
    ("p", "Clinical-trial applications of LLMs are emerging. TrialGPT used LLMs to match patients to trials from "
          "eligibility criteria (Jin et al., 2024), relying on registry text being complete and correct. Document "
          "quality is also a known problem in this domain: Paasche-Orlow et al. (2003) found that consent forms "
          "routinely exceed institutions’ own readability standards, and regulators require structured content for "
          "protocols and study reports (ICH, 1995, 2025). Taken together, prior work provides the building blocks "
          "(rule-based quality dimensions, LLM judges, learned quality classifiers, deduplication, and RAG evaluation) "
          "but no published system combines them into a pre-vectorization readiness gate for clinical documents; "
          "this gap motivates ClinReady."),
]
LIT_CITES = ["lewis", "gao_survey", "xiong_medrag", "zakka_almanac", "es_ragas", "wang_strong", "batini", "whang",
             "auer_docling", "wenzek_ccnet", "penedo_fineweb", "lee_dedup", "broder", "vanstrien", "ratner_snorkel",
             "zheng_judge", "yao_react", "wu_autogen", "vaswani", "devlin", "sanh_distilbert", "wang_minilm",
             "lee_biobert", "gu_pubmedbert", "rohanian", "jin_trialgpt", "paasche", "ich_e3", "ich_e6"]

# ============================================================================================ 4 METHODOLOGY
METHODS = [
    ("p", "ClinReady is implemented as a multi-agent pipeline orchestrated with LangGraph (LangChain, 2025) as a state "
          "machine (Figure 4.1). Each agent reads a shared state, adds its result, and writes a trace record, and every "
          "LLM or model call is logged with its tokens, latency, and cost, which feeds the trace explorer and the cost "
          "dashboard of the Streamlit interface. Conditional edges let duplicates bypass assessment and send only "
          "approved documents to vectorization."),
    ("fig", "fig_method_1_pipeline.png", "Figure 4.1",
     "ClinReady agent graph. Dashed arrows are conditional routes; colours indicate deterministic agents, LLM "
     "agents, and the trained model."),
    ("p", "The registry agent compares a SHA-256 fingerprint of the uploaded file with the shared registry. The ingestion "
          "agent parses PDFs with PyMuPDF and Word, PowerPoint, and text files with format-specific parsers, applies the "
          "cleaning step described in Section 2, detects headings, and splits the text into sections. The "
          "near-duplicate agent computes a 128-permutation MinHash signature over five-word shingles (Broder, 1997); a "
          "Jaccard estimate of at least 0.95 to an already vectorized document reuses its vectors, unless the new "
          "content contains high-risk identifiers, and an estimate between 0.75 and 0.95 marks a possible new version. "
          "The extraction agent combines regular-expression pre-extraction with an LLM prompted to return a JSON "
          "object of fourteen schema fields, each with a verbatim evidence quote; values not supported by the text "
          "must be returned as null. LLM agents use open-source models served through Groq at temperature 0 with "
          "JSON output (Llama 3.3 70B for extraction and judging, Llama 3.1 8B for remediation advice in the default "
          "configuration), and every LLM agent falls back to a deterministic heuristic if a call fails."),
    ("p", "Readiness is scored by three independent agents. The classic data-quality agent computes nine rule-based "
          "dimensions on a 0–100 scale, following Wang and Strong (1996): completeness, validity, accuracy (text "
          "integrity and lexical grounding of extracted values), consistency, uniqueness, timeliness, readability "
          "with document-type-specific targets, structure (heading density, table-of-contents coverage, section-number "
          "order, and line structure), and privacy (pattern-based detection of identifiers such as Social Security "
          "and medical record numbers). The context agent asks an LLM judge to score semantic coherence, metadata "
          "faithfulness, chunk self-containedness, terminology consistency, and clarity from 0 to 10 using a fixed "
          "rubric, given an excerpt, the extracted metadata, and sample chunks, and combines these with a "
          "deterministic coverage score of the sections expected for the document type (ICH, 1995, 2025). The neural "
          "agent scores up to 48 sampled chunks with the fine-tuned classifier and reports the mean probability of "
          "the clean class. The scoring agent computes a weighted average (0.35 classic, 0.35 context, 0.30 neural), "
          "approves documents scoring at least 75, sends those between 55 and 75 to a human review queue, and rejects "
          "the rest. Hard rules override the score: documents with fewer than 2,000 characters are rejected, and "
          "documents with high-risk identifiers, text integrity below 50, or more than half of their chunks flagged "
          "by the classifier are never auto-approved. Approved documents are split into section-aware chunks of 1,200 "
          "characters with 150 characters of overlap, prefixed with a short header naming the document type, trial, "
          "and section, embedded with the all-MiniLM-L6-v2 sentence-embedding model (Reimers & Gurevych, 2019), and "
          "stored with their metadata in a Chroma vector database. The RAG assistant retrieves candidates by cosine "
          "similarity and re-ranks them by combining vector similarity (weight 0.6) with keyword and section-title "
          "overlap (0.4)."),
    ("p", "The trained component is a sequence classifier that assigns each chunk to one of five classes (clean, OCR "
          "noise, shuffled, PHI, fragment), using the weakly supervised data of Section 2 with document-level splits of "
          "32, 6, and 8 documents for training, validation, and testing. Two families are compared. The baseline is a "
          "multinomial logistic regression (C = 4, balanced class weights) over TF-IDF features of word unigrams and "
          "bigrams and character 2–5-grams with sublinear term frequency (Pedregosa et al., 2011). The neural models "
          "are pre-trained transformer encoders fine-tuned end to end with the Hugging Face Transformers library and "
          "PyTorch (Wolf et al., 2020; Paszke et al., 2019): each encoder produces a contextual representation of the "
          "first token, which passes through the model’s pooling layer, dropout, and a linear layer with five outputs. "
          "Table 4.1 lists the five backbones, which contrast biomedical with general-domain pre-training across "
          "sizes from 14 to 66 million parameters, all small enough to score every chunk of every document."),
    ("table", "Table 4.1", "Transformer backbones fine-tuned (all use GELU activations and 12 attention heads).",
     ["Backbone", "Layers", "Hidden", "Params", "Pre-training"],
     [["TinyBioBERT", "4", "312", "14 M", "biomedical, distilled"],
      ["MiniLM-L6-H384", "6", "384", "23 M", "general, distilled"],
      ["MiniLM-L12-H384", "12", "384", "33 M", "general, distilled"],
      ["DistilBERT", "6", "768", "66 M", "general, distilled"],
      ["DistilBioBERT", "6", "768", "65 M", "biomedical, distilled"]],
     [1.15, 0.45, 0.5, 0.5, 0.65]),
    ("p", "All transformers are trained with cross-entropy loss and the AdamW optimizer (Loshchilov & Hutter, 2019) with "
          "weight decay 0.01 (not applied to biases and layer-normalization weights), a linear learning-rate warm-up "
          "over the first 10% of steps followed by linear decay, gradient clipping at 1.0, and mixed-precision "
          "(16-bit) arithmetic (Micikevicius et al., 2018). Inputs are truncated to 256 tokens (128 tokens for "
          "MiniLM-L6 and for one ablation), the batch size is 16, and training runs for at most three epochs with early stopping "
          "when validation macro-F1 does not improve; the checkpoint with the best validation macro-F1 is kept. Macro-F1 is the primary metric "
          "because it weights the four defect classes equally with the clean class; accuracy, per-class F1, and a "
          "binary not-ready F1 (any defect versus clean) are also reported. TinyBioBERT and MiniLM-L6 were trained "
          "on an NVIDIA MX450 laptop GPU with 2 GB of memory; the three larger backbones exceed that memory and were "
          "trained with identical code, data, and seeds on an NVIDIA T4 GPU in Google Colab."),
    ("p", "Model optimization explores the backbone (Table 4.1), the learning rate (3×10⁻⁵ and 5×10⁻⁵ for the "
          "larger backbones; 5×10⁻⁵ and 1×10⁻⁴ for the two compact models, which typically tolerate higher rates), "
          "and the maximum sequence length (128 versus 256 tokens for TinyBioBERT), for eleven configurations in "
          "total. The final model is selected solely on "
          "validation macro-F1 and installed as the pipeline’s neural agent; the test split is used only for "
          "reporting. The pipeline as a whole is then evaluated on documents from the classifier’s test split only: "
          "each source document contributes a clean copy, a format-converted copy, degraded variants, and "
          "occasionally an exact copy, and the gate is scored by precision, recall, and F1 for detecting not-ready "
          "documents and by its duplicate detection rate. Retrieval quality is compared between a gated and an "
          "ungated knowledge base built from the same files, using registry-derived questions and RAGAS-style "
          "context precision, context recall, answer correctness, and faithfulness (Es et al., 2024)."),
]
METHODS_CITES = ["langgraph", "broder", "wang_strong", "ich_e3", "ich_e6", "reimers_sbert", "pedregosa", "wolf_hf",
                 "paszke", "loshchilov", "micikevicius", "es_ragas"]

RESULTS_PLACEHOLDER = [("p", "[Results section - drafted after the Colab sweep and the final evaluation runs.]")]

# ============================================================================================ REFERENCES (APA 7)
# value: list of (text, italic) runs
REFS: dict[str, list[tuple[str, bool]]] = {
    "auer_docling": [("Auer, C., Lysak, M., Nassar, A., Dolfi, M., Livathinos, N., Vagenas, P., Ramis, C. B., Omenetti, M., Lindlbauer, F., Dinkla, K., Mishra, L., Kim, Y., Gupta, S., de Lima, R. T., Weber, V., Morin, L., Meijer, I., Kuropiatnyk, V., & Staar, P. W. J. (2024). ", False), ("Docling technical report", True), (" (arXiv:2408.09869). arXiv. https://doi.org/10.48550/arXiv.2408.09869", False)],
    "batini": [("Batini, C., Cappiello, C., Francalanci, C., & Maurino, A. (2009). Methodologies for data quality assessment and improvement. ", False), ("ACM Computing Surveys, 41", True), ("(3), 1–52. https://doi.org/10.1145/1541880.1541883", False)],
    "broder": [("Broder, A. Z. (1997). On the resemblance and containment of documents. In ", False), ("Proceedings of Compression and Complexity of SEQUENCES 1997", True), (" (pp. 21–29). IEEE. https://doi.org/10.1109/SEQUEN.1997.666900", False)],
    "cfr": [("Clinical Trials Registration and Results Information Submission, 81 Fed. Reg. 64982 (September 21, 2016) (codified at 42 C.F.R. pt. 11).", False)],
    "devlin": [("Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. In ", False), ("Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies", True), (" (pp. 4171–4186). Association for Computational Linguistics.", False)],
    "es_ragas": [("Es, S., James, J., Espinosa-Anke, L., & Schockaert, S. (2024). RAGAS: Automated evaluation of retrieval augmented generation. In ", False), ("Proceedings of the 18th Conference of the European Chapter of the Association for Computational Linguistics: System Demonstrations", True), (" (pp. 150–158). Association for Computational Linguistics.", False)],
    "flesch": [("Flesch, R. (1948). A new readability yardstick. ", False), ("Journal of Applied Psychology, 32", True), ("(3), 221–233. https://doi.org/10.1037/h0057532", False)],
    "gao_survey": [("Gao, Y., Xiong, Y., Gao, X., Jia, K., Pan, J., Bi, Y., Dai, Y., Sun, J., Wang, M., & Wang, H. (2023). ", False), ("Retrieval-augmented generation for large language models: A survey", True), (" (arXiv:2312.10997). arXiv. https://doi.org/10.48550/arXiv.2312.10997", False)],
    "gartner": [("Gartner. (2025, February 26). ", False), ("Lack of AI-ready data puts AI projects at risk", True), (" [Press release]. https://www.gartner.com/en/newsroom/press-releases/2025-02-26-lack-of-ai-ready-data-puts-ai-projects-at-risk", False)],
    "getz": [("Getz, K. A., & Campo, R. A. (2017). Trends in clinical trial design complexity. ", False), ("Nature Reviews Drug Discovery, 16", True), ("(5), 307. https://doi.org/10.1038/nrd.2017.65", False)],
    "gu_pubmedbert": [("Gu, Y., Tinn, R., Cheng, H., Lucas, M., Usuyama, N., Liu, X., Naumann, T., Gao, J., & Poon, H. (2021). Domain-specific language model pretraining for biomedical natural language processing. ", False), ("ACM Transactions on Computing for Healthcare, 3", True), ("(1), 1–23. https://doi.org/10.1145/3458754", False)],
    "ich_e3": [("International Council for Harmonisation. (1995). ", False), ("Structure and content of clinical study reports E3", True), (".", False)],
    "ich_e6": [("International Council for Harmonisation. (2025). ", False), ("Guideline for good clinical practice E6(R3)", True), (".", False)],
    "jin_trialgpt": [("Jin, Q., Wang, Z., Floudas, C. S., Chen, F., Gong, C., Bracken-Clarke, D., Xue, E., Yang, Y., Sun, J., & Lu, Z. (2024). Matching patients to clinical trials with large language models. ", False), ("Nature Communications, 15", True), (", Article 9074. https://doi.org/10.1038/s41467-024-53081-z", False)],
    "langgraph": [("LangChain. (2025). ", False), ("LangGraph", True), (" [Computer software]. https://github.com/langchain-ai/langgraph", False)],
    "lee_biobert": [("Lee, J., Yoon, W., Kim, S., Kim, D., Kim, S., So, C. H., & Kang, J. (2020). BioBERT: A pre-trained biomedical language representation model for biomedical text mining. ", False), ("Bioinformatics, 36", True), ("(4), 1234–1240. https://doi.org/10.1093/bioinformatics/btz682", False)],
    "lee_dedup": [("Lee, K., Ippolito, D., Nystrom, A., Zhang, C., Eck, D., Callison-Burch, C., & Carlini, N. (2022). Deduplicating training data makes language models better. In ", False), ("Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics", True), (" (pp. 8424–8445). Association for Computational Linguistics.", False)],
    "lewis": [("Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W., Rocktäschel, T., Riedel, S., & Kiela, D. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. ", False), ("Advances in Neural Information Processing Systems, 33", True), (", 9459–9474.", False)],
    "loshchilov": [("Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. In ", False), ("International Conference on Learning Representations", True), (".", False)],
    "micikevicius": [("Micikevicius, P., Narang, S., Alben, J., Diamos, G., Elsen, E., Garcia, D., Ginsburg, B., Houston, M., Kuchaiev, O., Venkatesh, G., & Wu, H. (2018). Mixed precision training. In ", False), ("International Conference on Learning Representations", True), (".", False)],
    "nlm_api": [("National Library of Medicine. (2025). ", False), ("ClinicalTrials.gov API", True), (". https://clinicaltrials.gov/data-api/api", False)],
    "paasche": [("Paasche-Orlow, M. K., Taylor, H. A., & Brancati, F. L. (2003). Readability standards for informed-consent forms as compared with actual readability. ", False), ("New England Journal of Medicine, 348", True), ("(8), 721–726. https://doi.org/10.1056/NEJMsa021212", False)],
    "paszke": [("Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Köpf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., … Chintala, S. (2019). PyTorch: An imperative style, high-performance deep learning library. ", False), ("Advances in Neural Information Processing Systems, 32", True), (".", False)],
    "pedregosa": [("Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. ", False), ("Journal of Machine Learning Research, 12", True), (", 2825–2830.", False)],
    "penedo_fineweb": [("Penedo, G., Kydlíček, H., Ben Allal, L., Lozhkov, A., Mitchell, M., Raffel, C., Von Werra, L., & Wolf, T. (2024). The FineWeb datasets: Decanting the web for the finest text data at scale. ", False), ("Advances in Neural Information Processing Systems, 37", True), (" (Datasets and Benchmarks Track).", False)],
    "ratner_snorkel": [("Ratner, A., Bach, S. H., Ehrenberg, H., Fries, J., Wu, S., & Ré, C. (2017). Snorkel: Rapid training data creation with weak supervision. ", False), ("Proceedings of the VLDB Endowment, 11", True), ("(3), 269–282. https://doi.org/10.14778/3157794.3157797", False)],
    "reimers_sbert": [("Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. In ", False), ("Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing", True), (" (pp. 3982–3992). Association for Computational Linguistics.", False)],
    "rohanian": [("Rohanian, O., Nouriborji, M., Kouchaki, S., & Clifton, D. A. (2023). On the effectiveness of compact biomedical transformers. ", False), ("Bioinformatics, 39", True), ("(3), btad103. https://doi.org/10.1093/bioinformatics/btad103", False)],
    "sanh_distilbert": [("Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). ", False), ("DistilBERT, a distilled version of BERT: Smaller, faster, cheaper and lighter", True), (" (arXiv:1910.01108). arXiv. https://doi.org/10.48550/arXiv.1910.01108", False)],
    "vanstrien": [("van Strien, D., Beelen, K., Ardanuy, M. C., Hosseini, K., McGillivray, B., & Colavizza, G. (2020). Assessing the impact of OCR quality on downstream NLP tasks. In ", False), ("Proceedings of the 12th International Conference on Agents and Artificial Intelligence", True), (" (pp. 484–496). SciTePress. https://doi.org/10.5220/0009169004840496", False)],
    "vaswani": [("Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. ", False), ("Advances in Neural Information Processing Systems, 30", True), (".", False)],
    "wang_minilm": [("Wang, W., Wei, F., Dong, L., Bao, H., Yang, N., & Zhou, M. (2020). MiniLM: Deep self-attention distillation for task-agnostic compression of pre-trained transformers. ", False), ("Advances in Neural Information Processing Systems, 33", True), (", 5776–5788.", False)],
    "wang_strong": [("Wang, R. Y., & Strong, D. M. (1996). Beyond accuracy: What data quality means to data consumers. ", False), ("Journal of Management Information Systems, 12", True), ("(4), 5–33. https://doi.org/10.1080/07421222.1996.11518099", False)],
    "wenzek_ccnet": [("Wenzek, G., Lachaux, M.-A., Conneau, A., Chaudhary, V., Guzmán, F., Joulin, A., & Grave, E. (2020). CCNet: Extracting high quality monolingual datasets from web crawl data. In ", False), ("Proceedings of the 12th Language Resources and Evaluation Conference", True), (" (pp. 4003–4012). European Language Resources Association.", False)],
    "whang": [("Whang, S. E., Roh, Y., Song, H., & Lee, J.-G. (2023). Data collection and quality challenges in deep learning: A data-centric AI perspective. ", False), ("The VLDB Journal, 32", True), ("(4), 791–813. https://doi.org/10.1007/s00778-022-00775-9", False)],
    "wolf_hf": [("Wolf, T., Debut, L., Sanh, V., Chaumond, J., Delangue, C., Moi, A., Cistac, P., Rault, T., Louf, R., Funtowicz, M., Davison, J., Shleifer, S., von Platen, P., Ma, C., Jernite, Y., Plu, J., Xu, C., Le Scao, T., Gugger, S., … Rush, A. M. (2020). Transformers: State-of-the-art natural language processing. In ", False), ("Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations", True), (" (pp. 38–45). Association for Computational Linguistics.", False)],
    "wu_autogen": [("Wu, Q., Bansal, G., Zhang, J., Wu, Y., Li, B., Zhu, E., Jiang, L., Zhang, X., Zhang, S., Liu, J., Awadallah, A. H., White, R. W., Burger, D., & Wang, C. (2023). ", False), ("AutoGen: Enabling next-gen LLM applications via multi-agent conversation", True), (" (arXiv:2308.08155). arXiv. https://doi.org/10.48550/arXiv.2308.08155", False)],
    "xiong_medrag": [("Xiong, G., Jin, Q., Lu, Z., & Zhang, A. (2024). Benchmarking retrieval-augmented generation for medicine. In ", False), ("Findings of the Association for Computational Linguistics: ACL 2024", True), (" (pp. 6233–6251). Association for Computational Linguistics.", False)],
    "yao_react": [("Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2023). ReAct: Synergizing reasoning and acting in language models. In ", False), ("International Conference on Learning Representations", True), (".", False)],
    "zakka_almanac": [("Zakka, C., Shad, R., Chaurasia, A., Dalal, A. R., Kim, J. L., Moor, M., Fong, R., Phillips, C., Alexander, K., Ashley, E., Boyd, J., Boyd, K., Hirsch, K., Langlotz, C., Lee, R., Melia, J., Nelson, J., Sallam, K., Tullis, S., … Hiesinger, W. (2024). Almanac—Retrieval-augmented language models for clinical medicine. ", False), ("NEJM AI, 1", True), ("(2). https://doi.org/10.1056/AIoa2300068", False)],
    "zheng_judge": [("Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E. P., Zhang, H., Gonzalez, J. E., & Stoica, I. (2023). Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. ", False), ("Advances in Neural Information Processing Systems, 36", True), (".", False)],
}

SECTIONS = {
    "intro": ("1 Introduction", INTRO, INTRO_CITES),
    "data": ("2 Data Summary", DATA, DATA_CITES),
    "lit": ("3 Literature Review", LIT, LIT_CITES),
    "methods": ("4 Methodology", METHODS, METHODS_CITES),
}


# ============================================================================================ 5 RESULTS
RESULTS = [
    ("p", "All eleven transformer configurations learned the task and ran the full three epochs without triggering "
          "early stopping. Eight reached their best validation macro-F1 in the final epoch; the three MiniLM runs "
          "peaked in the second epoch, and their best checkpoint was kept. Figure 5.1 shows the learning "
          "curves of the selected model, DistilBERT with a learning rate of 5×10⁻⁵. Training loss fell from about 1.5 "
          "to below 0.4 within the first epoch, and validation loss decreased monotonically (0.44, 0.41, 0.39) while "
          "validation macro-F1 rose from 0.747 to 0.760. The training loss stays at or slightly below the validation "
          "loss without diverging from it, so the model is not over-fitting, and the still-falling validation loss "
          "suggests that one or two further epochs could add a little. Training took 53 seconds on the T4 GPU."),
    ("fig", "fig_res_1_learning_curves.png", "Figure 5.1",
     "Learning curves of the selected model (DistilBERT, learning rate 5×10⁻⁵, 256 tokens)."),
    ("p", "Figure 5.2 ranks the eleven configurations by validation macro-F1, the selection criterion. DistilBERT "
          "(0.760) and the five-times-smaller TinyBioBERT (0.758) were practically tied, followed by DistilBERT at the "
          "lower learning rate and both DistilBioBERT runs (0.749–0.751). Longer inputs mattered: reducing TinyBioBERT "
          "from 256 to 128 tokens cost seven points (0.688). The general-domain MiniLM models were the weakest and "
          "least stable, with MiniLM-L12 dropping from 0.713 to 0.475 at the lower learning rate and MiniLM-L6 "
          "collapsing at the higher one, so compact models trained for only three epochs are sensitive to the "
          "learning rate."),
    ("fig", "fig_res_4_sweep.png", "Figure 5.2",
     "Validation macro-F1 of the eleven fine-tuning configurations (backbone, learning rate, maximum tokens)."),
    ("table", "Table 5.1", "Chunk-level results on the held-out test split (868 chunks from 8 unseen documents).",
     ["Approach", "Macro-F1", "Accuracy", "Not-ready F1"],
     [["Rule-based checks", "0.646", "0.724", "0.768"],
      ["TF-IDF + logistic regression", "0.543", "0.701", "0.627"],
      ["TinyBioBERT (fine-tuned)", "0.748", "0.849", "0.835"],
      ["DistilBERT (fine-tuned, selected)", "0.777", "0.859", "0.841"]],
     [1.65, 0.5, 0.55, 0.55]),
    ("p", "On the test split, the selected model reached a macro-F1 of 0.777 and an accuracy of 0.859, compared with "
          "0.646 for the hand-written rules and 0.543 for the TF-IDF baseline (Table 5.1). Figure 5.3 breaks this down "
          "by class. All approaches detect OCR noise and patient identifiers well, but only the transformers detect "
          "fragments (F1 0.95 versus 0.63 for the rules and 0.04 for TF-IDF): once the length shortcut described in "
          "Section 2 was removed, a bag-of-n-grams model had no signal left for this class, whereas the transformers "
          "recognize text that begins and ends mid-word. The clearest failure is the shuffled class: the selected "
          "model labels 103 of 109 shuffled chunks as clean (Figure 5.4), giving an F1 of only 0.09. Within a single "
          "1,000-character chunk of protocol text, each sentence remains grammatical and on topic after shuffling, so "
          "the defect is nearly invisible at this granularity. The model is also conservative toward the clean class, "
          "which it recalls 98% of the time; for a gate this keeps false alarms on good text low."),
    ("fig", "fig_res_2_per_class.png", "Figure 5.3",
     "Test F1 per class for the rule-based checks, the TF-IDF baseline and the two best transformers."),
    ("fig", "fig_res_3_confusion.png", "Figure 5.4",
     "Confusion matrix of the selected model on the test split (counts)."),
    ("p", "At document level, the readiness gate was evaluated on 31 files derived from the 7 usable test-split "
          "documents (clean copies, format conversions, degraded variants, and an exact copy). With rule-based agents "
          "only, the gate reached a precision of 0.79 and a recall of 0.69 for detecting not-ready documents (F1 0.73). "
          "Adding the neural agent raised recall to 0.75 and F1 to 0.77 at slightly higher precision (0.80), because it "
          "caught the second shuffled document that the rules missed; across all degraded files, 12 of 16 were kept "
          "out of the vector store. Figure 5.5 shows that OCR noise, injected identifiers, lost layout, and scanned "
          "pages were always caught, while missing sections (1 of 4) and truncation (0 of 1) were not: the text that "
          "remains in such documents is itself clean, so chunk-level and rule-based signals cannot see what is "
          "absent. This is the gap the LLM judge is designed to close; the LLM-enabled evaluation run did not complete "
          "successfully (its calls fell back to heuristics) and is therefore not reported. The exact copy was always "
          "recognized as a duplicate, but only 2 of 7 format conversions were, because converting a PDF to "
          "PowerPoint or plain text changes line breaks and token boundaries enough to push the MinHash similarity "
          "below the 0.95 threshold. Three of seven clean documents, all consent forms or a long protocol, were "
          "routed to human review rather than approved; none was rejected outright."),
    ("fig", "fig_res_5_gate_variants.png", "Figure 5.5",
     "Share of degraded documents kept out of the vector store, by defect type, without and with the neural agent."),
    ("p", "Finally, the gated knowledge base (1,576 chunks) was compared with an ungated one (2,088 chunks) built from "
          "the same files, using 35 questions derived from the registry records (sponsor, enrollment, primary "
          "endpoint, condition, and intervention). Gating improved context precision from 0.24 to 0.29, context "
          "recall from 0.14 to 0.17, and answer correctness from 0.07 to 0.08, with equal faithfulness (0.85; Figure "
          "5.6). The direction supports the central hypothesis, but the absolute values are low and the differences "
          "small: answers were produced in offline mode by returning the top passages rather than by an LLM, and "
          "registry phrasings (for example, the official sponsor name or the exact endpoint wording) often differ "
          "from the document text, so these figures should be read as a pilot comparison rather than as definitive "
          "evidence."),
    ("fig", "fig_res_6_rag.png", "Figure 5.6",
     "RAGAS-style retrieval and answer metrics for the gated and ungated knowledge bases (35 questions)."),
    ("p", "From a user's perspective, the complete system works end to end in the Streamlit interface: a document is "
          "uploaded, each agent's progress and decision appear live, and the readiness report, trace, quality "
          "dashboard, cost dashboard, review queue, and RAG assistant are all functional and covered by 26 automated "
          "tests. Processing takes about 4 seconds per document on a T4 GPU and up to a minute on the 2 GB laptop GPU, "
          "dominated by embedding and chunk classification. The known limitations are the weak detection of missing "
          "or truncated content without the LLM judge, the over-strict treatment of some consent forms, and the low "
          "cross-format duplicate recall, which a lower similarity threshold or text normalization before hashing "
          "would address."),
]
RESULTS_CITES = ["es_ragas"]

# ============================================================================================ 6 CONCLUSION
CONCLUSION = [
    ("p", "This project asked whether a multi-agent pipeline can decide that a clinical trial document is fit for AI use "
          "before it is vectorized, and whether gating on that decision yields a better shared knowledge base. "
          "ClinReady combines classical data-quality rules, an LLM-as-a-judge, and a transformer fine-tuned with weak "
          "supervision into a single readiness gate with deduplication, human review, a RAG assistant, and full "
          "trace and cost visibility. The fine-tuned classifier clearly outperformed rule-based and bag-of-words "
          "baselines (macro-F1 0.78 versus 0.65 and 0.54), the neural agent improved the gate's recall of degraded "
          "documents from 0.69 to 0.75, and a gated knowledge base retrieved more relevant passages than an ungated "
          "one, supporting the hypothesis in direction if not yet at scale."),
    ("p", "The most interesting results were unexpected ones. Exploratory analysis exposed a length shortcut in the "
          "first version of the training data; removing it reduced the TF-IDF baseline's fragment F1 from 0.47 to "
          "0.04, showing how easily a weakly supervised model can learn an artifact instead of the defect. A 14-million-"
          "parameter biomedical model matched a 66-million-parameter general model, which matters when every chunk of "
          "every document must be scored. Sentence shuffling, by contrast, proved almost undetectable within a "
          "chunk, and missing or truncated content is invisible to any chunk-level signal."),
    ("p", "Next steps follow directly from these findings: complete the LLM-judge evaluation and compare open-source "
          "models on accuracy, latency, and cost; add document-level coherence features (for example, section-order "
          "and next-sentence models) for shuffled and incomplete documents; normalize text before MinHash and tune "
          "the duplicate threshold; train on real defects collected through the review queue; and scale the evaluation "
          "to more documents and a larger, LLM-judged question set. Productionizing ClinReady would add OCR, "
          "connectors to the sponsor's electronic trial master file, authentication and audit logging, a managed "
          "vector database, and periodic re-validation of documents as new versions arrive."),
]
CONCLUSION_CITES: list[str] = []

SECTIONS["results"] = ("5 Results", RESULTS, RESULTS_CITES)
SECTIONS["conclusion"] = ("6 Conclusion", CONCLUSION, CONCLUSION_CITES)

ABSTRACT[1] = ("p", "ClinReady coordinates specialized agents through a LangGraph orchestrator. Registry and near-duplicate "
                    "agents prevent redundant processing, an ingestion agent parses and cleans PDF, Word, PowerPoint, and "
                    "text files, and an extraction agent uses an open-source large language model to capture business "
                    "metadata. Readiness is assessed by classical data-quality rules, an LLM-as-a-judge, and a DistilBERT "
                    "classifier fine-tuned with weak supervision to flag chunks affected by OCR noise, sentence shuffling, "
                    "patient identifiers, or fragmentation. The classifier reached a test macro-F1 of 0.78, against 0.65 "
                    "for rule-based checks, and on held-out documents the gate detected degraded files with a precision "
                    "of 0.80 and recall of 0.75 while a gated knowledge base retrieved more relevant context than an "
                    "ungated one.")
