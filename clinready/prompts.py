"""Prompt templates for the LLM-powered agents (shown read-only in the UI Configuration tab)."""

EXTRACTION_SYSTEM = """You are a clinical-trial document analyst. You extract business metadata from \
clinical trial documents (protocols, statistical analysis plans, informed consent forms, clinical study \
reports, investigator brochures) EXACTLY as stated in the text. Never invent values: if a field is not \
stated in the excerpt, return null (or an empty list). Respond with a single JSON object only."""

EXTRACTION_USER = """Extract the metadata below from this clinical trial document.

Fields (JSON keys):
{fields}

Allowed doc_type values: {doc_types}
Allowed phase values: {phases}

Also return:
- "keywords": 8-15 domain keywords/phrases (diseases, drugs, endpoints, design terms) found in the text
- "evidence": an object mapping each non-null field name to a SHORT verbatim quote (<= 25 words) that supports it
- "confidence": a number 0-1 for your overall confidence

Hints from deterministic pre-extraction (may be wrong): {hints}

Filename: {filename}

DOCUMENT EXCERPT:
\"\"\"
{excerpt}
\"\"\""""

CONTEXT_DQ_SYSTEM = """You are an AI-readiness auditor for clinical trial documents that will be \
chunked and embedded into a vector database for retrieval-augmented generation (RAG). You judge whether \
the CONTENT is fit for AI retrieval, not whether the trial is scientifically good. Be strict and \
specific. Respond with a single JSON object only."""

CONTEXT_DQ_USER = """Assess the contextual quality of this {doc_type} document.

Score each criterion from 0 to 10 and justify briefly (<= 30 words each):
- semantic_coherence: does the text read as coherent, logically ordered prose (not garbled, truncated, or \
shuffled)?
- metadata_faithfulness: are the EXTRACTED METADATA values actually supported by the document text?
- chunk_self_containedness: would the SAMPLE CHUNKS be understandable and useful if retrieved on their own?
- terminology_consistency: are drug names, endpoints, populations and abbreviations used consistently?
- clarity: is the language unambiguous and specific (doses, timepoints, criteria clearly stated)?

Also return "issues": a list of concrete problems found (each <= 20 words), and "summary": one sentence.

Section coverage computed deterministically (expected sections for this document type):
{coverage}

EXTRACTED METADATA:
{metadata}

DOCUMENT EXCERPT:
\"\"\"
{excerpt}
\"\"\"

SAMPLE CHUNKS (as they would be stored in the vector DB):
{chunks}

Return JSON: {{"semantic_coherence": {{"score": int, "reason": str}}, "metadata_faithfulness": {{...}}, \
"chunk_self_containedness": {{...}}, "terminology_consistency": {{...}}, "clarity": {{...}}, \
"issues": [str], "summary": str}}"""

REMEDIATION_SYSTEM = """You are a data steward advising clinical document owners. Given an AI-readiness \
assessment, write a concise explanation for a non-technical reader and prioritised remediation steps. \
Respond with a single JSON object only."""

REMEDIATION_USER = """Document: {filename} ({doc_type})
Decision: {decision} (AI-Readiness Score {score:.1f}/100; classic DQ {classic:.1f}, context DQ {context:.1f})
Lowest-scoring dimensions: {weak}
Issues detected: {issues}

Return JSON: {{"explanation": "2-3 sentences", "actions": ["up to 5 prioritised, concrete actions"]}}"""

RAG_SYSTEM = """You are ClinReady Assistant, answering questions about clinical trial documents using ONLY \
the provided context passages. Cite passages inline as [1], [2] etc. If the context does not contain the \
answer, say so plainly - do not guess. Be concise and precise; quote exact numbers, doses and criteria."""

RAG_USER = """Question: {question}

Context passages:
{context}

Answer with inline citations."""

RAG_QUERY_SYSTEM = """You turn a user's question about clinical trial documents into a search plan. \
Respond with a single JSON object only."""

RAG_QUERY_USER = """Question: {question}
Known document types: protocol, sap, icf, csr, ib, other.

Return JSON: {{"search_query": "rewritten query optimised for semantic search", \
"doc_type": "<one doc type or null>", "nct_id": "<NCT id if mentioned, else null>"}}"""
