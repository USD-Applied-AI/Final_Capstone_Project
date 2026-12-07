"""RAG chat agent over the shared, readiness-gated vector store."""
from __future__ import annotations

import re
import time

from . import config as cfg
from . import prompts
from .db import Store, new_id
from .llm import LLMClient
from .textutil import NCT, STOPWORDS
from .vectorstore import VectorStore

DOC_TYPE_WORDS = {"protocol": "protocol", "sap": "sap", "statistical analysis plan": "sap", "consent": "icf",
                  "icf": "icf", "study report": "csr", "csr": "csr", "brochure": "ib"}


def _rule_plan(question: str) -> dict:
    q = question.lower()
    nct = NCT.search(question.upper())
    dtype = next((v for k, v in DOC_TYPE_WORDS.items() if k in q), None)
    return {"search_query": _strip_ids(question), "doc_type": dtype, "nct_id": nct.group(0) if nct else None}


def _strip_ids(text: str) -> str:
    """Identifiers carry no semantic signal for the embedder; they are applied as metadata filters instead."""
    cleaned = re.sub(r"\b(?:of|for|in)?\s*(?:trial|study)?\s*NCT\d{8}\b", " ", text, flags=re.I)
    return re.sub(r"\s+", " ", cleaned).strip() or text


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in STOPWORDS
            and w not in ("what", "which", "how", "many", "does", "study", "trial")}


def hybrid_rerank(query: str, hits: list[dict], k: int, alpha: float = 0.6) -> list[dict]:
    """Blend vector similarity with lexical overlap (chunk text + section title)."""
    qw = _content_words(query)
    for h in hits:
        sim = 1 - (h.get("distance") or 1)
        body = _content_words(h["text"])
        section = _content_words(h["metadata"].get("section", ""))
        lex = (len(qw & body) / len(qw)) if qw else 0
        sec = (len(qw & section) / len(qw)) if qw else 0
        h["score"] = alpha * sim + (1 - alpha) * (0.7 * lex + 0.3 * sec)
    return sorted(hits, key=lambda h: h["score"], reverse=True)[:k]


def _where(filters: dict) -> dict | None:
    clauses = []
    if filters.get("doc_type"):
        clauses.append({"doc_type": filters["doc_type"]})
    if filters.get("nct_id"):
        clauses.append({"nct_id": filters["nct_id"]})
    if filters.get("doc_id"):
        clauses.append({"doc_id": filters["doc_id"]})
    if filters.get("min_readiness"):
        clauses.append({"readiness_score": {"$gte": float(filters["min_readiness"])}})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def ask(question: str, *, settings: dict | None = None, store: Store | None = None,
        vectorstore: VectorStore | None = None, filters: dict | None = None, top_k: int | None = None,
        history: list[dict] | None = None, auto_filters: bool = True) -> dict:
    """Answer a question from the shared knowledge base: plan, retrieve, re-rank and generate with citations."""
    settings = settings or cfg.load_settings()
    store = store or Store()
    vs = vectorstore or VectorStore(settings)
    session_run = new_id("chat")
    llm = LLMClient(settings, store, run_id=session_run)
    top_k = top_k or cfg.get(settings, "rag.top_k", 6)
    t0 = time.perf_counter()
    trace = []

    # 1. query planning
    plan = _rule_plan(question)
    if auto_filters and not llm.is_offline:
        try:
            llm_plan, _ = llm.json("rag_chat", "query_planning", prompts.RAG_QUERY_SYSTEM,
                                   prompts.RAG_QUERY_USER.format(question=question), lambda: plan)
            plan = {"search_query": llm_plan.get("search_query") or question,
                    "doc_type": llm_plan.get("doc_type") if llm_plan.get("doc_type") in
                    ("protocol", "sap", "icf", "csr", "ib", "other") else plan["doc_type"],
                    "nct_id": llm_plan.get("nct_id") if llm_plan.get("nct_id") and NCT.fullmatch(str(llm_plan["nct_id"])) else plan["nct_id"]}
        except Exception:
            pass
    trace.append({"step": "Query planner", "output": plan})

    # 2. retrieval (explicit UI filters win; auto filters fall back to unfiltered if nothing matches)
    f = dict(filters or {})
    if auto_filters:
        f.setdefault("doc_type", plan.get("doc_type"))
        f.setdefault("nct_id", plan.get("nct_id"))
    plan["search_query"] = _strip_ids(plan["search_query"])
    n_cand = max(top_k * 4, 20)
    hits = vs.search(plan["search_query"], k=n_cand, where=_where(f)) if vs.count() else []
    if not hits and auto_filters and (plan.get("doc_type") or plan.get("nct_id")):
        relaxed = {k: v for k, v in (filters or {}).items()}
        hits = vs.search(plan["search_query"], k=n_cand, where=_where(relaxed)) if vs.count() else []
        trace.append({"step": "Retriever", "output": "Auto-filters returned nothing - relaxed to UI filters only"})
    n_before = len(hits)
    hits = hybrid_rerank(plan["search_query"], hits, top_k)
    trace.append({"step": "Retriever", "output": f"{n_before} candidates -> hybrid re-rank -> {len(hits)} passages, "
                                                 f"filters={ {k: v for k, v in f.items() if v} }"})

    if not hits:
        return {"answer": "I could not find any relevant passages in the knowledge base. "
                          "Check that documents have been approved and vectorized, or relax the filters.",
                "sources": [], "plan": plan, "trace": trace, "latency_ms": (time.perf_counter() - t0) * 1000}

    # 3. answer generation
    context = "\n\n".join(
        f"[{i + 1}] (doc: {h['metadata'].get('filename')}, {h['metadata'].get('doc_type')}, "
        f"{h['metadata'].get('nct_id')}, section: {h['metadata'].get('section')}, p.{h['metadata'].get('page')})\n"
        f"{re.sub(r'^\[.*?\]\n', '', h['text'])}"
        for i, h in enumerate(hits))
    messages = [{"role": "system", "content": prompts.RAG_SYSTEM}]
    for turn in (history or [])[-4:]:
        messages.append({"role": turn["role"], "content": turn["content"][:2000]})
    messages.append({"role": "user", "content": prompts.RAG_USER.format(question=question, context=context)})

    def offline():
        lines = ["**Offline mode** (no LLM configured) - the most relevant passages are:"]
        for i, h in enumerate(hits[:3]):
            body = re.sub(r"^\[.*?\]\n", "", h["text"]).strip().replace("\n", " ")
            lines.append(f"- [{i + 1}] {body[:350]}...")
        return "\n".join(lines)

    try:
        answer, usage = llm.chat("rag_chat", "answer_generation", messages, offline_fn=offline)
    except Exception as exc:
        answer, usage = offline() + f"\n\n_LLM error: {exc}_", {"model": "fallback"}
    trace.append({"step": "Answer generator", "output": f"model={usage.get('model')}, "
                                                         f"cost=${usage.get('cost_usd', 0):.5f}"})
    return {"answer": answer, "sources": hits, "plan": plan, "trace": trace, "usage": usage,
            "latency_ms": (time.perf_counter() - t0) * 1000}
