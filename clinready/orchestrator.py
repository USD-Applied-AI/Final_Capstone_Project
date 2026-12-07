"""Multi-agent orchestrator (LangGraph state machine).

    registry ──exact dup──────────────────────────────────────────────► reuse ─► finalize
       │
    ingestion ─► dedup ──near dup─────────────────────────────────────► reuse ─► finalize
                   │
               extraction ─► classic_dq ─► context_dq ─► neural_dq ─► scoring ──approved──► vectorization ─► finalize
                                                                          └──remediate / rejected──────────────► finalize
"""
from __future__ import annotations

import json
import shutil
import time
import traceback
from pathlib import Path
from typing import Any, Callable, TypedDict

from . import config as cfg
from .agents.base import AGENT_INFO, AgentResult, Ctx
from .agents.classic_dq import classic_dq_agent
from .agents.context_dq import context_dq_agent
from .agents.extraction import extraction_agent
from .agents.ingestion import ingestion_agent
from .agents.neural_dq import neural_dq_agent
from .agents.registry import dedup_agent, registry_agent
from .agents.scoring import scoring_agent
from .agents.vectorization import make_chunks, vectorization_agent
from .db import Store, new_id
from .llm import LLMClient
from .vectorstore import VectorStore

UPLOAD_DIR = cfg.DATA_DIR / "uploads"
PROCESSED_DIR = cfg.DATA_DIR / "processed"

AGENT_INFO.setdefault("reuse", {"label": "Reuse Agent", "icon": "♻️", "uses_llm": False,
                                "role": "Links the upload to the already-vectorized document and records the "
                                        "avoided processing cost."})
AGENT_INFO.setdefault("finalize", {"label": "Registry Update", "icon": "✅", "uses_llm": False,
                                   "role": "Writes the readiness report, metadata and decision to the shared "
                                           "document registry."})

ProgressFn = Callable[[str, str, AgentResult | None], None]  # (agent, phase 'start'|'end', result)


class PipelineState(TypedDict, total=False):
    """Shared state passed between the agents of the LangGraph pipeline."""
    run_id: str
    doc_id: str
    file_path: str
    filename: str
    file_sha256: str
    size_bytes: int
    registry: dict
    file_type: str
    pages: list
    headings: list
    sections: list
    full_text: str
    parse_stats: dict
    minhash: list
    text_sha256: str
    metadata: dict
    keywords: list
    evidence: dict
    extraction_confidence: Any
    pre_extraction: dict
    classic_dq: dict
    context_dq: dict
    neural_dq: dict
    chunks: list
    readiness: dict
    vectorization: dict
    final_status: str


def _wrap(name: str, fn, ctx: Ctx, progress: ProgressFn | None, seq: list[int]):
    def node(state: PipelineState) -> dict:
        if progress:
            progress(name, "start", None)
        t0 = time.time()
        try:
            res: AgentResult = fn(state, ctx)
        except Exception as exc:
            seq[0] += 1
            ctx.store.add_step(ctx.run_id, name, seq[0], "error", t0, time.time(), f"{type(exc).__name__}: {exc}",
                               {"traceback": traceback.format_exc()[-4000:]})
            if progress:
                progress(name, "error", AgentResult({}, f"{type(exc).__name__}: {exc}", "error"))
            raise
        seq[0] += 1
        ctx.store.add_step(ctx.run_id, name, seq[0], res.status, t0, time.time(), res.summary, res.details)
        if progress:
            progress(name, "end", res)
        return res.updates
    return node


def _reuse(state: dict, ctx: Ctx) -> AgentResult:
    reg = state["registry"]
    original = ctx.store.get_document(reg["match_doc_id"]) or {}
    avoided = ctx.store.doc_processing_cost(reg["match_doc_id"])
    chunks = original.get("n_chunks") or 0
    ctx.store.log_saving(ctx.run_id, state["doc_id"], reg["match_doc_id"], avoided, chunks)
    return AgentResult(
        updates={"final_status": "duplicate"},
        summary=f"Linked to existing document {reg['match_doc_id']} ({chunks} chunks already in the vector DB). "
                f"Avoided re-processing cost ≈ ${avoided:.4f} and {chunks} re-embeddings.",
        details={"reused_doc_id": reg["match_doc_id"], "avoided_cost_usd": avoided, "avoided_chunks": chunks})


def _finalize(state: dict, ctx: Ctx) -> AgentResult:
    reg = state.get("registry", {})
    if state.get("final_status") == "duplicate":
        original = ctx.store.get_document(reg["match_doc_id"]) or {}
        ctx.store.upsert_document({
            "doc_id": state["doc_id"], "filename": state["filename"],
            "file_type": Path(state["filename"]).suffix.lstrip(".").lower(),
            "file_sha256": state.get("file_sha256"), "size_bytes": state.get("size_bytes"),
            "status": "duplicate", "decision": "duplicate", "duplicate_of": reg["match_doc_id"],
            "doc_type": original.get("doc_type"), "nct_id": original.get("nct_id"), "title": original.get("title"),
            "readiness_score": original.get("readiness_score"), "vectorized": 0,
            "report_json": {"registry": reg}})
        return AgentResult({}, f"Registered upload as duplicate of {reg['match_doc_id']}.")

    readiness = state["readiness"]
    decision = readiness["decision"]
    vectorized = bool(state.get("vectorization"))
    meta = state["metadata"]
    report = {
        "registry": reg, "parse_stats": state.get("parse_stats"), "metadata": meta,
        "keywords": state.get("keywords"), "evidence": state.get("evidence"),
        "classic_dq": state.get("classic_dq"), "context_dq": state.get("context_dq"),
        "neural_dq": state.get("neural_dq"),
        "readiness": readiness, "vectorization": state.get("vectorization"),
    }
    ctx.store.upsert_document({
        "doc_id": state["doc_id"], "filename": state["filename"], "file_type": state.get("file_type"),
        "file_sha256": state.get("file_sha256"), "text_sha256": state.get("text_sha256"),
        "minhash": json.dumps(state.get("minhash")), "size_bytes": state.get("size_bytes"),
        "pages": state.get("parse_stats", {}).get("pages"), "doc_type": meta.get("doc_type"),
        "nct_id": meta.get("nct_id"), "title": meta.get("title"), "status": decision, "decision": decision,
        "readiness_score": readiness["score"], "classic_score": readiness["classic_score"],
        "context_score": readiness["context_score"],
        "n_chunks": (state.get("vectorization") or {}).get("n_chunks", 0), "vectorized": int(vectorized),
        "supersedes": reg.get("match_doc_id") if reg.get("status") == "possible_new_version" else None,
        "metadata_json": meta, "report_json": report})
    # keep the processed state so a human reviewer can approve & vectorize later without re-parsing
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    keep = {k: state.get(k) for k in ("doc_id", "filename", "full_text", "sections", "metadata", "chunks",
                                      "readiness", "headings")}
    (PROCESSED_DIR / f"{state['doc_id']}.json").write_text(json.dumps(keep, default=str), encoding="utf-8")
    return AgentResult({"final_status": decision},
                       f"Registry updated: status '{decision}', vectorized={vectorized}.")


def build_graph(ctx: Ctx, progress: ProgressFn | None = None):
    """Wire the agents into a LangGraph state machine with conditional routing."""
    from langgraph.graph import END, START, StateGraph

    seq = [0]
    g = StateGraph(PipelineState)
    agents = {
        "registry": registry_agent, "ingestion": ingestion_agent, "dedup": dedup_agent,
        "extraction": extraction_agent, "classic_dq": classic_dq_agent, "context_dq": context_dq_agent,
        "neural_dq": neural_dq_agent,
        "scoring": scoring_agent, "vectorization": vectorization_agent, "reuse": _reuse, "finalize": _finalize,
    }
    for name, fn in agents.items():
        g.add_node(name, _wrap(name, fn, ctx, progress, seq))

    g.add_edge(START, "registry")
    g.add_conditional_edges("registry", lambda s: "reuse" if s["registry"]["status"] == "exact_duplicate" else "ingestion",
                            {"reuse": "reuse", "ingestion": "ingestion"})
    g.add_edge("ingestion", "dedup")
    g.add_conditional_edges("dedup", lambda s: "reuse" if s["registry"]["status"] == "near_duplicate" else "extraction",
                            {"reuse": "reuse", "extraction": "extraction"})
    g.add_edge("extraction", "classic_dq")
    g.add_edge("classic_dq", "context_dq")
    g.add_edge("context_dq", "neural_dq")
    g.add_edge("neural_dq", "scoring")
    g.add_conditional_edges("scoring", lambda s: "vectorization" if s["readiness"]["decision"] == "approved" else "finalize",
                            {"vectorization": "vectorization", "finalize": "finalize"})
    g.add_edge("vectorization", "finalize")
    g.add_edge("reuse", "finalize")
    g.add_edge("finalize", END)
    return g.compile()


PIPELINE_ORDER = ["registry", "ingestion", "dedup", "extraction", "classic_dq", "context_dq", "neural_dq", "scoring",
                  "vectorization", "reuse", "finalize"]


def make_ctx(settings: dict, store: Store, run_id: str, doc_id: str | None = None,
             vectorstore_factory: Callable[[], Any] | None = None) -> Ctx:
    """Build the agent context (settings, schema, store, LLM client, lazy vector store)."""
    return Ctx(settings=settings, schema=cfg.load_schema(), store=store,
               llm=LLMClient(settings, store, run_id=run_id, doc_id=doc_id), run_id=run_id,
               vectorstore_factory=vectorstore_factory or (lambda: VectorStore(settings)))


def run_pipeline(file_path: str | Path, filename: str | None = None, *, settings: dict | None = None,
                 store: Store | None = None, progress: ProgressFn | None = None,
                 vectorstore_factory: Callable[[], Any] | None = None, copy_upload: bool = True) -> dict:
    """Process one document end-to-end. Returns the final pipeline state (plus run_id/doc_id)."""
    settings = settings or cfg.load_settings()
    store = store or Store()
    filename = filename or Path(file_path).name
    run_id, doc_id = new_id("run"), new_id("doc")

    src = Path(file_path)
    if copy_upload:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        dst = UPLOAD_DIR / f"{doc_id}_{Path(filename).name}"
        shutil.copyfile(src, dst)
        src = dst

    store.start_run(run_id, filename, cfg.get(settings, "llm.provider"), cfg.snapshot(settings))
    ctx = make_ctx(settings, store, run_id, doc_id, vectorstore_factory)
    graph = build_graph(ctx, progress)
    init: PipelineState = {"run_id": run_id, "doc_id": doc_id, "file_path": str(src), "filename": filename}
    try:
        final = graph.invoke(init)
    except Exception as exc:
        store.upsert_document({"doc_id": doc_id, "filename": filename, "status": "failed", "decision": "failed",
                               "report_json": {"error": str(exc)}})
        store.finish_run(run_id, doc_id, "failed", "failed", error=f"{type(exc).__name__}: {exc}")
        return {"run_id": run_id, "doc_id": doc_id, "final_status": "failed", "error": str(exc)}
    store.finish_run(run_id, doc_id, "completed", final.get("final_status"))
    final["run_id"], final["doc_id"] = run_id, doc_id
    return final


def approve_and_vectorize(doc_id: str, reviewer_note: str = "", *, settings: dict | None = None,
                          store: Store | None = None, vectorstore_factory=None) -> dict:
    """Human-in-the-loop override: vectorize a document that was held for remediation."""
    settings = settings or cfg.load_settings()
    store = store or Store()
    path = PROCESSED_DIR / f"{doc_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"No processed state for {doc_id}; re-run the pipeline.")
    state = json.loads(path.read_text(encoding="utf-8"))
    run_id = new_id("run")
    store.start_run(run_id, state["filename"], "human-review", {"action": "manual_approval", "note": reviewer_note})
    ctx = make_ctx(settings, store, run_id, doc_id, vectorstore_factory)
    state["readiness"] = {**state["readiness"], "decision": "approved"}
    state["chunks"] = state.get("chunks") or make_chunks(state, settings)
    t0 = time.time()
    res = vectorization_agent(state, ctx)
    store.add_step(run_id, "vectorization", 1, res.status, t0, time.time(),
                   f"Manual approval by reviewer. {res.summary}", {**res.details, "reviewer_note": reviewer_note})
    doc = store.get_document(doc_id) or {}
    report = doc.get("report", {})
    report["vectorization"] = res.updates["vectorization"]
    report.setdefault("readiness", {})["manual_override"] = {"note": reviewer_note, "at": time.time(),
                                                            "original_decision": doc.get("decision")}
    store.upsert_document({"doc_id": doc_id, "filename": doc.get("filename", state["filename"]),
                           "status": "approved", "decision": "approved (manual)", "vectorized": 1,
                           "n_chunks": res.updates["vectorization"]["n_chunks"], "reviewer_note": reviewer_note,
                           "report_json": report})
    store.finish_run(run_id, doc_id, "completed", "approved (manual)")
    return {"run_id": run_id, **res.updates}


def reject_document(doc_id: str, reviewer_note: str = "", store: Store | None = None) -> None:
    """Human-in-the-loop override: mark a held document as rejected."""
    store = store or Store()
    doc = store.get_document(doc_id) or {}
    store.upsert_document({"doc_id": doc_id, "filename": doc.get("filename", doc_id), "status": "rejected",
                           "decision": "rejected (manual)", "reviewer_note": reviewer_note})


def delete_document(doc_id: str, *, settings: dict | None = None, store: Store | None = None) -> None:
    """Remove a document from the registry, the vector store and the processed cache."""
    settings = settings or cfg.load_settings()
    store = store or Store()
    try:
        VectorStore(settings).delete_document(doc_id)
    except Exception:
        pass
    store.delete_document(doc_id)
    (PROCESSED_DIR / f"{doc_id}.json").unlink(missing_ok=True)
