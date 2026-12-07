"""Vectorization agent: section-aware chunking with contextual headers -> shared vector DB."""
from __future__ import annotations

from .. import config as cfg
from .. import textutil as tu
from .base import AgentResult, Ctx


def make_chunks(state: dict, settings: dict) -> list[dict]:
    """Chunk each section; prefix every chunk with a short contextual header so it is self-describing."""
    size = cfg.get(settings, "ingestion.chunk_size", 1200)
    overlap = cfg.get(settings, "ingestion.chunk_overlap", 150)
    meta = state.get("metadata", {})
    # Keep the header short: small embedding models only see ~256 tokens, and a long title would
    # dominate every chunk's vector. Title/sponsor etc. live in the chunk metadata instead.
    label = " | ".join(x for x in [(meta.get("doc_type") or "document").upper(), meta.get("nct_id")] if x)
    chunks = []
    for s in state.get("sections") or [{"title": "Document", "page": 1, "text": state["full_text"]}]:
        for piece in tu.chunk_text(s["text"], size, overlap):
            if len(piece) < 40:
                continue
            chunks.append({
                "text": piece,
                "embed_text": f"[{label} | Section: {s['title'][:80]}]\n{piece}",
                "section": s["title"][:200],
                "page": s.get("page", 1),
            })
    return chunks


def vectorization_agent(state: dict, ctx: Ctx) -> AgentResult:
    """Embed the document's chunks with metadata into the shared vector store (idempotent)."""
    chunks = state.get("chunks") or make_chunks(state, ctx.settings)
    meta = state["metadata"]
    readiness = state["readiness"]
    doc_id = state["doc_id"]
    base_meta = {
        "doc_id": doc_id,
        "filename": state["filename"],
        "doc_type": meta.get("doc_type") or "other",
        "nct_id": meta.get("nct_id") or "",
        "phase": meta.get("phase") or "",
        "sponsor": (meta.get("sponsor") or "")[:200],
        "title": (meta.get("title") or "")[:300],
        "version": str(meta.get("protocol_version") or ""),
        "readiness_score": float(readiness["score"]),
        "decision": readiness["decision"],
    }
    ids, texts, metas = [], [], []
    for i, c in enumerate(chunks):
        ids.append(f"{doc_id}::{i:05d}")
        texts.append(c["embed_text"])
        metas.append({**base_meta, "chunk_index": i, "section": c["section"], "page": int(c["page"] or 1)})
    ctx.vs.delete_document(doc_id)  # idempotent re-vectorization
    ctx.vs.add_chunks(ids, texts, metas)
    emb_provider = cfg.get(ctx.settings, "embedding.provider", "chroma_default")
    total_chars = sum(len(t) for t in texts)
    ctx.store.log_llm_call({
        "run_id": ctx.run_id, "doc_id": doc_id, "agent": "vectorization", "purpose": "embedding",
        "provider": emb_provider, "model": "embedding-local", "prompt_tokens": total_chars // 4,
        "completion_tokens": 0, "total_tokens": total_chars // 4, "cost_usd": 0.0, "latency_ms": None,
        "success": 1, "error": None, "prompt_preview": None, "response_preview": None})
    return AgentResult(
        updates={"vectorization": {"n_chunks": len(ids), "collection": ctx.vs.collection.name,
                                   "embedding": emb_provider}},
        summary=f"Embedded {len(ids)} chunks (avg {total_chars // max(1, len(ids))} chars, contextual headers) "
                f"with '{emb_provider}' into collection '{ctx.vs.collection.name}'. "
                f"Collection now holds {ctx.vs.count():,} chunks.",
        details={"n_chunks": len(ids), "metadata_fields": list(base_meta), "example_chunk": texts[0][:800] if texts else None})
