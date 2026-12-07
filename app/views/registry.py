"""Document Registry & Review page: shared registry, human review queue, per-document report and admin actions."""
from pathlib import Path

import pandas as pd
import streamlit as st

from common import (decision_badge, dimension_bars, fmt_ts, fmt_usd, gauge, get_settings, get_store, neural_panel,
                    status_key)
from clinready.orchestrator import (UPLOAD_DIR, approve_and_vectorize, delete_document, reject_document,
                                    run_pipeline)
from clinready.vectorstore import VectorStore

store = get_store()
settings = get_settings()
st.title("📚 Document Registry & Review")
st.caption("The single shared registry of every document seen by the gateway — its fingerprint, metadata, "
           "readiness report and vectorization status. Teams reuse what is here instead of re-processing.")

docs = store.list_documents()
if docs.empty:
    st.info("Registry is empty.")
    st.stop()
docs["status_key"] = docs["status"].map(status_key)

tab_all, tab_queue, tab_detail = st.tabs(["All documents", f"🟡 Review queue ({(docs.status_key == 'remediate').sum()})",
                                          "Document detail"])

with tab_all:
    f1, f2, f3, f4 = st.columns(4)
    sel_status = f1.multiselect("Status", sorted(docs.status_key.unique()), default=sorted(docs.status_key.unique()))
    sel_type = f2.multiselect("Document type", sorted(docs.doc_type.dropna().unique()))
    nct = f3.text_input("NCT ID contains")
    min_score = f4.slider("Min readiness", 0, 100, 0)
    view = docs[docs.status_key.isin(sel_status)]
    if sel_type:
        view = view[view.doc_type.isin(sel_type)]
    if nct:
        view = view[view.nct_id.fillna("").str.contains(nct.strip(), case=False)]
    if min_score:
        view = view[view.readiness_score.fillna(0) >= min_score]
    show = view.copy()
    show["decision"] = show["decision"].map(lambda d: decision_badge(d).replace("**", ""))
    show["updated"] = show["updated_at"].map(fmt_ts)
    show["vectorized"] = show["vectorized"].astype(bool)
    st.dataframe(show[["updated", "doc_id", "filename", "file_type", "doc_type", "nct_id", "decision", "readiness_score",
                       "classic_score", "context_score", "pages", "n_chunks", "vectorized", "duplicate_of"]],
                 hide_index=True, width="stretch",
                 column_config={"readiness_score": st.column_config.ProgressColumn("readiness", min_value=0,
                                                                                   max_value=100, format="%.1f")})
    st.download_button("⬇️ Export registry (CSV)", show.drop(columns=["minhash", "report_json"], errors="ignore")
                       .to_csv(index=False), "clinready_registry.csv", "text/csv")

with tab_queue:
    queue = docs[docs.status_key == "remediate"]
    if queue.empty:
        st.success("No documents waiting for review.")
    for d in queue.itertuples():
        doc = store.get_document(d.doc_id)
        rd = doc["report"].get("readiness", {})
        with st.container(border=True):
            st.markdown(f"**{d.filename}** · `{d.doc_id}` · {d.doc_type or '?'} · {d.nct_id or 'no NCT'} · "
                        f"score **{d.readiness_score:.1f}**")
            for r in rd.get("reasons", []):
                st.markdown(f"- {r}")
            if rd.get("actions"):
                st.caption("Recommended: " + " | ".join(rd["actions"][:3]))
            note = st.text_input("Reviewer note", key=f"note_{d.doc_id}",
                                 placeholder="e.g. PHI is synthetic test data; OCR checked manually")
            b1, b2 = st.columns(2)
            if b1.button("✅ Approve & vectorize", key=f"ap_{d.doc_id}", type="primary"):
                with st.spinner("Vectorizing…"):
                    res = approve_and_vectorize(d.doc_id, note, settings=settings, store=store)
                st.success(f"Vectorized {res['vectorization']['n_chunks']} chunks.")
                st.rerun()
            if b2.button("⛔ Reject", key=f"rj_{d.doc_id}"):
                reject_document(d.doc_id, note, store=store)
                st.rerun()

with tab_detail:
    options = docs.doc_id.tolist()
    doc_id = st.selectbox("Document", options, key="detail_doc",
                          format_func=lambda i: f"{docs.set_index('doc_id').loc[i, 'filename']} ({i})")
    doc = store.get_document(doc_id)
    rep = doc["report"]
    rd = rep.get("readiness", {})
    st.markdown(f"### {doc['filename']}")
    st.markdown(f"{decision_badge(doc['decision'])} · type **{doc.get('doc_type') or '?'}** · "
                f"**{doc.get('nct_id') or 'no NCT'}** · {doc.get('pages') or '?'} pages · "
                f"{doc.get('n_chunks') or 0} chunks · processing cost {fmt_usd(store.doc_processing_cost(doc_id))}")
    if doc.get("duplicate_of"):
        st.info(f"Duplicate of `{doc['duplicate_of']}` — vectors reused.")
    if doc.get("supersedes"):
        st.info(f"Possible new version of `{doc['supersedes']}`.")
    if doc.get("reviewer_note"):
        st.caption(f"Reviewer note: {doc['reviewer_note']}")
    if rd:
        a, b, c = st.columns([1, 1.2, 1.4])
        a.plotly_chart(gauge(rd.get("score"), approve=rd["thresholds"]["approve"], remediate=rd["thresholds"]["remediate"]),
                       width="stretch")
        if rep.get("classic_dq"):
            b.plotly_chart(dimension_bars(rep["classic_dq"]["dimensions"], "Classic DQ"), width="stretch")
        if rep.get("context_dq"):
            c.plotly_chart(dimension_bars(rep["context_dq"]["criteria"], "Context DQ"), width="stretch")
        neural_panel(rep.get("neural_dq"), doc_id)
        t1, t2, t3, t4 = st.tabs(["Decision & actions", "Metadata", "Issues", "Chunks in vector DB"])
        with t1:
            for r in rd.get("reasons", []):
                st.markdown(f"- {r}")
            if rd.get("explanation"):
                st.markdown(f"> {rd['explanation']}")
            for act in rd.get("actions") or []:
                st.markdown(f"1. {act}")
        with t2:
            meta = rep.get("metadata", {})
            ev = rep.get("evidence") or {}
            st.dataframe(pd.DataFrame([{"field": k, "value": ", ".join(map(str, v)) if isinstance(v, list) else ("" if v is None else str(v)),
                                        "evidence": ev.get(k, "")} for k, v in meta.items()]),
                         hide_index=True, width="stretch")
            st.write("**Keywords:** " + ", ".join(map(str, rep.get("keywords") or [])))
            st.json(rep.get("parse_stats", {}), expanded=False)
        with t3:
            for i in (rep.get("classic_dq", {}).get("issues", []) + rep.get("context_dq", {}).get("issues", [])):
                st.markdown(f"- {i}")
        with t4:
            if doc.get("vectorized"):
                chunks = VectorStore(settings).get_document_chunks(doc_id, limit=50)
                st.caption(f"Showing {len(chunks)} of {doc.get('n_chunks')} chunks")
                for ch in chunks[:50]:
                    with st.expander(f"#{ch['metadata'].get('chunk_index')} · {ch['metadata'].get('section', '')[:80]}"):
                        st.text(ch["text"])
            else:
                st.info("Not vectorized.")

    st.divider()
    c1, c2 = st.columns(2)
    uploads = list(UPLOAD_DIR.glob(f"{doc_id}_*"))
    if c1.button("🔁 Re-run pipeline with current configuration", disabled=not uploads):
        delete_document(doc_id, settings=settings, store=store)
        with st.spinner("Re-processing…"):
            final = run_pipeline(uploads[0], doc["filename"], settings=settings, store=store)
        uploads[0].unlink(missing_ok=True)
        st.success(f"Re-processed → {final.get('final_status')}")
        st.rerun()
    with c2.popover("🗑️ Delete document"):
        st.write("Removes the registry entry and its vectors. This cannot be undone.")
        if st.button("Confirm delete", type="primary"):
            delete_document(doc_id, settings=settings, store=store)
            for u in uploads:
                Path(u).unlink(missing_ok=True)
            st.rerun()
