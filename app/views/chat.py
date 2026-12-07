"""RAG Assistant page: chat with the shared knowledge base, with retrieval filters and cited sources."""
import streamlit as st

from common import fmt_usd, get_settings, get_store
from clinready import config as cfg
from clinready.rag import ask
from clinready.vectorstore import VectorStore

store = get_store()
settings = get_settings()
st.title("💬 RAG Assistant")
st.caption("Ask questions across every approved clinical document. Answers cite the passages they use; "
           "each passage shows its source document and AI-readiness score.")


@st.cache_resource
def vector_store(path: str, embedding: str) -> VectorStore:
    """Open the shared vector store once per path/embedding combination."""
    return VectorStore(settings)


vs = vector_store(cfg.get(settings, "vectorstore.path"), cfg.get(settings, "embedding.provider"))
docs = store.df("SELECT DISTINCT doc_type, nct_id FROM documents WHERE vectorized=1")

with st.expander("🔎 Retrieval filters", expanded=False):
    c1, c2, c3, c4 = st.columns(4)
    dtype = c1.selectbox("Document type", ["(any)"] + sorted(docs.doc_type.dropna().unique().tolist()))
    nct = c2.selectbox("Trial (NCT)", ["(any)"] + sorted(docs.nct_id.dropna().unique().tolist()))
    min_ready = c3.slider("Min readiness score", 0, 100, int(cfg.get(settings, "rag.min_readiness", 0)))
    top_k = c4.slider("Passages (top-k)", 2, 15, int(cfg.get(settings, "rag.top_k", 6)))
    auto = st.toggle("Let the query-planner agent infer filters from the question", value=True)
st.caption(f"Knowledge base: **{vs.count():,} chunks** from **{len(docs)}** vectorized document(s) · "
           f"answer model: `{settings['agents']['rag_chat']['model'] if settings['llm']['provider'] != 'offline' else 'offline'}`")

if "chat" not in st.session_state:
    st.session_state.chat = []
if st.button("🧹 New conversation"):
    st.session_state.chat = []

for m in st.session_state.chat:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander(f"📎 {len(m['sources'])} source passages · {m.get('meta', '')}"):
                for i, s in enumerate(m["sources"], start=1):
                    md = s["metadata"]
                    st.markdown(f"**[{i}]** `{md.get('filename')}` · {md.get('doc_type')} · {md.get('nct_id')} · "
                                f"section *{md.get('section', '')[:60]}* · readiness **{md.get('readiness_score', 0):.0f}** · "
                                f"distance {s.get('distance', 0):.3f}")
                    st.caption(s["text"][:600])

q = st.chat_input("e.g. What are the exclusion criteria of NCT09990001?")
if q:
    st.session_state.chat.append({"role": "user", "content": q})
    filters = {"doc_type": None if dtype == "(any)" else dtype, "nct_id": None if nct == "(any)" else nct,
               "min_readiness": min_ready or None}
    with st.spinner("Planning → retrieving → answering…"):
        res = ask(q, settings=settings, store=store, vectorstore=vs, filters={k: v for k, v in filters.items() if v},
                  top_k=top_k, history=st.session_state.chat[:-1], auto_filters=auto)
    usage = res.get("usage") or {}
    meta = (f"{res['latency_ms']:.0f} ms · {usage.get('model', '')} · {fmt_usd(usage.get('cost_usd', 0), 5)} · "
            f"plan: {res['plan']}")
    st.session_state.chat.append({"role": "assistant", "content": res["answer"], "sources": res["sources"], "meta": meta})
    st.rerun()
