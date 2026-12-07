"""Overview page: headline KPIs, pipeline diagram, readiness distribution and recent activity."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import STATUS, decision_badge, fmt_ts, fmt_usd, get_store, legend_caption, status_key, style_fig

store = get_store()
st.title("🧪 ClinReady — AI-Readiness Gateway")
st.caption("Every clinical trial document passes through a multi-agent pipeline that checks whether it is "
           "AI-ready *before* it is vectorized. Approved documents land once in a shared vector database "
           "that every team can reuse.")

docs = store.list_documents()
calls = store.df("SELECT agent, cost_usd, total_tokens FROM llm_calls")
savings = store.df("SELECT avoided_cost_usd, avoided_chunks FROM savings")

n = len(docs)
by = docs["status"].map(status_key).value_counts() if n else pd.Series(dtype=int)
c = st.columns(6)
c[0].metric("Documents processed", n)
c[1].metric("✅ Approved", int(by.get("approved", 0)))
c[2].metric("🟡 Needs review", int(by.get("remediate", 0)))
c[3].metric("⛔ Rejected", int(by.get("rejected", 0)))
c[4].metric("♻️ Duplicates reused", int(by.get("duplicate", 0)))
scored = docs.dropna(subset=["readiness_score"]) if n else docs
c[5].metric("Avg readiness", f"{scored['readiness_score'].mean():.1f}" if len(scored) else "—")

c = st.columns(4)
c[0].metric("Total LLM spend", fmt_usd(calls["cost_usd"].sum() if len(calls) else 0))
c[1].metric("Tokens processed", f"{int(calls['total_tokens'].sum()) if len(calls) else 0:,}")
c[2].metric("Re-processing cost avoided", fmt_usd(savings["avoided_cost_usd"].sum() if len(savings) else 0))
c[3].metric("Re-embeddings avoided", f"{int(savings['avoided_chunks'].sum()) if len(savings) else 0:,} chunks")

st.divider()
left, right = st.columns([1.15, 1])
with left:
    st.subheader("How the pipeline works")
    st.graphviz_chart("""
    digraph G {
      rankdir=LR; bgcolor="transparent";
      node [shape=box, style="rounded,filled", fillcolor="#f6f8fb", color="#c2c2c2", fontname="Segoe UI", fontsize=10];
      edge [color="#8a8a8a", fontname="Segoe UI", fontsize=8];
      U [label="📄 Upload\\nPDF / DOCX / PPTX / TXT", fillcolor="#ffffff"];
      R [label="🗂️ Registry\\n(exact fingerprint)"];
      I [label="📥 Ingestion\\n(parse, sections)"];
      D [label="🧬 Near-duplicate\\n(MinHash)"];
      E [label="🏷️ Metadata\\nextraction (LLM)"];
      C [label="📏 Classic DQ\\n8 dimensions"];
      X [label="🧠 Context DQ\\nLLM-as-judge"];
      S [label="⚖️ Readiness\\nscoring"];
      V [label="🧊 Vectorize\\n→ shared vector DB", fillcolor="#e3f5e6"];
      H [label="🟡 Human review\\nqueue", fillcolor="#fff3d6"];
      J [label="⛔ Rejected", fillcolor="#fbe3e3"];
      Q [label="♻️ Reuse existing\\nvectors", fillcolor="#eeeeee"];
      U -> R -> I -> D -> E -> C -> X -> S;
      S -> V [label="approve"]; S -> H [label="remediate"]; S -> J [label="reject"];
      R -> Q [label="exact dup", style=dashed]; D -> Q [label="near dup", style=dashed];
      H -> V [label="reviewer approves", style=dashed];
    }""", width="stretch")
with right:
    st.subheader("Readiness of processed documents")
    if len(scored):
        fig = go.Figure()
        for k in ("approved", "remediate", "rejected"):
            sub = scored[scored["status"].map(status_key) == k]
            if len(sub):
                fig.add_trace(go.Histogram(x=sub["readiness_score"], name=k, marker_color=STATUS[k],
                                           xbins=dict(start=0, end=100, size=5),
                                           hovertemplate="score %{x}<br>%{y} docs<extra>" + k + "</extra>"))
        fig.update_layout(barmode="stack", xaxis_title="AI-Readiness Score", yaxis_title="documents",
                          xaxis_range=[0, 100])
        st.plotly_chart(style_fig(fig, 300), width="stretch")
        legend_caption()
    else:
        st.info("No documents yet — go to **📤 Ingest & Process** to upload documents or run the demo set.")

st.subheader("Recent activity")
if n:
    recent = docs.head(10).copy()
    recent["decision"] = recent["decision"].map(lambda d: decision_badge(d).replace("**", ""))
    recent["when"] = recent["updated_at"].map(fmt_ts)
    st.dataframe(recent[["when", "filename", "doc_type", "nct_id", "decision", "readiness_score", "n_chunks"]],
                 hide_index=True, width="stretch",
                 column_config={"readiness_score": st.column_config.ProgressColumn(
                     "readiness", min_value=0, max_value=100, format="%.1f")})
