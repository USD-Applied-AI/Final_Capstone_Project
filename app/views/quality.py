"""Data Quality Dashboard page: portfolio view of readiness scores, dimensions, recurring issues and section coverage."""
import re
from collections import Counter

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import SEQ_BLUE, STATUS, get_store, legend_caption, status_key, style_fig

store = get_store()
st.title("📊 Data Quality Dashboard")
st.caption("Portfolio view of AI-readiness across all assessed documents: where quality fails, which dimensions "
           "drive the decisions, and which issues recur.")

docs = store.list_documents()
docs = docs[docs.report_json.notna() & docs.readiness_score.notna()].copy() if not docs.empty else docs
if docs.empty:
    st.info("No assessed documents yet.")
    st.stop()

import json  # noqa: E402

docs["report"] = docs.report_json.map(json.loads)
docs["sk"] = docs.status.map(status_key)
types = ["(all)"] + sorted(docs.doc_type.dropna().unique())
sel = st.selectbox("Document type", types)
if sel != "(all)":
    docs = docs[docs.doc_type == sel]

c = st.columns(5)
c[0].metric("Assessed documents", len(docs))
c[1].metric("Approval rate", f"{(docs.sk == 'approved').mean():.0%}")
c[2].metric("Mean readiness", f"{docs.readiness_score.mean():.1f}")
c[3].metric("Mean classic DQ", f"{docs.classic_score.mean():.1f}")
c[4].metric("Mean context DQ", f"{docs.context_score.mean():.1f}")

# ---- rows: decision by type | classic vs context ------------------------------------------------
l, r = st.columns(2)
with l:
    ct = docs.groupby(["doc_type", "sk"]).size().unstack(fill_value=0)
    fig = go.Figure()
    for k in ("approved", "remediate", "rejected"):
        if k in ct:
            fig.add_trace(go.Bar(x=ct.index, y=ct[k], name=k, marker_color=STATUS[k],
                                 hovertemplate="%{x}: %{y} " + k + "<extra></extra>"))
    fig.update_layout(barmode="stack", title="Decisions by document type", yaxis_title="documents")
    st.plotly_chart(style_fig(fig), width="stretch")
with r:
    fig = go.Figure()
    for k in ("approved", "remediate", "rejected"):
        sub = docs[docs.sk == k]
        if len(sub):
            fig.add_trace(go.Scatter(x=sub.classic_score, y=sub.context_score, mode="markers", name=k,
                                     marker=dict(color=STATUS[k], size=10, line=dict(color="white", width=2)),
                                     text=sub.filename,
                                     hovertemplate="<b>%{text}</b><br>classic %{x:.1f}<br>context %{y:.1f}<extra></extra>"))
    fig.update_layout(title="Classic vs context quality", xaxis_title="classic DQ score", yaxis_title="context DQ score",
                      xaxis_range=[0, 102], yaxis_range=[0, 102])
    st.plotly_chart(style_fig(fig), width="stretch")
legend_caption()

# ---- heatmap of dimensions ------------------------------------------------------------------------
rows = []
for d in docs.itertuples():
    rep = d.report
    row = {"document": d.filename[:45]}
    for k, v in (rep.get("classic_dq") or {}).get("dimensions", {}).items():
        row[f"C·{k}"] = v["score"]
    for k, v in (rep.get("context_dq") or {}).get("criteria", {}).items():
        row[f"X·{k}"] = v["score"]
    if rep.get("neural_dq"):
        row["N·neural classifier"] = rep["neural_dq"]["score"]
    rows.append(row)
heat = pd.DataFrame(rows).set_index("document")
st.subheader("Dimension scores by document")
st.caption("C· = classic data-quality dimension, X· = context-quality criterion, N· = neural classifier. Darker = higher quality.")
fig = go.Figure(go.Heatmap(z=heat.values, x=[c.replace("_", " ") for c in heat.columns], y=heat.index,
                           colorscale=[[i / (len(SEQ_BLUE) - 1), c] for i, c in enumerate(SEQ_BLUE)],
                           zmin=0, zmax=100, xgap=2, ygap=2, colorbar=dict(title="score"),
                           hovertemplate="<b>%{y}</b><br>%{x}: %{z:.0f}<extra></extra>"))
fig.update_layout(xaxis=dict(tickangle=-35), yaxis=dict(autorange="reversed"))
st.plotly_chart(style_fig(fig, height=120 + 26 * len(heat), legend=False), width="stretch")

# ---- average per dimension + top issues --------------------------------------------------------
l, r = st.columns(2)
with l:
    means = heat.mean().sort_values()
    fig = go.Figure(go.Bar(x=means.values, y=[c.replace("_", " ") for c in means.index], orientation="h",
                           marker_color=SEQ_BLUE[4], text=[f"{v:.0f}" for v in means.values], textposition="outside",
                           cliponaxis=False, hovertemplate="%{y}: %{x:.1f}<extra></extra>"))
    fig.update_layout(title="Average score per dimension (weakest first)", xaxis_range=[0, 108])
    st.plotly_chart(style_fig(fig, height=80 + 24 * len(means), legend=False), width="stretch")
with r:
    cnt = Counter()
    for d in docs.itertuples():
        rep = d.report
        for i in (rep.get("classic_dq") or {}).get("issues", []) + (rep.get("context_dq") or {}).get("issues", []):
            key = re.sub(r"\d+(\.\d+)?%?", "#", i)[:110]  # group issues that differ only by numbers
            cnt[key] += 1
    st.markdown("**Most frequent issues**")
    st.dataframe(pd.DataFrame(cnt.most_common(20), columns=["issue (numbers masked)", "documents"]),
                 hide_index=True, width="stretch", height=420)

# ---- section coverage ------------------------------------------------------------------------------
st.subheader("Expected-section coverage")
cov_rows = []
for d in docs.itertuples():
    for s in ((d.report.get("context_dq") or {}).get("coverage") or {}).get("sections", []):
        cov_rows.append({"doc_type": d.doc_type, "section": s["section"], "found": s["found"]})
if cov_rows:
    cov = pd.DataFrame(cov_rows)
    pivot = (cov.assign(ok=cov.found.eq("heading")).groupby(["doc_type", "section"]).ok.mean().mul(100)
             .round(0).reset_index().rename(columns={"ok": "% of documents with section heading"}))
    st.dataframe(pivot, hide_index=True, width="stretch",
                 column_config={"% of documents with section heading": st.column_config.ProgressColumn(
                     min_value=0, max_value=100, format="%.0f%%")})
