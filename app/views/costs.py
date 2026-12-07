"""Agent Cost Monitoring page: spend, tokens, latency and failures per agent/model, dedup savings and budget projections."""
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import SERIES, agent_label, fmt_usd, get_settings, get_store, style_fig
from clinready.llm import price_for

store = get_store()
settings = get_settings()
st.title("💰 Agent Cost Monitoring")
st.caption("Every LLM and embedding call made by every agent is metered: tokens, latency, success and cost "
           "(computed from the pricing table in ⚙️ Configuration). Use this to compare models and plan budgets.")

calls = store.df("SELECT l.*, r.filename FROM llm_calls l LEFT JOIN runs r ON l.run_id = r.run_id")
if calls.empty:
    st.info("No agent calls recorded yet.")
    st.stop()
calls["dt"] = pd.to_datetime(calls.ts, unit="s")
calls["kind"] = calls.run_id.fillna("").str.startswith("chat").map({True: "RAG chat", False: "Pipeline"})

# ---- filters (one row) ----------------------------------------------------------------------------
f1, f2, f3, f4 = st.columns(4)
window = f1.selectbox("Time range", ["All time", "Last 24 hours", "Last 7 days", "Last 30 days"])
secs = {"Last 24 hours": 86400, "Last 7 days": 7 * 86400, "Last 30 days": 30 * 86400}.get(window)
if secs:
    calls = calls[calls.ts >= time.time() - secs]
providers = sorted(calls.provider.dropna().unique())
sel_p = f2.multiselect("Provider", providers, default=providers)
models = sorted(calls.model.dropna().unique())
sel_m = f3.multiselect("Model", models, default=models)
kind = f4.multiselect("Workload", ["Pipeline", "RAG chat"], default=["Pipeline", "RAG chat"])
calls = calls[calls.provider.isin(sel_p) & calls.model.isin(sel_m) & calls.kind.isin(kind)]
if calls.empty:
    st.warning("No calls match the filters.")
    st.stop()

llm = calls[calls.agent != "vectorization"]
savings = store.df("SELECT * FROM savings")
pipeline_runs = calls[calls.kind == "Pipeline"].groupby("run_id").cost_usd.sum()
chat_runs = calls[calls.kind == "RAG chat"].groupby("run_id").cost_usd.sum()

k = st.columns(4)
k[0].metric("Total spend", fmt_usd(calls.cost_usd.sum()))
k[1].metric("LLM calls", f"{len(llm):,}")
k[2].metric("Tokens (in / out)", f"{int(llm.prompt_tokens.sum()):,} / {int(llm.completion_tokens.sum()):,}")
k[3].metric("Failed calls", f"{(llm.success == 0).sum()} ({(llm.success == 0).mean():.1%})" if len(llm) else "0")
k = st.columns(4)
k[0].metric("Avg cost / document run", fmt_usd(pipeline_runs.mean() if len(pipeline_runs) else 0, 5))
k[1].metric("Avg cost / chat answer", fmt_usd(chat_runs.mean() if len(chat_runs) else 0, 5))
lat = llm.latency_ms.dropna()
k[2].metric("Latency p50 / p95", f"{lat.quantile(.5):.0f} / {lat.quantile(.95):.0f} ms" if len(lat) else "—")
k[3].metric("Saved by dedup", fmt_usd(savings.avoided_cost_usd.sum() if len(savings) else 0),
            help="Processing cost of the original document, avoided each time a duplicate was reused.")

# ---- insights --------------------------------------------------------------------------------------
st.subheader("💡 Insights")
ins = []
by_agent = calls.groupby("agent").cost_usd.sum().sort_values(ascending=False)
total = calls.cost_usd.sum()
if total > 0:
    top = by_agent.index[0]
    ins.append(f"**{agent_label(top)}** accounts for **{by_agent.iloc[0] / total:.0%}** of spend.")
    by_purpose_tokens = llm.groupby("agent").prompt_tokens.sum()
    if len(by_purpose_tokens):
        ins.append(f"Input tokens dominate cost drivers: {agent_label(by_purpose_tokens.idxmax())} sends the most "
                   f"context ({int(by_purpose_tokens.max()):,} tokens) — tune `excerpt_chars` / `sample_chunks` to trim it.")
else:
    ins.append("All recorded calls are **$0** (offline heuristics or local models). Switch to a hosted provider in "
               "⚙️ Configuration to see real spend; the token counts below are estimates.")
if len(llm) and (llm.success == 0).any():
    worst = llm[llm.success == 0].agent.value_counts().idxmax()
    ins.append(f"{(llm.success == 0).sum()} failed call(s), mostly from {agent_label(worst)} — check the trace for errors.")
if len(savings):
    ins.append(f"Deduplication avoided **{len(savings)}** re-processing run(s) and "
               f"**{int(savings.avoided_chunks.sum()):,}** re-embeddings.")
for i in ins:
    st.markdown(f"- {i}")

# ---- spend over time + by agent ------------------------------------------------------------------
l, r = st.columns(2)
with l:
    daily = calls.set_index("dt").groupby([pd.Grouper(freq="D"), "kind"]).cost_usd.sum().unstack(fill_value=0)
    fig = go.Figure()
    for i, col in enumerate(daily.columns):
        fig.add_trace(go.Bar(x=daily.index, y=daily[col], name=col, marker_color=SERIES[i],
                             hovertemplate="%{x|%b %d}: $%{y:.4f}<extra>" + col + "</extra>"))
    fig.update_layout(barmode="stack", title="Daily spend by workload", yaxis_title="USD")
    st.plotly_chart(style_fig(fig), width="stretch")
with r:
    agg = calls.groupby("agent").agg(cost=("cost_usd", "sum"), calls=("call_id", "count")).sort_values("cost")
    fig = go.Figure(go.Bar(x=agg.cost, y=[agent_label(a) for a in agg.index], orientation="h", marker_color=SERIES[0],
                           text=[fmt_usd(v) for v in agg.cost], textposition="outside", cliponaxis=False,
                           customdata=agg.calls, hovertemplate="%{y}<br>$%{x:.5f} over %{customdata} calls<extra></extra>"))
    fig.update_layout(title="Spend by agent", xaxis_title="USD")
    st.plotly_chart(style_fig(fig, legend=False), width="stretch")

l, r = st.columns(2)
with l:
    tok = llm.groupby("agent")[["prompt_tokens", "completion_tokens"]].sum()
    fig = go.Figure()
    fig.add_trace(go.Bar(y=[agent_label(a) for a in tok.index], x=tok.prompt_tokens, name="input tokens",
                         orientation="h", marker_color=SERIES[0]))
    fig.add_trace(go.Bar(y=[agent_label(a) for a in tok.index], x=tok.completion_tokens, name="output tokens",
                         orientation="h", marker_color=SERIES[1]))
    fig.update_layout(barmode="stack", title="Tokens by agent", xaxis_title="tokens")
    st.plotly_chart(style_fig(fig), width="stretch")
with r:
    perf = llm.groupby(["agent", "model"]).agg(calls=("call_id", "count"),
                                               p50_ms=("latency_ms", lambda s: s.quantile(.5)),
                                               p95_ms=("latency_ms", lambda s: s.quantile(.95)),
                                               avg_cost=("cost_usd", "mean"),
                                               failures=("success", lambda s: int((s == 0).sum()))).reset_index()
    perf["agent"] = perf.agent.map(agent_label)
    st.markdown("**Latency & reliability by agent / model**")
    st.dataframe(perf, hide_index=True, width="stretch",
                 column_config={"p50_ms": st.column_config.NumberColumn(format="%.0f"),
                                "p95_ms": st.column_config.NumberColumn(format="%.0f"),
                                "avg_cost": st.column_config.NumberColumn(format="$%.5f")})

# ---- what-if model comparison -------------------------------------------------------------------
st.subheader("🔁 What-if: the same workload on other models")
st.caption("Re-prices the recorded input/output tokens of the LLM agents under every model in the pricing table. "
           "Quality differences are not captured here — compare models with scripts/evaluate_gate.py.")
pin, pout = llm.prompt_tokens.sum(), llm.completion_tokens.sum()
whatif = []
for m in settings.get("pricing", {}):
    if m in ("default", "offline-heuristic", "embedding-local"):
        continue
    a, b = price_for(settings, m)
    whatif.append({"model": m, "input $/1M": a, "output $/1M": b, "cost of this workload": pin / 1e6 * a + pout / 1e6 * b})
wf = pd.DataFrame(whatif).sort_values("cost of this workload")
st.dataframe(wf, hide_index=True, width="stretch",
             column_config={"cost of this workload": st.column_config.NumberColumn(format="$%.4f"),
                            "input $/1M": st.column_config.NumberColumn(format="$%.2f"),
                            "output $/1M": st.column_config.NumberColumn(format="$%.2f")})

# ---- projection ------------------------------------------------------------------------------------
st.subheader("📈 Budget projection")
p1, p2, p3 = st.columns(3)
docs_m = p1.number_input("Documents per month", 0, 1_000_000, 500, step=50)
chats_m = p2.number_input("Chat questions per month", 0, 10_000_000, 5000, step=500)
dup_rate = p3.slider("Expected duplicate rate", 0, 90, 20, format="%d%%") / 100
per_doc = pipeline_runs.mean() if len(pipeline_runs) else 0
per_chat = chat_runs.mean() if len(chat_runs) else 0
gross = docs_m * per_doc + chats_m * per_chat
net = docs_m * (1 - dup_rate) * per_doc + chats_m * per_chat
c = st.columns(3)
c[0].metric("Projected monthly cost (with dedup)", fmt_usd(net, 2))
c[1].metric("Without dedup", fmt_usd(gross, 2))
c[2].metric("Monthly saving from shared registry", fmt_usd(gross - net, 2))
st.caption(f"Based on observed averages: {fmt_usd(per_doc, 5)} per document run, {fmt_usd(per_chat, 5)} per chat answer.")

# ---- per document + ledger -------------------------------------------------------------------------
l, r = st.columns(2)
with l:
    st.markdown("**Most expensive documents**")
    per = calls[calls.kind == "Pipeline"].groupby(["filename"]).agg(cost=("cost_usd", "sum"),
                                                                    tokens=("total_tokens", "sum"),
                                                                    calls=("call_id", "count"))
    st.dataframe(per.sort_values("cost", ascending=False).head(15).reset_index(), hide_index=True,
                 width="stretch", column_config={"cost": st.column_config.NumberColumn(format="$%.5f")})
with r:
    st.markdown("**Deduplication savings ledger**")
    if len(savings):
        sv = savings.copy()
        sv["when"] = pd.to_datetime(sv.ts, unit="s").dt.strftime("%Y-%m-%d %H:%M")
        st.dataframe(sv[["when", "doc_id", "reused_doc_id", "avoided_cost_usd", "avoided_chunks"]], hide_index=True,
                     width="stretch",
                     column_config={"avoided_cost_usd": st.column_config.NumberColumn(format="$%.5f")})
    else:
        st.caption("No duplicates reused yet.")

with st.expander("📒 Full call ledger"):
    led = calls[["dt", "kind", "agent", "purpose", "provider", "model", "prompt_tokens", "completion_tokens",
                 "cost_usd", "latency_ms", "success", "error", "filename"]].sort_values("dt", ascending=False)
    st.dataframe(led, hide_index=True, width="stretch")
    st.download_button("⬇️ Download ledger (CSV)", led.to_csv(index=False), "clinready_llm_calls.csv", "text/csv")
