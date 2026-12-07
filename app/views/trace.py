"""Agent Trace Explorer page: path through the agent graph, timeline, step outputs, LLM calls and config snapshot."""
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (SERIES, STEP_ICON, agent_label, decision_badge, fmt_ts, fmt_usd, get_store, style_fig)
from clinready.agents.base import AGENT_INFO
from clinready.orchestrator import PIPELINE_ORDER

store = get_store()
st.title("🔍 Agent Trace Explorer")
st.caption("Full transparency: which agents ran, in what order, what each decided, which LLM calls they made, "
           "with what prompt, model, tokens, latency and cost — plus the exact configuration used for the run.")

runs = store.df("SELECT r.*, COALESCE(SUM(l.cost_usd),0) AS cost, COUNT(l.call_id) AS llm_calls, "
                "COALESCE(SUM(l.total_tokens),0) AS tokens FROM runs r LEFT JOIN llm_calls l ON l.run_id=r.run_id "
                "GROUP BY r.run_id ORDER BY r.started_at DESC")
if runs.empty:
    st.info("No pipeline runs yet.")
    st.stop()

labels = {r.run_id: f"{fmt_ts(r.started_at)} · {r.filename} → {str(r.decision or r.status).upper()}"
          for r in runs.itertuples()}
default = st.session_state.get("last_run_id")
ids = list(labels)
run_id = st.selectbox("Pipeline run", ids, index=ids.index(default) if default in ids else 0,
                      format_func=labels.get)
run = runs[runs.run_id == run_id].iloc[0]
steps = store.run_steps(run_id)
calls = store.df("SELECT * FROM llm_calls WHERE run_id=? ORDER BY ts", (run_id,))

c = st.columns(6)
c[0].markdown(f"**Decision**<br>{decision_badge(run.decision or run.status)}", unsafe_allow_html=True)
c[1].metric("Duration", f"{(run.duration_ms or 0) / 1000:.1f} s")
c[2].metric("Agents executed", len(steps))
c[3].metric("LLM calls", int(run.llm_calls))
c[4].metric("Tokens", f"{int(run.tokens):,}")
c[5].metric("Run cost", fmt_usd(run.cost))
if run.error:
    st.error(run.error)

# --- path through the graph ---------------------------------------------------------------------
st.subheader("Decision path through the agent graph")
ran = {s["agent"]: s["status"] for s in steps}
fill = {"ok": "#e3f5e6", "warning": "#fff3d6", "error": "#fbe3e3"}
nodes = []
for a in PIPELINE_ORDER:
    info = AGENT_INFO.get(a, {})
    style = f'fillcolor="{fill.get(ran.get(a), "#f2f2f2")}"' + ("" if a in ran else ', fontcolor="#9c9c9c", style="rounded,filled,dashed"')
    nodes.append(f'{a} [label="{info.get("icon", "")} {info.get("label", a)}", {style}];')
edges = [("registry", "ingestion"), ("registry", "reuse"), ("ingestion", "dedup"), ("dedup", "extraction"),
         ("dedup", "reuse"), ("extraction", "classic_dq"), ("classic_dq", "context_dq"), ("context_dq", "neural_dq"), ("neural_dq", "scoring"),
         ("scoring", "vectorization"), ("scoring", "finalize"), ("vectorization", "finalize"), ("reuse", "finalize")]
order = [s["agent"] for s in steps]
taken = set(zip(order, order[1:]))
edge_txt = [f'{a} -> {b} [color="{"#257de0" if (a, b) in taken else "#d0d0d0"}", penwidth={2.2 if (a, b) in taken else 1}];'
            for a, b in edges]
st.graphviz_chart("digraph G { rankdir=LR; bgcolor=transparent; node [shape=box, style=\"rounded,filled\", "
                  "color=\"#c2c2c2\", fontname=\"Segoe UI\", fontsize=10];" + "".join(nodes) + "".join(edge_txt) + "}",
                  width="stretch")
st.caption("Blue arrows = path taken. Green = ok, amber = warning, red = error, dashed = not executed.")

# --- timeline -----------------------------------------------------------------------------------
if steps:
    t0 = min(s["started_at"] for s in steps)
    fig = go.Figure()
    for i, s in enumerate(steps):
        fig.add_trace(go.Bar(
            y=[agent_label(s["agent"])], x=[max(s["duration_ms"], 5)], base=[(s["started_at"] - t0) * 1000],
            orientation="h", marker_color=SERIES[0] if s["status"] == "ok" else "#fbb315" if s["status"] == "warning" else "#dc3c3d",
            hovertemplate=f"<b>{agent_label(s['agent'])}</b><br>start +%{{base:.0f}} ms<br>duration {s['duration_ms']:.0f} ms<extra></extra>",
            showlegend=False))
    fig.update_layout(title="Agent timeline", xaxis_title="milliseconds since run start", yaxis=dict(autorange="reversed"))
    st.plotly_chart(style_fig(fig, 60 + 34 * len(steps), legend=False), width="stretch")

# --- step details -------------------------------------------------------------------------------
st.subheader("Step-by-step trace")
for s in steps:
    agent_calls = calls[calls.agent == s["agent"]] if not calls.empty else calls
    cost = agent_calls["cost_usd"].sum() if len(agent_calls) else 0
    head = (f"{STEP_ICON.get(s['status'], '•')} {s['seq']}. {agent_label(s['agent'])} — "
            f"{s['duration_ms']:.0f} ms" + (f" · {len(agent_calls)} LLM call(s) · {fmt_usd(cost)}" if len(agent_calls) else ""))
    with st.expander(head, expanded=s["status"] in ("error",)):
        st.markdown(f"_{AGENT_INFO.get(s['agent'], {}).get('role', '')}_")
        st.markdown(f"**Result:** {s['summary']}")
        d = s["details"]
        if s["agent"] in ("classic_dq",) and "dimensions" in d:
            st.dataframe(pd.DataFrame([{"dimension": k, "score": v["score"], "weight": v["weight"],
                                        "issues": "; ".join(v["issues"])} for k, v in d["dimensions"].items()]),
                         hide_index=True, width="stretch")
        elif s["agent"] == "context_dq" and "criteria" in d:
            st.dataframe(pd.DataFrame([{"criterion": k, "score": v["score"], "weight": v["weight"],
                                        "judge's reason": v.get("reason", "")} for k, v in d["criteria"].items()]),
                         hide_index=True, width="stretch")
            st.markdown("**Section coverage**")
            st.dataframe(pd.DataFrame(d["coverage"].get("sections", [])), hide_index=True, width="stretch")
        elif s["agent"] == "extraction" and "metadata" in d:
            st.dataframe(pd.DataFrame([{"field": k, "value": json.dumps(v) if isinstance(v, (list, dict)) else ("" if v is None else str(v)),
                                        "evidence": (d.get("evidence") or {}).get(k, "")}
                                       for k, v in d["metadata"].items()]), hide_index=True, width="stretch")
        with st.popover("Raw step output (JSON)"):
            st.json(d, expanded=False)
        for c_ in agent_calls.itertuples():
            st.markdown(f"**LLM call** · `{c_.model}` via {c_.provider} · purpose `{c_.purpose}` · "
                        f"{c_.prompt_tokens:,} in / {c_.completion_tokens:,} out tokens · "
                        f"{(c_.latency_ms or 0):.0f} ms · {fmt_usd(c_.cost_usd, 5)}"
                        + ("" if c_.success else f" · ❌ {c_.error}"))
            if c_.prompt_preview:
                t1, t2 = st.tabs(["Prompt", "Response"])
                t1.code(c_.prompt_preview, language="markdown")
                t2.code(c_.response_preview or "", language="json")

with st.expander("⚙️ Configuration snapshot used for this run"):
    try:
        st.json(json.loads(run.config_json or "{}"), expanded=False)
    except json.JSONDecodeError:
        st.write(run.config_json)
