"""Ingest & Process page: upload documents and watch every agent's progress and decision live."""
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from common import (ROOT, STEP_ICON, agent_label, decision_badge, dimension_bars, fmt_usd, gauge, get_settings,
                    get_store, neural_panel, status_key)
from clinready import config as cfg
from clinready.orchestrator import run_pipeline
from clinready.parsing import SUPPORTED

store = get_store()
settings = get_settings()

st.title("📤 Ingest & Process")
st.caption("Upload clinical trial documents in any supported format. Watch each agent work in real time; "
           "every step, LLM call and cost is recorded for the trace explorer and dashboards.")

provider = cfg.get(settings, "llm.provider")
st.info(f"Agents will run with LLM provider **{provider}**"
        + (" (deterministic heuristics, $0)." if provider == "offline" else
           f" — extraction: `{cfg.get(settings, 'agents.extraction.model')}`, "
           f"context judge: `{cfg.get(settings, 'agents.context_dq.model')}`."), icon="🤖")

col_up, col_demo = st.columns([2, 1])
with col_up:
    files = st.file_uploader("Clinical documents", type=[e.lstrip(".") for e in SUPPORTED], accept_multiple_files=True)
    go_btn = st.button("▶️ Run AI-readiness pipeline", type="primary", disabled=not files)
with col_demo:
    st.markdown("**No documents handy?**")
    samples = sorted((ROOT / "data" / "samples").glob("*.*"))
    st.caption(f"{len(samples)} synthetic demo files (clean, duplicates, bad OCR, truncated, PHI, slides). "
               "Generate with `python scripts/make_demo_docs.py`.")
    demo_btn = st.button("🧪 Process demo set", disabled=not samples)


def render_result(final: dict) -> None:
    """Render one pipeline result: gauge, dimension charts, neural panel, reasons, remediation and metadata."""
    status = final.get("final_status", "failed")
    if status == "failed":
        st.error(f"Pipeline failed: {final.get('error')}")
        return
    if status == "duplicate":
        reg = final["registry"]
        st.success(f"♻️ **Duplicate** of `{reg.get('match_filename')}` ({reg['match_doc_id']}, similarity "
                   f"{reg.get('similarity', 1):.0%}). Existing vectors reused — nothing re-embedded.")
        return
    rd = final["readiness"]
    a, b, c = st.columns([1, 1.2, 1.4])
    with a:
        st.plotly_chart(gauge(rd["score"], approve=rd["thresholds"]["approve"],
                              remediate=rd["thresholds"]["remediate"]), width="stretch",
                        key=f"g_{final['run_id']}")
        st.markdown(decision_badge(rd["decision"]))
        st.caption(f"Classic DQ {rd['classic_score']:.1f} · Context DQ {rd['context_score']:.1f} · "
                   f"Neural {rd['neural_score'] if rd.get('neural_score') is not None else '—'} · "
                   f"run cost {fmt_usd(store.run_cost(final['run_id']))}")
    with b:
        st.plotly_chart(dimension_bars(final["classic_dq"]["dimensions"], "Classic DQ dimensions"),
                        width="stretch", key=f"c_{final['run_id']}")
    with c:
        st.plotly_chart(dimension_bars(final["context_dq"]["criteria"], "Context DQ criteria"),
                        width="stretch", key=f"x_{final['run_id']}")
    neural_panel(final.get("neural_dq"), final["run_id"])
    st.markdown("**Why this decision**")
    for r in rd["reasons"]:
        st.markdown(f"- {r}")
    if rd.get("explanation"):
        st.markdown(f"> {rd['explanation']}")
    if rd.get("actions") and rd["decision"] != "approved":
        st.markdown("**Recommended remediation**")
        for act in rd["actions"]:
            st.markdown(f"1. {act}")
    with st.expander("Extracted business metadata & keywords"):
        meta = final["metadata"]
        ev = final.get("evidence") or {}
        st.dataframe(pd.DataFrame([{"field": k, "value": ", ".join(map(str, v)) if isinstance(v, list) else ("" if v is None else str(v)),
                                    "evidence": ev.get(k, "")} for k, v in meta.items()]),
                     hide_index=True, width="stretch")
        st.write("**Keywords:** " + ", ".join(map(str, final.get("keywords") or [])))
    issues = final["classic_dq"]["issues"] + final["context_dq"]["issues"]
    if issues:
        with st.expander(f"All issues found ({len(issues)})"):
            for i in issues:
                st.markdown(f"- {i}")


def process(path: Path, name: str) -> dict:
    """Run the pipeline on one file inside a live status box and store the result in the session."""
    with st.status(f"Processing **{name}**", expanded=True) as box:
        placeholders = {}

        def progress(agent, phase, res):
            if phase == "start":
                placeholders[agent] = st.empty()
                placeholders[agent].markdown(f"⏳ {agent_label(agent)} — working…")
            else:
                icon = STEP_ICON.get(res.status, "•")
                placeholders.setdefault(agent, st.empty()).markdown(f"{icon} **{agent_label(agent)}** — {res.summary}")

        final = run_pipeline(path, name, settings=settings, store=store, progress=progress)
        k = status_key(final.get("final_status"))
        box.update(label=f"{name} → {final.get('final_status', 'failed').upper()}",
                   state="error" if k == "failed" else "complete", expanded=False)
    st.session_state.setdefault("ingest_results", []).insert(0, final)
    st.session_state["last_run_id"] = final["run_id"]
    return final


if go_btn and files:
    for f in files:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / f.name
            p.write_bytes(f.getbuffer())
            process(p, f.name)
if demo_btn:
    for p in samples:
        process(p, p.name)

results = st.session_state.get("ingest_results", [])
if results:
    st.divider()
    st.subheader("Results this session")
    for final in results[:15]:
        title = f"{final.get('filename', '?')} — {final.get('final_status', 'failed').upper()}"
        rd = final.get("readiness") or {}
        if rd:
            title += f" ({rd.get('score')}/100)"
        with st.expander(title, expanded=final is results[0]):
            render_result(final)
            st.caption(f"Run `{final['run_id']}` · document `{final['doc_id']}` — open **🔍 Agent Trace Explorer** "
                       "for the full step-by-step trace.")
