"""Shared helpers for the Streamlit UI: cached resources, palette, chart defaults, small components."""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clinready import config as cfg  # noqa: E402
from clinready.agents.base import AGENT_INFO  # noqa: E402
from clinready.db import Store  # noqa: E402

# ---- palette (validated categorical order + reserved status colours) -------------------------------
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
STATUS = {"approved": "#0aac23", "remediate": "#fbb315", "rejected": "#dc3c3d", "duplicate": "#8a8a8a",
          "failed": "#5b5b5b", "processing": "#257de0"}
STATUS_ICON = {"approved": "✅", "remediate": "🟡", "rejected": "⛔", "duplicate": "♻️", "failed": "💥",
               "processing": "⏳"}
STEP_ICON = {"ok": "✅", "warning": "⚠️", "error": "❌", "skipped": "⏭️"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


@st.cache_resource
def get_store() -> Store:
    """Return the process-wide SQLite store (cached across Streamlit reruns)."""
    return Store()


def get_settings() -> dict:
    """Return the settings for this browser session, loading config/settings.yaml on first use."""
    if "settings" not in st.session_state:
        st.session_state.settings = cfg.load_settings()
    return st.session_state.settings


def reload_settings() -> dict:
    """Discard session edits and reload the settings from disk."""
    st.session_state.settings = cfg.load_settings()
    return st.session_state.settings


def status_key(decision: str | None) -> str:
    """Map a decision string (e.g. 'approved (manual)') to one of the status palette keys."""
    d = (decision or "").lower()
    for k in STATUS:
        if d.startswith(k):
            return k
    return "processing"


def decision_badge(decision: str | None) -> str:
    """Markdown badge (icon + upper-case label) for a decision."""
    k = status_key(decision)
    return f"{STATUS_ICON[k]} **{(decision or k).upper()}**"


def agent_label(name: str) -> str:
    """Icon + human-readable name of an agent."""
    info = AGENT_INFO.get(name, {})
    return f"{info.get('icon', '•')} {info.get('label', name)}"


def fmt_usd(x: float | None, digits: int = 4) -> str:
    """Format a dollar amount, or an em dash when missing."""
    if x is None or pd.isna(x):
        return "—"
    return f"${x:,.{digits}f}"


def fmt_ts(ts: float | None) -> str:
    """Format a UNIX timestamp as local date-time, or an em dash when missing."""
    if ts is None or pd.isna(ts):
        return "—"
    return dt.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def style_fig(fig: go.Figure, height: int = 320, legend: bool = True) -> go.Figure:
    """Apply the shared chart style (palette, fonts, gridlines, rounded bars) to a Plotly figure."""
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=8, r=8, t=36, b=8),
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color=INK),
        title_font=dict(size=14, color=INK), colorway=SERIES, showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(color=INK2)),
        hoverlabel=dict(bgcolor="white", font_color=INK, bordercolor=AXIS),
        bargap=0.25,
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, tickfont=dict(color=INK2), title_font=dict(color=INK2), zeroline=False)
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, tickfont=dict(color=INK2), title_font=dict(color=INK2), zeroline=False)
    fig.update_traces(selector=dict(type="bar"), marker_cornerradius=4, marker_line_width=0)
    return fig


def gauge(score: float | None, title: str = "AI-Readiness", approve: float = 75, remediate: float = 55) -> go.Figure:
    """Readiness gauge (0-100) coloured by decision band, with the approve threshold marked."""
    score = score or 0
    color = STATUS["approved"] if score >= approve else STATUS["remediate"] if score >= remediate else STATUS["rejected"]
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score, number={"suffix": "/100", "font": {"size": 30, "color": INK}},
        title={"text": title, "font": {"size": 13, "color": INK2}},
        gauge={"axis": {"range": [0, 100], "tickcolor": AXIS, "tickfont": {"color": INK2}},
               "bar": {"color": color, "thickness": 0.35},
               "steps": [{"range": [0, remediate], "color": "#fbe3e3"},
                         {"range": [remediate, approve], "color": "#fff3d6"},
                         {"range": [approve, 100], "color": "#e3f5e6"}],
               "threshold": {"line": {"color": INK, "width": 2}, "value": approve}}))
    fig.update_layout(height=210, margin=dict(l=20, r=20, t=40, b=0), font=dict(color=INK))
    return fig


def dimension_bars(dims: dict, title: str) -> go.Figure:
    """Horizontal bar chart of dimension scores coloured by decision band."""
    names = list(dims.keys())
    scores = [dims[n]["score"] for n in names]
    colors = [STATUS["approved"] if s >= 75 else STATUS["remediate"] if s >= 55 else STATUS["rejected"] for s in scores]
    hover = [f"<b>{n.replace('_', ' ')}</b><br>score {s:.0f}/100<br>weight {dims[n].get('weight', 0)}"
             for n, s in zip(names, scores)]
    fig = go.Figure(go.Bar(x=scores, y=[n.replace("_", " ") for n in names], orientation="h", marker_color=colors,
                           text=[f"{s:.0f}" for s in scores], textposition="outside", hovertext=hover,
                           hoverinfo="text", cliponaxis=False))
    fig.update_layout(title=title, xaxis=dict(range=[0, 108], title="score (0-100)"),
                      yaxis=dict(autorange="reversed"))
    return style_fig(fig, height=60 + 32 * len(names), legend=False)


def provider_badge(settings: dict) -> None:
    """Show the active LLM provider (and a missing-key warning) in the sidebar."""
    provider = cfg.get(settings, "llm.provider", "offline")
    if provider == "offline":
        st.sidebar.warning("LLM mode: **offline heuristics**\n\nSet a provider in ⚙️ Configuration to use real LLM agents.")
    else:
        key_ok = provider == "ollama" or bool(cfg.api_key_for(settings, provider))
        msg = f"LLM provider: **{provider}**"
        (st.sidebar.success if key_ok else st.sidebar.error)(msg + ("" if key_ok else " — API key missing!"))


def legend_caption() -> None:
    """Caption explaining the status icons used across the dashboards."""
    st.caption("Status key: ✅ approved (vectorized) · 🟡 remediate (human review) · ⛔ rejected · ♻️ duplicate (reused)")


DEFECT_COLORS = {"clean": STATUS["approved"], "ocr_noise": SERIES[1], "shuffled": SERIES[6], "phi": SERIES[7],
                 "fragment": SERIES[3]}


def neural_panel(neural: dict | None, key: str) -> None:
    """Show the neural classifier's verdict: chunk-class distribution + the most suspicious chunks."""
    if not neural:
        st.caption("🧪 Neural readiness classifier: not run (no trained model or disabled).")
        return
    st.markdown(f"**🧪 Neural readiness classifier** — score **{neural['score']:.1f}** · `{neural['model']}` on "
                f"{neural['device']} · {neural['chunks_scored']}/{neural['chunks_total']} chunks · "
                f"{neural['ms_per_chunk']} ms/chunk")
    dist = neural["distribution"]
    labels = [l for l in DEFECT_COLORS if l in dist]
    fig = go.Figure()
    for l in labels:  # one horizontal stacked bar, legend + direct labels
        fig.add_trace(go.Bar(x=[dist[l]], y=["chunks"], orientation="h", name=l, marker_color=DEFECT_COLORS[l],
                             text=[f"{l} {dist[l]}"], textposition="inside", insidetextanchor="middle",
                             hovertemplate=f"{l}: %{{x}} chunks<extra></extra>"))
    fig.update_layout(barmode="stack", yaxis=dict(visible=False), xaxis_title="sampled chunks by predicted class")
    st.plotly_chart(style_fig(fig, 150), width="stretch", key=f"neural_{key}")
    if neural.get("flagged"):
        with st.expander(f"Chunks flagged by the classifier ({len(neural['flagged'])})"):
            for f in neural["flagged"]:
                st.markdown(f"- **{f['predicted']}** (P(clean)={f['p_clean']}) · section *{f['section']}*")
                st.caption(f["excerpt"])
