"""ClinReady Streamlit entry point.  Run:  streamlit run app/app.py"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import get_settings, provider_badge  # noqa: E402

st.set_page_config(page_title="ClinReady", page_icon="🧪", layout="wide")

pages = {
    "Gateway": [
        st.Page("views/overview.py", title="Overview", icon="🏠", default=True),
        st.Page("views/ingest.py", title="Ingest & Process", icon="📤"),
        st.Page("views/trace.py", title="Agent Trace Explorer", icon="🔍"),
        st.Page("views/registry.py", title="Document Registry & Review", icon="📚"),
    ],
    "Use the knowledge base": [
        st.Page("views/chat.py", title="RAG Assistant", icon="💬"),
    ],
    "Dashboards": [
        st.Page("views/quality.py", title="Data Quality Dashboard", icon="📊"),
        st.Page("views/costs.py", title="Agent Cost Monitoring", icon="💰"),
    ],
    "Admin": [
        st.Page("views/settings.py", title="Configuration & Agents", icon="⚙️"),
    ],
}

st.sidebar.markdown("## 🧪 ClinReady")
st.sidebar.caption("Agentic AI-readiness gateway for clinical trial document RAG")
provider_badge(get_settings())
st.navigation(pages).run()
