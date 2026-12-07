"""Configuration & Agents page: LLM provider and models, scoring rules, pricing, agent catalogue and data reset."""
import copy
import os
import shutil

import pandas as pd
import streamlit as st

from common import ROOT, get_settings, reload_settings
from clinready import config as cfg
from clinready import prompts
from clinready.agents.base import AGENT_INFO
from clinready.llm import LLMClient

st.title("⚙️ Configuration & Agents")
st.caption("Everything that shapes a decision is configurable here and is snapshotted with every run, so each "
           "result in the trace explorer is reproducible.")

s = copy.deepcopy(get_settings())
tab_llm, tab_rules, tab_price, tab_agents, tab_admin = st.tabs(
    ["🤖 LLM provider & models", "⚖️ Scoring rules & weights", "💲 Pricing", "🧩 Agent catalog", "🛠️ Admin"])

with tab_llm:
    providers = ["offline", "groq", "ollama", "openai_compatible"]
    s["llm"]["provider"] = st.selectbox("LLM provider", providers, index=providers.index(s["llm"]["provider"]),
                                        help="offline = deterministic heuristics (no LLM). Groq / Ollama / any "
                                             "OpenAI-compatible endpoint serve open-source models.")
    p = s["llm"]["provider"]
    if p != "offline":
        pc = s["llm"]["providers"][p]
        c1, c2 = st.columns(2)
        pc["base_url"] = c1.text_input("Base URL", pc["base_url"])
        pc["api_key_env"] = c2.text_input("API key environment variable", pc.get("api_key_env", ""))
        if pc["api_key_env"]:
            have = bool(os.environ.get(pc["api_key_env"]))
            st.markdown(f"API key `{pc['api_key_env']}`: " + ("✅ found in environment" if have else "❌ not set"))
            key = st.text_input("Set API key", type="password",
                                help="Stored in this app session's environment only. Tick the box to also save it "
                                     "to the local .env file (git-ignored).")
            save_env = st.checkbox("Also save to local .env file")
            if st.button("Use this key") and key:
                os.environ[pc["api_key_env"]] = key
                if save_env:
                    env = ROOT / ".env"
                    lines = [l for l in (env.read_text().splitlines() if env.exists() else [])
                             if not l.startswith(pc["api_key_env"] + "=")]
                    env.write_text("\n".join(lines + [f"{pc['api_key_env']}={key}"]) + "\n")
                st.success("Key set.")
    c1, c2, c3 = st.columns(3)
    s["llm"]["temperature"] = c1.number_input("Temperature", 0.0, 2.0, float(s["llm"]["temperature"]), 0.1)
    s["llm"]["timeout_seconds"] = c2.number_input("Timeout (s)", 5, 600, int(s["llm"]["timeout_seconds"]))
    s["llm"]["max_retries"] = c3.number_input("Max retries", 0, 10, int(s["llm"]["max_retries"]))

    st.markdown("#### Model per agent")
    st.caption("Pick a model for each LLM-powered agent — e.g. a large model for extraction and judging, a small "
               "one for remediation advice — then compare quality and cost in the dashboards.")
    known = [m for m in s["pricing"] if m not in ("default", "offline-heuristic", "embedding-local")]
    for agent, conf in s["agents"].items():
        label = AGENT_INFO.get(agent, {}).get("label", agent.replace("_", " ").title())
        c1, c2, c3, c4 = st.columns([2, 2, 1, 1])
        opts = known + ([conf["model"]] if conf["model"] not in known else []) + ["(custom)"]
        choice = c1.selectbox(label, opts, index=opts.index(conf["model"]), key=f"m_{agent}")
        conf["model"] = c2.text_input("custom model id", conf["model"], key=f"cm_{agent}") if choice == "(custom)" else choice
        conf["max_tokens"] = c3.number_input("max tokens", 64, 32000, int(conf["max_tokens"]), key=f"mt_{agent}")
        conf["enabled"] = c4.toggle("use LLM", conf.get("enabled", True), key=f"en_{agent}",
                                    help="Off = this agent uses its deterministic fallback even when a provider is set.")
    s["embedding"]["provider"] = st.selectbox(
        "Embedding model", ["chroma_default", "hash"], index=["chroma_default", "hash"].index(s["embedding"]["provider"]),
        help="chroma_default = all-MiniLM-L6-v2 run locally. Changing it requires re-vectorizing (Admin → reset).")

with tab_rules:
    st.markdown("#### Decision thresholds")
    sc = s["scoring"]
    c1, c2, c3 = st.columns(3)
    sc["approve_threshold"] = c1.slider("Approve at score ≥", 0, 100, int(sc["approve_threshold"]))
    sc["remediate_threshold"] = c2.slider("Remediate (human review) at score ≥", 0, 100, int(sc["remediate_threshold"]))
    sc["min_text_chars"] = c3.number_input("Hard reject below N characters", 0, 1_000_000, int(sc["min_text_chars"]))
    c1, c2, c3 = st.columns(3)
    sc["block_on_high_risk_phi"] = c1.toggle("High-risk PHI blocks auto-approval", sc["block_on_high_risk_phi"])
    sc["min_text_integrity"] = c2.slider("Min text integrity for auto-approval", 0, 100, int(sc.get("min_text_integrity", 50)))
    sc["neural_max_defect_share"] = c3.slider("Hold if neural classifier flags > share of chunks", 0.0, 1.0,
                                              float(sc.get("neural_max_defect_share", 0.5)), 0.05)
    st.markdown("#### Score weights (normalised by their sum)")
    c1, c2, c3 = st.columns(3)
    sc["classic_weight"] = c1.number_input("Classic DQ weight", 0.0, 1.0, float(sc["classic_weight"]), 0.05)
    sc["context_weight"] = c2.number_input("Context DQ (LLM judge) weight", 0.0, 1.0, float(sc["context_weight"]), 0.05)
    sc["neural_weight"] = c3.number_input("Neural classifier weight", 0.0, 1.0, float(sc.get("neural_weight", 0.3)), 0.05)
    st.markdown("#### Neural readiness classifier")
    nd = s.setdefault("neural_dq", {"enabled": True, "model_path": "models/readiness_classifier", "max_chunks": 48, "device": "auto"})
    models_dir = ROOT / "models"
    trained = sorted(str(p.relative_to(ROOT)).replace("\\", "/") for p in models_dir.glob("*")
                     if p.is_dir() and (any(p.glob("*.safetensors")) or (p / "model.joblib").exists())) if models_dir.exists() else []
    c1, c2, c3, c4 = st.columns([1, 3, 1, 1])
    nd["enabled"] = c1.toggle("Enabled", nd.get("enabled", True))
    opts = sorted(set(trained + [nd["model_path"]]))
    nd["model_path"] = c2.selectbox("Model", opts, index=opts.index(nd["model_path"]),
                                    help="Any trained model under models/. 'readiness_classifier' is the best model "
                                         "selected in notebook 05.")
    nd["max_chunks"] = c3.number_input("Chunks / doc", 4, 500, int(nd.get("max_chunks", 48)))
    nd["device"] = c4.selectbox("Device", ["auto", "cuda", "cpu"], index=["auto", "cuda", "cpu"].index(nd.get("device", "auto")))
    if sc["remediate_threshold"] > sc["approve_threshold"]:
        st.error("Remediate threshold must not exceed the approve threshold.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Classic DQ dimension weights")
        w = pd.DataFrame({"dimension": list(s["classic_dq"]["weights"]), "weight": list(s["classic_dq"]["weights"].values())})
        w = st.data_editor(w, hide_index=True, disabled=["dimension"], key="w_classic", width="stretch")
        s["classic_dq"]["weights"] = dict(zip(w.dimension, map(float, w.weight)))
        st.caption(f"Sum = {w.weight.sum():.2f} (scores are normalised by the sum)")
    with c2:
        st.markdown("#### Context DQ criterion weights")
        w = pd.DataFrame({"criterion": list(s["context_dq"]["weights"]), "weight": list(s["context_dq"]["weights"].values())})
        w = st.data_editor(w, hide_index=True, disabled=["criterion"], key="w_ctx", width="stretch")
        s["context_dq"]["weights"] = dict(zip(w.criterion, map(float, w.weight)))
        st.caption(f"Sum = {w.weight.sum():.2f}")
    st.markdown("#### Registry & chunking")
    c1, c2, c3, c4 = st.columns(4)
    s["registry"]["duplicate_threshold"] = c1.slider("Near-duplicate if similarity ≥", 0.5, 1.0, float(s["registry"]["duplicate_threshold"]), 0.01)
    s["registry"]["version_threshold"] = c2.slider("Possible new version if ≥", 0.3, 1.0, float(s["registry"]["version_threshold"]), 0.01)
    s["ingestion"]["chunk_size"] = c3.number_input("Chunk size (chars)", 200, 8000, int(s["ingestion"]["chunk_size"]), 100)
    s["ingestion"]["chunk_overlap"] = c4.number_input("Chunk overlap (chars)", 0, 2000, int(s["ingestion"]["chunk_overlap"]), 25)
    c1, c2 = st.columns(2)
    s["context_dq"]["excerpt_chars"] = c1.number_input("Judge excerpt size (chars)", 1000, 60000, int(s["context_dq"]["excerpt_chars"]), 500)
    s["context_dq"]["sample_chunks"] = c2.number_input("Judge sample chunks", 1, 20, int(s["context_dq"]["sample_chunks"]))

with tab_price:
    st.caption("USD per 1M tokens. Approximate list prices — verify on your provider's pricing page.")
    pr = pd.DataFrame([{"model": m, "input $/1M": v[0], "output $/1M": v[1]} for m, v in s["pricing"].items()])
    pr = st.data_editor(pr, num_rows="dynamic", hide_index=True, width="stretch", key="pricing")
    s["pricing"] = {r["model"]: [float(r["input $/1M"]), float(r["output $/1M"])] for _, r in pr.iterrows() if r["model"]}

with tab_agents:
    prompt_map = {"extraction": (prompts.EXTRACTION_SYSTEM, prompts.EXTRACTION_USER),
                  "context_dq": (prompts.CONTEXT_DQ_SYSTEM, prompts.CONTEXT_DQ_USER),
                  "scoring": (prompts.REMEDIATION_SYSTEM, prompts.REMEDIATION_USER)}
    model_of = {"extraction": "extraction", "context_dq": "context_dq", "scoring": "remediation_advisor"}
    for name, info in AGENT_INFO.items():
        with st.container(border=True):
            st.markdown(f"### {info['icon']} {info['label']}")
            st.markdown(info["role"])
            if info.get("uses_llm"):
                st.markdown(f"**LLM:** `{s['agents'][model_of[name]]['model']}` via **{s['llm']['provider']}** "
                            "(falls back to deterministic heuristics if the call fails)")
            else:
                st.markdown("**LLM:** none — deterministic")
            if name in prompt_map:
                with st.expander("Prompt templates"):
                    st.code(prompt_map[name][0], language="markdown")
                    st.code(prompt_map[name][1], language="markdown")
    with st.container(border=True):
        st.markdown("### 💬 RAG Chat Agent")
        st.markdown("Plans the query (rewrites it and infers document-type / NCT filters), retrieves passages from the "
                    "shared vector DB, and answers with inline citations.")
        with st.expander("Prompt templates"):
            st.code(prompts.RAG_QUERY_USER, language="markdown")
            st.code(prompts.RAG_SYSTEM + "\n\n" + prompts.RAG_USER, language="markdown")

with tab_admin:
    st.markdown("#### Danger zone")
    st.caption("Deletes the registry database, the vector store and stored uploads. Use when changing the "
               "embedding model or starting a fresh evaluation.")
    confirm = st.text_input("Type RESET to confirm")
    if st.button("🗑️ Reset all data", disabled=confirm != "RESET"):
        st.cache_resource.clear()
        for p in [cfg.DATA_DIR / "clinready.db", cfg.resolve_path(s["vectorstore"]["path"]),
                  cfg.DATA_DIR / "uploads", cfg.DATA_DIR / "processed"]:
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            elif p.exists():
                p.unlink()
        st.session_state.clear()
        st.success("All data removed. Reload the page.")

st.divider()
c1, c2, c3 = st.columns([1, 1, 2])
if c1.button("💾 Save configuration", type="primary"):
    cfg.save_settings(s)
    reload_settings()
    st.success("Saved to config/settings.yaml — applies to the next run.")
if c2.button("🔌 Test LLM connection"):
    ok, msg = LLMClient(s).test_connection()
    (st.success if ok else st.error)(msg)
if c3.button("↩️ Discard changes"):
    reload_settings()
    st.rerun()
