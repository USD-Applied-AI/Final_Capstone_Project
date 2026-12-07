"""Neural DQ agent: the fine-tuned readiness classifier scores every (sampled) chunk.

Gives a third, independent quality signal next to the rule-based classic DQ and the LLM judge: the share of
chunks the trained model believes are clean, and which defect types it sees.
"""
from __future__ import annotations

import random
import time
from collections import Counter

from .. import config as cfg
from ..training.dataset import LABELS
from ..training.model import load_classifier
from .base import AgentResult, Ctx
from .vectorization import make_chunks


def neural_dq_agent(state: dict, ctx: Ctx) -> AgentResult:
    """Classify sampled chunks with the fine-tuned model; score = mean P(clean) x 100."""
    s = ctx.settings
    if not cfg.get(s, "neural_dq.enabled", True):
        return AgentResult({"neural_dq": None}, "Neural classifier disabled in configuration.", status="skipped")
    model_path = cfg.resolve_path(cfg.get(s, "neural_dq.model_path", "models/readiness_classifier"))
    clf = load_classifier(model_path, cfg.get(s, "neural_dq.device", "auto"))
    if clf is None:
        return AgentResult({"neural_dq": None}, f"No trained model found at {model_path} - skipped (train one with "
                                                f"notebooks/04_model_training).", status="skipped")
    chunks = state.get("chunks") or make_chunks(state, s)
    max_n = cfg.get(s, "neural_dq.max_chunks", 48)
    rnd = random.Random(0)
    sample = chunks if len(chunks) <= max_n else rnd.sample(chunks, max_n)
    texts = [c["text"] for c in sample]
    t0 = time.perf_counter()
    probs = clf.predict_proba(texts)
    latency = (time.perf_counter() - t0) * 1000
    preds = probs.argmax(1) if len(texts) else []
    dist = Counter(LABELS[i] for i in preds)
    score = float(100 * probs[:, 0].mean()) if len(texts) else 0.0
    defect_share = 1 - dist.get("clean", 0) / max(1, len(texts))
    worst = sorted(range(len(texts)), key=lambda i: probs[i, 0])[:5]
    flagged = [{"section": sample[i]["section"][:80], "predicted": LABELS[int(preds[i])],
                "p_clean": round(float(probs[i, 0]), 3), "excerpt": texts[i][:300]} for i in worst
               if LABELS[int(preds[i])] != "clean"]
    ctx.store.log_llm_call({
        "run_id": ctx.run_id, "doc_id": state.get("doc_id"), "agent": "neural_dq", "purpose": "chunk_classification",
        "provider": f"local-{clf.device}", "model": clf.name, "prompt_tokens": sum(len(t) for t in texts) // 4,
        "completion_tokens": 0, "total_tokens": sum(len(t) for t in texts) // 4, "cost_usd": 0.0,
        "latency_ms": latency, "success": 1, "error": None, "prompt_preview": None, "response_preview": None})
    result = {"score": round(score, 1), "chunks_scored": len(texts), "chunks_total": len(chunks),
              "distribution": dict(dist), "defect_share": round(defect_share, 3), "flagged": flagged,
              "model": clf.name, "device": clf.device, "ms_per_chunk": round(latency / max(1, len(texts)), 2)}
    defects = ", ".join(f"{k} {v}" for k, v in dist.most_common() if k != "clean") or "none"
    summary = (f"Neural readiness score {score:.1f}/100 from {len(texts)} chunks ({clf.name} on {clf.device}, "
               f"{result['ms_per_chunk']} ms/chunk). Defects predicted: {defects}.")
    return AgentResult({"neural_dq": result}, summary, status="warning" if defect_share > 0.3 else "ok",
                       details=result)
