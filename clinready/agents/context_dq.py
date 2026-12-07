"""Context-based data-quality agent: LLM-as-a-judge + deterministic section coverage."""
from __future__ import annotations

import json
import re

from .. import config as cfg
from .. import prompts
from .. import textutil as tu
from .base import AgentResult, Ctx
from .vectorization import make_chunks

CRITERIA = ["semantic_coherence", "metadata_faithfulness", "chunk_self_containedness",
            "terminology_consistency", "clarity"]
CONNECTOR_START = re.compile(r"^(and|or|but|however|this|these|those|it|they|which|such|therefore|thus)\b", re.I)


def section_coverage(state: dict, schema: dict, doc_type: str) -> dict:
    """Score how many of the sections expected for this document type appear as headings, in the TOC or only in text."""
    expected = schema.get("expected_sections", {}).get(doc_type) or []
    if not expected:
        return {"doc_type": doc_type, "coverage_pct": 50.0, "sections": [],
                "note": "No expected-section template for this document type"}
    heads = " || ".join(h["text"].lower() for h in state.get("headings", []) if not h.get("in_toc"))
    toc = " || ".join(h["text"].lower() for h in state.get("headings", []) if h.get("in_toc"))
    body = state["full_text"].lower()
    rows, total = [], 0.0
    for sec in expected:
        aliases = [a.lower() for a in sec["aliases"]]
        if any(a in heads for a in aliases):
            found, credit = "heading", 1.0
        elif any(a in toc for a in aliases):
            # listed in the table of contents but no body heading -> content probably missing
            found, credit = "TOC only", 0.25
        elif sum(body.count(a) for a in aliases) >= 2:
            found, credit = "text only", 0.5
        else:
            found, credit = "missing", 0.0
        total += credit
        rows.append({"section": sec["name"], "found": found})
    return {"doc_type": doc_type, "coverage_pct": round(100 * total / len(expected), 1), "sections": rows}


def _sample(chunks: list[dict], n: int) -> list[dict]:
    if len(chunks) <= n:
        return chunks
    step = len(chunks) / n
    return [chunks[int(i * step)] for i in range(n)]


def _offline_judge(state: dict, chunks: list[dict]) -> dict:
    integ = tu.text_integrity(state["full_text"])
    coh = 10 - min(6, integ["garbage_token_ratio"] * 150) - (0 if integ["stopword_ratio"] >= 0.2 else 3)
    text_norm = " " + tu.normalize(state["full_text"]) + " "
    g = [tu.grounded(v, text_norm) for k, v in state["metadata"].items()
         if k not in ("doc_type", "phase", "document_date", "target_enrollment")]
    g = [x for x in g if x is not None]
    faith = 10 * (sum(g) / len(g)) if g else 5
    good = sum(1 for c in chunks if len(c["text"]) >= 300 and not CONNECTOR_START.match(c["text"])
               and not c["text"][:1].islower())
    selfc = 10 * good / len(chunks) if chunks else 0
    interventions = state["metadata"].get("interventions") or []
    term = 6.0
    if interventions:
        tok = str(interventions[0]).split()[0].lower() if str(interventions[0]).split() else ""
        term = 8.0 if tok and state["full_text"].lower().count(tok) >= 3 else 6.0
    words = max(1, len(state["full_text"].split()))
    nums = len(re.findall(r"\b\d+(?:\.\d+)?\s?(?:mg|ml|kg|%|weeks?|days?|months?|hours?)\b", state["full_text"], re.I))
    clarity = min(10, 5 + min(4, nums / words * 1000 / 3))

    def item(score, reason):
        return {"score": round(max(0, min(10, score)), 1), "reason": reason}

    return {
        "semantic_coherence": item(coh, f"Heuristic: garbled tokens {integ['garbage_token_ratio']:.1%}, "
                                        f"function-word ratio {integ['stopword_ratio']:.0%}"),
        "metadata_faithfulness": item(faith, f"Heuristic: {sum(g)}/{len(g)} extracted values found in text"),
        "chunk_self_containedness": item(selfc, f"Heuristic: {good}/{len(chunks)} sample chunks are long enough and "
                                                f"do not start mid-thought"),
        "terminology_consistency": item(term, "Heuristic: intervention naming frequency"),
        "clarity": item(clarity, f"Heuristic: {nums} quantified statements (doses/timepoints)"),
        "issues": [],
        "summary": "Offline heuristic assessment (no LLM judge configured).",
    }


def context_dq_agent(state: dict, ctx: Ctx) -> AgentResult:
    """LLM-as-a-judge context assessment combined with deterministic section coverage."""
    settings, schema = ctx.settings, ctx.schema
    doc_type = state["metadata"].get("doc_type") or "other"
    coverage = section_coverage(state, schema, doc_type)
    chunks = make_chunks(state, settings)
    sample = _sample(chunks, cfg.get(settings, "context_dq.sample_chunks", 6))
    excerpt_chars = cfg.get(settings, "context_dq.excerpt_chars", 6000)
    text = state["full_text"]
    # beginning + middle excerpt so truncation / shuffling in the body is visible to the judge
    mid = len(text) // 2
    excerpt = text[: excerpt_chars // 2] + "\n[...]\n" + text[mid: mid + excerpt_chars // 2]
    meta_view = {k: v for k, v in state["metadata"].items() if v not in (None, "", [])}
    cov_text = "\n".join(f"- {r['section']}: {r['found']}" for r in coverage["sections"]) or coverage.get("note", "")
    chunk_text = "\n\n".join(f"<chunk {i + 1}>\n{c['text'][:900]}\n</chunk>" for i, c in enumerate(sample))
    user = prompts.CONTEXT_DQ_USER.format(doc_type=doc_type, coverage=cov_text,
                                          metadata=json.dumps(meta_view, default=str)[:3000],
                                          excerpt=excerpt, chunks=chunk_text)
    judged, usage = ctx.llm.json("context_dq", "context_quality_judge", prompts.CONTEXT_DQ_SYSTEM, user,
                                 lambda: _offline_judge(state, sample))

    weights = cfg.get(settings, "context_dq.weights", {})
    criteria = {}
    for c in CRITERIA:
        item = judged.get(c) or {}
        if isinstance(item, (int, float)):
            item = {"score": item, "reason": ""}
        score = float(item.get("score", 5) or 0)
        score = score * 10 if score <= 10 else score  # accept 0-10 or 0-100
        criteria[c] = {"score": round(max(0, min(100, score)), 1), "reason": item.get("reason", ""),
                       "weight": weights.get(c, 0)}
    criteria["section_coverage"] = {"score": coverage["coverage_pct"],
                                    "reason": f"{sum(1 for r in coverage['sections'] if r['found'] == 'heading')} of "
                                              f"{len(coverage['sections'])} expected sections found as headings",
                                    "weight": weights.get("section_coverage", 0)}
    wsum = sum(c["weight"] for c in criteria.values()) or 1
    total = sum(c["score"] * c["weight"] for c in criteria.values()) / wsum
    issues = list(judged.get("issues") or [])
    missing = [r["section"] for r in coverage["sections"] if r["found"] == "missing"]
    if missing:
        issues.append(f"Expected sections missing: {', '.join(missing)}")
    weakest = sorted(criteria.items(), key=lambda kv: kv[1]["score"])[:2]
    summary = (f"Context DQ score {total:.1f}/100 (judge: {usage.get('model')}). Section coverage "
               f"{coverage['coverage_pct']:.0f}%. Weakest: " + ", ".join(f"{k} {v['score']:.0f}" for k, v in weakest)
               + ". " + str(judged.get("summary", "")))
    return AgentResult(
        updates={"context_dq": {"score": round(total, 1), "criteria": criteria, "coverage": coverage,
                                "issues": issues, "summary": judged.get("summary")},
                 "chunks": chunks},
        summary=summary, status="warning" if total < 60 or judged.get("_fallback_reason") else "ok",
        details={"score": round(total, 1), "criteria": criteria, "coverage": coverage, "issues": issues,
                 "sample_chunks": [c["text"][:400] for c in sample], "model": usage.get("model"),
                 "cost_usd": usage.get("cost_usd"), "fallback_reason": judged.get("_fallback_reason")})
