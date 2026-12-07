"""Readiness scoring agent: weighted AI-Readiness Score, hard rules, decision, remediation advice."""
from __future__ import annotations

from .. import config as cfg
from .. import prompts
from .base import AgentResult, Ctx

ACTION_LIBRARY = {
    "completeness": "Re-export the document from its source system so every page carries a text layer, and add the missing required metadata to the document header.",
    "validity": "Correct identifiers and controlled values (NCT ID, phase, dates) to the registry format.",
    "accuracy": "Run OCR / re-export from the native file; garbled or unreadable text was detected.",
    "consistency": "Resolve conflicting identifiers or phases; split combined documents into one file per study.",
    "uniqueness": "Remove repeated pages/paragraphs (duplicate scans or appended copies).",
    "timeliness": "Confirm this is the current approved version and add version/date information.",
    "readability": "Restore sentence structure (lost line breaks) or provide a plain-language version (consent forms).",
    "privacy": "Redact patient-identifying information (PHI) before the document may be vectorized.",
    "structure": "Re-export from the native source so headings, line breaks and section order are preserved; "
                 "check the document is complete (all sections listed in the table of contents are present).",
    "semantic_coherence": "Text appears out of order or truncated - re-extract from the original source.",
    "section_coverage": "Supply the missing required sections or the complete document (not an excerpt).",
    "metadata_faithfulness": "Review the extracted metadata; key values could not be verified in the text.",
    "chunk_self_containedness": "Add clear headings so content splits into self-contained, retrievable sections.",
    "terminology_consistency": "Harmonise drug, endpoint and population naming across the document.",
    "clarity": "Specify doses, timepoints and criteria explicitly instead of cross-references.",
    "neural_classifier": "Review the chunks the neural classifier flagged (see trace) - re-extract garbled, shuffled "
                         "or fragmentary passages and redact any patient identifiers.",
}


def scoring_agent(state: dict, ctx: Ctx) -> AgentResult:
    """Combine classic, context and neural scores, apply hard rules, decide and advise remediation."""
    s = ctx.settings
    classic, context = state["classic_dq"], state["context_dq"]
    wc = cfg.get(s, "scoring.classic_weight", 0.5)
    wx = cfg.get(s, "scoring.context_weight", 0.5)
    approve_t = cfg.get(s, "scoring.approve_threshold", 75)
    remediate_t = cfg.get(s, "scoring.remediate_threshold", 55)
    min_chars = cfg.get(s, "scoring.min_text_chars", 2000)
    block_phi = cfg.get(s, "scoring.block_on_high_risk_phi", True)

    neural = state.get("neural_dq") or None
    wn = cfg.get(s, "scoring.neural_weight", 0.0) if neural else 0.0
    score = (wc * classic["score"] + wx * context["score"] + wn * (neural["score"] if neural else 0)) / ((wc + wx + wn) or 1)
    reasons, hard_rules = [], []
    if score >= approve_t:
        decision = "approved"
        reasons.append(f"Score {score:.1f} >= approve threshold {approve_t}")
    elif score >= remediate_t:
        decision = "remediate"
        reasons.append(f"Score {score:.1f} between remediate ({remediate_t}) and approve ({approve_t}) thresholds")
    else:
        decision = "rejected"
        reasons.append(f"Score {score:.1f} below remediate threshold {remediate_t}")

    n_chars = len(state["full_text"].strip())
    if n_chars < min_chars:
        decision = "rejected"
        hard_rules.append(f"Only {n_chars} characters of extractable text (minimum {min_chars}) - likely scanned or empty")
    integrity = classic["dimensions"]["accuracy"]["details"].get("text_integrity_score", 100)
    min_integrity = cfg.get(s, "scoring.min_text_integrity", 50)
    if integrity < min_integrity:
        hard_rules.append(f"Text integrity {integrity:.0f} < {min_integrity} - garbled extraction/OCR, "
                          f"re-extract before vectorizing")
        if decision == "approved":
            decision = "remediate"
    if block_phi and classic.get("high_risk_phi", 0) > 0:
        hard_rules.append(f"{classic['high_risk_phi']} high-risk PHI match(es) - must be redacted before vectorization")
        if decision == "approved":
            decision = "remediate"
    max_defect = cfg.get(s, "scoring.neural_max_defect_share", 0.5)
    if neural and neural["defect_share"] > max_defect:
        hard_rules.append(f"Neural classifier flags {neural['defect_share']:.0%} of sampled chunks as defective "
                          f"(> {max_defect:.0%}): {neural['distribution']}")
        if decision == "approved":
            decision = "remediate"
    reasons += hard_rules

    # weakest dimensions across both assessments
    dims = {**{k: v["score"] for k, v in classic["dimensions"].items()},
            **{k: v["score"] for k, v in context["criteria"].items()}}
    if neural:
        dims["neural_classifier"] = neural["score"]
    weak = sorted(dims.items(), key=lambda kv: kv[1])[:4]
    rule_actions = [ACTION_LIBRARY[k] for k, v in weak if v < 70 and k in ACTION_LIBRARY]
    explanation, actions, model = None, rule_actions, None

    if decision != "approved":
        issues = (classic.get("issues", []) + context.get("issues", []))[:12]

        def offline():
            return {"explanation": f"The document scored {score:.1f}/100 and was marked '{decision}'. "
                                   f"The weakest areas were {', '.join(k for k, _ in weak[:3])}.",
                    "actions": rule_actions}

        user = prompts.REMEDIATION_USER.format(
            filename=state["filename"], doc_type=state["metadata"].get("doc_type"), decision=decision,
            score=score, classic=classic["score"], context=context["score"],
            weak=", ".join(f"{k}={v:.0f}" for k, v in weak), issues="; ".join(issues))
        advice, usage = ctx.llm.json("remediation_advisor", "remediation_advice",
                                     prompts.REMEDIATION_SYSTEM, user, offline)
        explanation = advice.get("explanation")
        actions = advice.get("actions") or rule_actions
        model = usage.get("model")

    readiness = {"score": round(score, 1), "decision": decision, "classic_score": classic["score"],
                 "context_score": context["score"], "neural_score": neural["score"] if neural else None,
                 "weights": {"classic": wc, "context": wx, "neural": wn},
                 "thresholds": {"approve": approve_t, "remediate": remediate_t},
                 "reasons": reasons, "hard_rules": hard_rules, "weakest": dict(weak),
                 "explanation": explanation, "actions": actions}
    label = {"approved": "APPROVED for vectorization", "remediate": "REMEDIATE - sent to human review queue",
             "rejected": "REJECTED - not AI-ready"}[decision]
    summary = (f"AI-Readiness Score {score:.1f}/100 (classic {classic['score']:.1f} x {wc}, context "
               f"{context['score']:.1f} x {wx}" + (f", neural {neural['score']:.1f} x {wn}" if neural else "")
               + f") -> {label}." + (f" Hard rules: {'; '.join(hard_rules)}." if hard_rules else ""))
    return AgentResult(updates={"readiness": readiness}, summary=summary,
                       status="ok" if decision == "approved" else "warning",
                       details={**readiness, "advisor_model": model})
