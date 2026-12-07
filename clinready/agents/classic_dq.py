"""Classic data-quality agent: eight measurable DQ dimensions, each 0-100 with evidence."""
from __future__ import annotations

import datetime as dt
import re

from .. import config as cfg
from .. import textutil as tu
from .base import AgentResult, Ctx


def clamp(x: float, lo: float = 0.0, hi: float = 100.0) -> float:
    """Clamp a value to the range [lo, hi]."""
    return max(lo, min(hi, x))


def _completeness(state, schema):
    meta = state["metadata"]
    required = [f["name"] for f in schema["metadata_fields"] if f.get("required")]
    filled_req = [k for k in required if meta.get(k) not in (None, "", [])]
    pages = state["pages"]
    min_chars = 200
    nonempty = [p for p in pages if p["chars"] >= min_chars]
    meta_ratio = len(filled_req) / len(required) if required else 1
    page_ratio = len(nonempty) / len(pages) if pages else 0
    score = 100 * (0.6 * meta_ratio + 0.4 * page_ratio)
    issues = []
    if meta_ratio < 1:
        issues.append(f"Required metadata missing: {', '.join(sorted(set(required) - set(filled_req)))}")
    if page_ratio < 0.9:
        issues.append(f"{len(pages) - len(nonempty)} of {len(pages)} pages have little or no extractable text")
    return score, {"required_metadata_filled": f"{len(filled_req)}/{len(required)}",
                   "pages_with_text": f"{len(nonempty)}/{len(pages)}"}, issues


def _validity(state, schema):
    meta = state["metadata"]
    checks = {}
    checks["nct_id_format"] = bool(meta.get("nct_id") and re.fullmatch(r"NCT\d{8}", str(meta["nct_id"])))
    checks["phase_in_vocabulary"] = meta.get("phase") in schema["valid_phases"]
    checks["doc_type_in_vocabulary"] = meta.get("doc_type") in schema["valid_doc_types"] and meta.get("doc_type") != "other"
    date = meta.get("document_date")
    try:
        checks["date_parseable"] = bool(date) and dt.date.fromisoformat(str(date)[:10]) <= dt.date.today()
    except ValueError:
        checks["date_parseable"] = False
    enr = meta.get("target_enrollment")
    checks["enrollment_numeric"] = enr is None or (isinstance(enr, int) and 0 < enr < 1_000_000)
    checks["no_parse_warnings"] = not state["parse_stats"].get("warnings")
    passed = sum(checks.values())
    issues = [f"Validity check failed: {k.replace('_', ' ')}" for k, v in checks.items() if not v]
    return 100 * passed / len(checks), checks, issues


def _accuracy(state):
    integrity = tu.text_integrity(state["full_text"])
    # Integrity: penalise garbage tokens, missing function words (garbled OCR) and encoding artefacts
    g = integrity["garbage_token_ratio"]
    s = integrity["stopword_ratio"]
    integ = 100 - min(75, g * 800) - (0 if s >= 0.22 else min(30, (0.22 - s) * 200))
    integ -= min(20, integrity["replacement_chars"] / 5)
    integ = clamp(integ)
    text_norm = " " + tu.normalize(state["full_text"]) + " "
    grounding = {}
    for k, v in state["metadata"].items():
        if k in ("doc_type", "phase", "document_date", "target_enrollment"):
            continue
        g_ = tu.grounded(v, text_norm)
        if g_ is not None:
            grounding[k] = g_
    ground_ratio = sum(grounding.values()) / len(grounding) if grounding else 0.5
    score = 0.7 * integ + 0.3 * 100 * ground_ratio
    issues = []
    if g > 0.03:
        issues.append(f"High share of garbled tokens ({g:.1%}) - likely OCR/encoding problems")
    if s < 0.18:
        issues.append(f"Low function-word ratio ({s:.0%}) - text may be fragmented or garbled")
    ungrounded = [k for k, v in grounding.items() if not v]
    if ungrounded:
        issues.append(f"Extracted values not found in text: {', '.join(ungrounded)}")
    return score, {**integrity, "text_integrity_score": round(integ, 1),
                   "metadata_grounding": grounding}, issues


def _consistency(state):
    ncts = tu.nct_ids(state["full_text"])
    meta = state["metadata"]
    checks, issues = {}, []
    if ncts:
        top_share = ncts.most_common(1)[0][1] / sum(ncts.values())
        checks["dominant_nct_share"] = round(top_share, 3)
        if len(ncts) > 1 and top_share < 0.8:
            issues.append(f"Multiple trial identifiers referenced: {dict(ncts.most_common(4))}")
    else:
        top_share = 0.5
        checks["dominant_nct_share"] = None
        issues.append("No NCT identifier found in the text")
    hinted = state.get("pre_extraction", {}).get("doc_type")
    type_agree = hinted == meta.get("doc_type")
    checks["doc_type_agreement_llm_vs_rules"] = type_agree
    if not type_agree:
        issues.append(f"Document-type signals disagree (rules: {hinted}, extractor: {meta.get('doc_type')})")
    phases = {m.group(1).lower() for m in re.finditer(r"\bphase\s*(1|2|3|4|i{1,3}|iv)\b", state["full_text"][:50000], re.I)}
    phases = {{"i": "1", "ii": "2", "iii": "3", "iv": "4"}.get(p, p) for p in phases}
    checks["distinct_phases_mentioned"] = sorted(phases)
    phase_ok = len(phases) <= 2
    if not phase_ok:
        issues.append(f"Several different trial phases mentioned: {sorted(phases)}")
    score = 100 * (0.5 * top_share + 0.3 * type_agree + 0.2 * phase_ok)
    return score, checks, issues


def _uniqueness(state):
    dup = tu.paragraph_duplication(state["full_text"])
    score = clamp(100 - dup["duplicate_ratio"] * 250)
    issues = [f"{dup['duplicate_ratio']:.0%} of paragraphs are repeated"] if dup["duplicate_ratio"] > 0.05 else []
    return score, dup, issues


def _timeliness(state, max_age):
    meta = state["metadata"]
    date = meta.get("document_date")
    details = {"document_date": date, "version": meta.get("protocol_version")}
    issues = []
    try:
        d = dt.date.fromisoformat(str(date)[:10])
        age = (dt.date.today() - d).days / 365.25
        details["age_years"] = round(age, 1)
        score = 100 if age <= 5 else clamp(100 - (age - 5) / max(1, max_age - 5) * 60)
        if age > max_age:
            issues.append(f"Document is {age:.0f} years old - check it is the current version")
    except (TypeError, ValueError):
        score = 55
        issues.append("No document date found - currency cannot be verified")
    if not meta.get("protocol_version"):
        score -= 15
        issues.append("No version / amendment number found")
    return clamp(score), details, issues


def _readability(state, doc_type):
    import textstat

    sample = state["full_text"][:60000]
    try:
        fre = textstat.flesch_reading_ease(sample)
        words = max(1, textstat.lexicon_count(sample))
        sentences = max(1, textstat.sentence_count(sample))
    except Exception:
        fre, words, sentences = 30.0, 1, 1
    asl = words / sentences
    # Domain-aware targets: consent forms must be lay-readable; technical documents are dense by nature.
    target = 55 if doc_type == "icf" else 25
    score = 100 if fre >= target else clamp(100 - (target - fre) * 2.5)
    if asl > 40:
        score -= min(25, (asl - 40))
    issues = []
    if fre < target:
        issues.append(f"Reading ease {fre:.0f} below target {target} for a {doc_type or 'document'}")
    if asl > 40:
        issues.append(f"Very long average sentence length ({asl:.0f} words) - possible lost sentence boundaries")
    return clamp(score), {"flesch_reading_ease": round(fre, 1), "avg_sentence_length": round(asl, 1),
                          "target_reading_ease": target}, issues


def _norm_heading(t: str) -> str:
    t = re.sub(r"^\s*(\d+(\.\d+)*|[ivx]+|appendix\s+\w+)[.)]?\s+", "", t.lower())
    return re.sub(r"[^a-z ]", "", t).strip()


def _structure(state):
    """Is the document's logical structure intact? (heading density, TOC vs body, numbering order, line breaks)"""
    text = state["full_text"]
    heads = state.get("headings", [])
    body = [h for h in heads if not h.get("in_toc")]
    toc = [h for h in heads if h.get("in_toc")]
    words = max(1, len(text.split()))
    parts, details, issues = {}, {}, []

    if words > 1500:
        density = len(body) / (words / 1000)
        details["body_headings_per_1k_words"] = round(density, 2)
        parts["heading_density"] = 100 if density >= 1.0 else clamp(density * 100)
        if density < 0.5:
            issues.append(f"Very few section headings ({len(body)} for {words:,} words) - structure may be lost")

    if len(toc) >= 5:
        body_norm = {_norm_heading(h["text"]) for h in body}
        hits = sum(1 for h in toc if _norm_heading(h["text"]) in body_norm)
        ratio = hits / len(toc)
        details["toc_entries_found_in_body"] = f"{hits}/{len(toc)}"
        parts["toc_body_match"] = clamp(100 * ratio / 0.8)  # 80%+ match = full marks
        if ratio < 0.6:
            issues.append(f"Only {hits} of {len(toc)} table-of-contents sections appear in the body - "
                          f"document may be truncated or incomplete")

    nums = []
    for h in body:
        m = re.match(r"^\s*(\d{1,2})(?:\.\d+)*\s", h["text"])
        if m:
            nums.append(int(m.group(1)))
    if len(nums) >= 5:
        ordered = sum(1 for a, b in zip(nums, nums[1:]) if b >= a) / (len(nums) - 1)
        details["section_numbering_in_order"] = round(ordered, 3)
        parts["numbering_order"] = clamp(100 * (ordered - 0.5) / 0.45)  # 95%+ in order = full marks
        if ordered < 0.85:
            issues.append(f"Section numbers out of order ({ordered:.0%} in sequence) - content may be shuffled")

    avg_line = len(text) / max(1, text.count("\n") + 1)
    details["avg_chars_per_line"] = round(avg_line, 1)
    parts["line_structure"] = 100 if avg_line < 250 else clamp(100 - (avg_line - 250) / 10)
    if avg_line >= 600:
        issues.append(f"Text has almost no line breaks (avg {avg_line:.0f} chars/line) - layout was lost")

    details["components"] = {k: round(v, 1) for k, v in parts.items()}
    return sum(parts.values()) / len(parts), details, issues


def _privacy(state):
    hits = tu.detect_phi(state["full_text"])
    high = [h for h in hits if h["severity"] == "high"]
    low = [h for h in hits if h["severity"] == "low"]
    score = 100 - sum(min(40, 20 * h["count"]) for h in high) - min(10, sum(h["count"] for h in low))
    issues = [f"Possible PHI: {h['type']} x{h['count']}" for h in high]
    if low:
        issues.append("Contact details present (emails/phones) - usually investigator/sponsor contacts")
    return clamp(score), {"findings": hits, "high_risk_count": sum(h["count"] for h in high)}, issues


def classic_dq_agent(state: dict, ctx: Ctx) -> AgentResult:
    """Score the nine classic data-quality dimensions and combine them with the configured weights."""
    schema = ctx.schema
    weights = cfg.get(ctx.settings, "classic_dq.weights", {})
    max_age = cfg.get(ctx.settings, "classic_dq.max_document_age_years", 15)
    doc_type = state["metadata"].get("doc_type")

    results = {
        "completeness": _completeness(state, schema),
        "validity": _validity(state, schema),
        "accuracy": _accuracy(state),
        "consistency": _consistency(state),
        "uniqueness": _uniqueness(state),
        "timeliness": _timeliness(state, max_age),
        "readability": _readability(state, doc_type),
        "structure": _structure(state),
        "privacy": _privacy(state),
    }
    dims, issues = {}, []
    for name, (score, details, iss) in results.items():
        dims[name] = {"score": round(score, 1), "weight": weights.get(name, 0), "details": details, "issues": iss}
        issues += [f"[{name}] {i}" for i in iss]
    wsum = sum(d["weight"] for d in dims.values()) or 1
    total = sum(d["score"] * d["weight"] for d in dims.values()) / wsum
    high_phi = results["privacy"][1]["high_risk_count"]
    weakest = sorted(dims.items(), key=lambda kv: kv[1]["score"])[:3]
    summary = (f"Classic DQ score {total:.1f}/100. Weakest: "
               + ", ".join(f"{k} {v['score']:.0f}" for k, v in weakest)
               + f". {len(issues)} issue(s) found" + (f"; {high_phi} high-risk PHI match(es)!" if high_phi else "."))
    return AgentResult(
        updates={"classic_dq": {"score": round(total, 1), "dimensions": dims, "issues": issues,
                                "high_risk_phi": high_phi}},
        summary=summary, status="warning" if high_phi or total < 60 else "ok",
        details={"score": round(total, 1), "dimensions": dims, "issues": issues})
