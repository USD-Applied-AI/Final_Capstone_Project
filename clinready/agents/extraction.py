"""Metadata extraction agent: deterministic pre-extraction + LLM extraction against the schema."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from .. import prompts
from .. import textutil as tu
from .base import AgentResult, Ctx

PHASE_RX = re.compile(r"\bphase\s*(0|1|2|3|4|i{1,3}|iv)\b(?:\s*(?:/|-|and|to)\s*(?:phase\s*)?(1|2|3|4|i{1,3}|iv)\b)?", re.I)
ROMAN = {"i": "1", "ii": "2", "iii": "3", "iv": "4"}
SECTION_HINTS = ("synopsis", "summary", "objective", "endpoint", "outcome", "design", "population", "eligib")


def normalize_phase(value) -> str | None:
    """Normalise free-text phase values ('Phase II/III') to the registry vocabulary ('PHASE2/PHASE3')."""
    if not value:
        return None
    v = str(value).upper().replace(" ", "").replace("PHASE", "")
    v = v.replace("III", "3").replace("II", "2").replace("IV", "4").replace("I", "1")
    if "EARLY" in v or v in ("0", "EARLY1"):
        return "EARLY_PHASE1"
    if v in ("NA", "N/A", "NOTAPPLICABLE"):
        return "NA"
    nums = re.findall(r"[1-4]", v)
    if not nums:
        return None
    if len(nums) >= 2 and nums[0] != nums[1]:
        return f"PHASE{nums[0]}/PHASE{nums[1]}"
    return f"PHASE{nums[0]}"


def infer_doc_type(text: str, filename: str, schema: dict) -> tuple[str, dict]:
    """Infer the document type from keyword signals and the filename; returns (type, per-type scores)."""
    head = text[:20000].lower()
    scores = {}
    for dtype, signals in schema.get("doc_type_signals", {}).items():
        scores[dtype] = sum(head.count(s.lower()) for s in signals)
    fname = filename.lower()
    for key, dtype in (("sap", "sap"), ("icf", "icf"), ("consent", "icf"), ("prot", "protocol"),
                       ("csr", "csr"), ("brochure", "ib")):
        if key in fname:
            scores[dtype] = scores.get(dtype, 0) + 5
    if "statistical analysis plan" in head[:3000]:
        scores["sap"] = scores.get("sap", 0) + 10
    if "informed consent" in head[:3000] or "consent form" in head[:3000]:
        scores["icf"] = scores.get("icf", 0) + 10
    best = max(scores, key=scores.get) if scores and max(scores.values()) > 0 else "other"
    return best, scores


def pre_extract(text: str, filename: str, schema: dict) -> dict:
    """Deterministic regex extraction - used as LLM hints and as the offline fallback."""
    head = text[:15000]
    ncts = tu.nct_ids(text)
    doc_type, type_scores = infer_doc_type(text, filename, schema)
    phase = None
    m = PHASE_RX.search(head)
    if m:
        a = ROMAN.get(m.group(1).lower(), m.group(1))
        b = ROMAN.get((m.group(2) or "").lower(), m.group(2))
        phase = normalize_phase(f"{a}/{b}" if b else a)

    def grab(rx, flags=re.I, src=head, group=1, maxlen=200):
        mm = re.search(rx, src, flags)
        return mm.group(group).strip(" :.-\t")[:maxlen] if mm else None

    title = grab(r"\b(?:study|protocol|official|trial)\s+title\s*:\s*([^\n]{10,300})", maxlen=300)
    for line in ([] if title else head.split("\n")[:60]):
        s = line.strip()
        if 40 <= len(s) <= 300 and re.search(r"\b(study|trial)\b", s, re.I) and not tu.NCT.search(s):
            title = s
            break
    sponsor = grab(r"\bsponsor(?:ed by)?\s*[:\-]?\s*\n?\s*([A-Z][^\n]{2,80})", flags=0) or \
        grab(r"\bSponsor\s*:?\s*([^\n]{3,80})")
    enrollment = grab(r"approximately\s+(\d{2,5})\s+(?:participants|subjects|patients)", maxlen=10) or \
        grab(r"(\d{2,5})\s+(?:participants|subjects|patients)\s+will\s+be\s+(?:enrolled|randomi[sz]ed)", maxlen=10)
    version = grab(r"\b(?:protocol\s+)?version\s*(?:no\.?|number|#)?\s*[:\-]?\s*([0-9]+(?:\.[0-9]+)*)") or \
        grab(r"\b(amendment\s+\d+)")
    dates = tu.find_dates(text[:8000])
    primary = grab(r"primary (?:efficacy )?(?:endpoint|outcome(?: measure)?)s?\s*(?:is|are|will be|:)?\s*([^\n]{10,250})",
                   src=text[:60000])
    condition = grab(r"(?:patients|subjects|participants|adults|children) with ([a-zA-Z][a-zA-Z\s\-']{3,60}?)(?:[.,;(]|\s+who|\s+and\b)",
                     src=text[:30000])
    intervention = grab(r"(?:investigational (?:product|drug)|study (?:drug|intervention)|test product)\s*[:\-]?\s*([A-Z][^\n.;]{2,80})",
                        flags=0, src=text[:30000])

    words = [w.lower() for w in tu.WORD.findall(text[:80000]) if len(w) > 3]
    words = [w for w in words if w not in tu.STOPWORDS]
    bigrams = Counter(f"{a} {b}" for a, b in zip(words, words[1:]) if a != b)
    keywords = [k for k, _ in bigrams.most_common(15)]

    return {
        "doc_type": doc_type,
        "title": title,
        "nct_id": ncts.most_common(1)[0][0] if ncts else None,
        "sponsor": sponsor,
        "phase": phase,
        "conditions": [condition] if condition else [],
        "interventions": [intervention] if intervention else [],
        "primary_endpoints": [primary] if primary else [],
        "secondary_endpoints": [],
        "study_design": grab(r"\b((?:randomi[sz]ed|open-label|double-blind|single-arm|placebo-controlled)[^\n.]{0,100})"),
        "target_enrollment": int(enrollment) if enrollment and enrollment.isdigit() else None,
        "protocol_version": version,
        "document_date": dates[0] if dates else None,
        "population": condition,
        "keywords": keywords,
        "_doc_type_scores": type_scores,
        "_nct_counts": dict(ncts.most_common(5)),
    }


def build_excerpt(state: dict, max_chars: int = 12000) -> str:
    """Build the LLM excerpt: document start plus synopsis/objective/design sections, capped in length."""
    text = state["full_text"]
    parts = [text[:7000]]
    used = len(parts[0])
    for s in state.get("sections", []):
        if any(h in s["title"].lower() for h in SECTION_HINTS) and used < max_chars:
            snippet = f"\n\n[Section: {s['title']}]\n{s['text'][:2000]}"
            parts.append(snippet)
            used += len(snippet)
    return "".join(parts)[:max_chars]


def extraction_agent(state: dict, ctx: Ctx) -> AgentResult:
    """Extract business metadata, keywords and evidence quotes (LLM with regex hints and fallback)."""
    schema = ctx.schema
    filename = state["filename"]
    hints = pre_extract(state["full_text"], filename, schema)
    fields = "\n".join(f"- {f['name']}: {f['description']}" for f in schema["metadata_fields"])
    user = prompts.EXTRACTION_USER.format(
        fields=fields, doc_types=", ".join(schema["valid_doc_types"]), phases=", ".join(schema["valid_phases"]),
        hints=json.dumps({k: v for k, v in hints.items() if not k.startswith("_") and k != "keywords"}),
        filename=Path(filename).name, excerpt=build_excerpt(state))

    def offline():
        out = {k: v for k, v in hints.items() if not k.startswith("_")}
        out["evidence"] = {}
        out["confidence"] = 0.4
        return out

    data, usage = ctx.llm.json("extraction", "metadata_extraction", prompts.EXTRACTION_SYSTEM, user, offline)

    # --- normalise & validate --------------------------------------------------------------
    meta: dict = {}
    for f in schema["metadata_fields"]:
        val = data.get(f["name"])
        if isinstance(val, str) and val.strip().lower() in ("", "null", "none", "n/a", "not stated", "unknown"):
            val = None
        meta[f["name"]] = val
    for list_field in ("conditions", "interventions", "primary_endpoints", "secondary_endpoints"):
        v = meta.get(list_field)
        if isinstance(v, str):
            meta[list_field] = [v]
        elif v is None:
            meta[list_field] = []
    meta["phase"] = normalize_phase(meta.get("phase")) or meta.get("phase")
    if meta.get("doc_type"):
        meta["doc_type"] = str(meta["doc_type"]).lower().strip()
    if meta.get("doc_type") not in schema["valid_doc_types"]:
        meta["doc_type"] = hints["doc_type"]
    if isinstance(meta.get("target_enrollment"), str):
        digits = re.sub(r"\D", "", meta["target_enrollment"])
        meta["target_enrollment"] = int(digits) if digits else None
    # NCT: prefer an id that actually occurs in the text
    if hints["nct_id"] and meta.get("nct_id") not in hints["_nct_counts"]:
        meta["nct_id"] = hints["nct_id"]

    keywords = data.get("keywords") or hints["keywords"]
    evidence = data.get("evidence") or {}
    filled = [k for k, v in meta.items() if v not in (None, "", [])]
    required = [f["name"] for f in schema["metadata_fields"] if f.get("required")]
    missing_required = [k for k in required if meta.get(k) in (None, "", [])]
    status = "warning" if missing_required or data.get("_fallback_reason") else "ok"
    summary = (f"Identified a {meta.get('doc_type', 'other').upper()} for {meta.get('nct_id') or 'unknown NCT'} "
               f"({meta.get('phase') or 'phase n/a'}). Extracted {len(filled)}/{len(meta)} fields and "
               f"{len(keywords)} keywords using {usage.get('model')}.")
    if missing_required:
        summary += f" Missing required: {', '.join(missing_required)}."
    if data.get("_fallback_reason"):
        summary += " (LLM failed - heuristic fallback used.)"
    return AgentResult(
        updates={"metadata": meta, "keywords": keywords, "evidence": evidence,
                 "extraction_confidence": data.get("confidence"), "pre_extraction": hints},
        summary=summary, status=status,
        details={"metadata": meta, "keywords": keywords, "evidence": evidence,
                 "missing_required": missing_required, "model": usage.get("model"),
                 "cost_usd": usage.get("cost_usd"), "deterministic_hints": hints,
                 "fallback_reason": data.get("_fallback_reason")})
