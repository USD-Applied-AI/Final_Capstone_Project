"""Registry agent (exact fingerprint) and near-duplicate agent (MinHash)."""
from __future__ import annotations

import json
from pathlib import Path

from .. import config as cfg
from .. import textutil as tu
from .base import AgentResult, Ctx


def registry_agent(state: dict, ctx: Ctx) -> AgentResult:
    """Short-circuit exact duplicates of already-vectorized files using a SHA-256 fingerprint."""
    data = Path(state["file_path"]).read_bytes()
    file_sha = tu.sha256_bytes(data)
    existing = ctx.store.find_by_hash("file_sha256", file_sha)
    details = {"file_sha256": file_sha, "size_bytes": len(data)}
    if existing and existing.get("vectorized"):
        details["match"] = {"doc_id": existing["doc_id"], "filename": existing["filename"],
                            "status": existing["status"]}
        return AgentResult(
            updates={"file_sha256": file_sha, "size_bytes": len(data),
                     "registry": {"status": "exact_duplicate", "match_doc_id": existing["doc_id"],
                                  "similarity": 1.0, "match_filename": existing["filename"]}},
            summary=f"Exact duplicate of '{existing['filename']}' ({existing['doc_id']}), which is already "
                    f"vectorized. Reusing existing embeddings - pipeline short-circuited.",
            status="warning", details=details)
    if existing:
        details["previous_attempt"] = {"doc_id": existing["doc_id"], "status": existing["status"]}
        msg = (f"Same file was processed before ({existing['doc_id']}, status {existing['status']}) but never "
               f"vectorized - reprocessing with current configuration.")
    else:
        msg = "New file fingerprint - not in registry. Continuing to ingestion."
    return AgentResult(updates={"file_sha256": file_sha, "size_bytes": len(data),
                                "registry": {"status": "new"}}, summary=msg, details=details)


def dedup_agent(state: dict, ctx: Ctx) -> AgentResult:
    """Detect near-duplicates / new versions by MinHash similarity of the extracted text."""
    text = state["full_text"]
    num_perm = cfg.get(ctx.settings, "registry.num_perm", 128)
    dup_t = cfg.get(ctx.settings, "registry.duplicate_threshold", 0.95)
    ver_t = cfg.get(ctx.settings, "registry.version_threshold", 0.75)
    sig = tu.minhash_signature(text, num_perm=num_perm)
    t_sha = tu.text_sha256(text)

    best, best_sim = None, 0.0
    for row in ctx.store.documents_with_minhash():
        if row["doc_id"] == state["doc_id"]:
            continue
        sim = tu.minhash_similarity(sig, json.loads(row["minhash"]))
        if sim > best_sim:
            best, best_sim = row, sim

    updates = {"minhash": sig, "text_sha256": t_sha}
    details = {"text_sha256": t_sha, "best_match": None, "similarity": round(best_sim, 4),
               "thresholds": {"duplicate": dup_t, "version": ver_t}}
    if best:
        details["best_match"] = {"doc_id": best["doc_id"], "filename": best["filename"],
                                 "nct_id": best["nct_id"], "vectorized": bool(best["vectorized"])}

    # A near-duplicate is only reused if it introduces no high-risk PHI: otherwise the uploader must be told,
    # so the document goes through full assessment (where the privacy rule will hold it for review).
    phi_high = [h for h in tu.detect_phi(text) if h["severity"] == "high"] if best and best_sim >= dup_t else []
    if phi_high:
        details["phi_blocked_reuse"] = phi_high
        updates["registry"] = {"status": "possible_new_version", "match_doc_id": best["doc_id"],
                               "similarity": best_sim, "match_filename": best["filename"]}
        return AgentResult(updates, f"Content is {best_sim:.0%} identical to '{best['filename']}' but contains "
                                    f"high-risk PHI ({', '.join(h['type'] for h in phi_high)}) - not reused; "
                                    f"sending through full assessment.", status="warning", details=details)
    if best and best_sim >= dup_t and best["vectorized"]:
        updates["registry"] = {"status": "near_duplicate", "match_doc_id": best["doc_id"],
                               "similarity": best_sim, "match_filename": best["filename"]}
        return AgentResult(updates, f"Content is {best_sim:.0%} identical to '{best['filename']}' "
                                    f"(likely the same document in another format). Reusing its vectors.",
                           status="warning", details=details)
    if best and best_sim >= ver_t:
        updates["registry"] = {"status": "possible_new_version", "match_doc_id": best["doc_id"],
                               "similarity": best_sim, "match_filename": best["filename"]}
        return AgentResult(updates, f"{best_sim:.0%} content overlap with '{best['filename']}' - treated as a "
                                    f"possible new version/amendment. Continuing assessment.",
                           status="warning", details=details)
    updates["registry"] = {"status": "new", "similarity": best_sim}
    msg = "No near-duplicates found." if not best else \
        f"Closest registered document is only {best_sim:.0%} similar - treated as new content."
    return AgentResult(updates, msg, details=details)
