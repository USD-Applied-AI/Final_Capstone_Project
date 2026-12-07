"""Hypothesis 1 & 3: does the AI-readiness gate catch degraded documents and duplicates?

Runs the full pipeline on a labeled evaluation set (see build_eval_set.py) in an isolated workspace and
reports precision/recall for detecting NOT-ready documents, per-degradation detection rates, duplicate
detection, metadata-extraction accuracy against the ClinicalTrials.gov registry, and cost/latency.

Usage:
    python scripts/evaluate_gate.py --set data/eval/set1 --name offline_baseline
    python scripts/evaluate_gate.py --set data/eval/set1 --name groq_llama70b --provider groq \
        --model llama-3.3-70b-versatile
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from clinready import config as cfg  # noqa: E402
from clinready import textutil as tu  # noqa: E402
from clinready.agents.extraction import normalize_phase  # noqa: E402
from clinready.db import Store  # noqa: E402
from clinready.orchestrator import run_pipeline  # noqa: E402
from clinready.vectorstore import VectorStore  # noqa: E402


def override_settings(settings: dict, provider: str | None, model: str | None, embedding: str | None) -> dict:
    """Apply command-line overrides (provider, model, embedding) to the settings."""
    if provider:
        settings["llm"]["provider"] = provider
    if model:
        for a in settings["agents"].values():
            a["model"] = model
    if embedding:
        settings["embedding"]["provider"] = embedding
    return settings


def outcome(decision: str) -> str:
    """Map a pipeline decision to ready / not_ready / duplicate."""
    if decision == "approved":
        return "ready"
    if decision == "duplicate":
        return "duplicate"
    return "not_ready"


def token_overlap(a, b) -> float:
    """Share of the reference's tokens that appear in the prediction."""
    if not a or not b:
        return 0.0
    ta = set(tu.normalize(str(a)).split())
    tb = set(tu.normalize(str(b)).split())
    return len(ta & tb) / max(1, len(tb))


def metadata_accuracy(pred: dict, truth: dict) -> dict:
    """Per-field correctness of extracted metadata against the registry ground truth."""
    res = {}
    res["nct_id"] = pred.get("nct_id") == truth.get("nct_id")
    tp = normalize_phase(truth.get("phase")) if truth.get("phase") else None
    if tp:
        res["phase"] = normalize_phase(pred.get("phase")) == tp
    res["doc_type"] = pred.get("doc_type") == truth.get("doc_type")
    if truth.get("sponsor"):
        res["sponsor"] = token_overlap(pred.get("sponsor"), truth["sponsor"]) >= 0.5
    if truth.get("title"):
        res["title"] = token_overlap(pred.get("title"), truth["title"]) >= 0.6
    if truth.get("target_enrollment") and pred.get("target_enrollment"):
        res["target_enrollment"] = int(pred["target_enrollment"]) == int(truth["target_enrollment"])
    if truth.get("primary_endpoints"):
        res["primary_endpoints"] = token_overlap(" ".join(map(str, pred.get("primary_endpoints") or [])),
                                                 " ".join(truth["primary_endpoints"])) >= 0.4
    return res


def main() -> int:
    """Run the gate evaluation and write results.csv and summary.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default=str(ROOT / "data/eval/set1"))
    ap.add_argument("--name", default="run")
    ap.add_argument("--provider", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--embedding", default=None, help="chroma_default | hash")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-neural", action="store_true", help="ablation: disable the neural readiness classifier")
    args = ap.parse_args()

    eval_dir = Path(args.set)
    work = ROOT / "data/eval/runs" / args.name
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    settings = override_settings(cfg.load_settings(), args.provider, args.model, args.embedding)
    if args.no_neural:
        settings.setdefault("neural_dq", {})["enabled"] = False
    store = Store(work / "clinready.db")
    vs_factory = lambda: VectorStore(settings, path=work / "vectorstore")  # noqa: E731

    labels = list(csv.DictReader(open(eval_dir / "labels.csv", encoding="utf-8")))
    gt = json.loads((eval_dir / "ground_truth.json").read_text(encoding="utf-8")) \
        if (eval_dir / "ground_truth.json").exists() else {}
    # clean originals first so the registry is populated before duplicates/conversions arrive
    order = {"clean": 0, "clean_converted": 2, "exact_copy": 3}
    labels.sort(key=lambda r: order.get(r["variant"], 1))
    if args.limit:
        labels = labels[: args.limit]

    rows = []
    for i, lab in enumerate(labels, start=1):
        t0 = time.time()
        final = run_pipeline(eval_dir / lab["file"], lab["file"], settings=settings, store=store,
                             vectorstore_factory=vs_factory, copy_upload=False)
        decision = final.get("final_status", "failed")
        rd = final.get("readiness", {})
        cost = store.run_cost(final["run_id"])
        row = {**lab, "decision": decision, "outcome": outcome(decision), "score": rd.get("score"),
               "classic": rd.get("classic_score"), "context": rd.get("context_score"),
               "seconds": round(time.time() - t0, 2), "cost_usd": round(cost, 6),
               "registry_status": (final.get("registry") or {}).get("status")}
        if lab["variant"] == "clean" and lab["source"] in gt and final.get("metadata"):
            acc = metadata_accuracy(final["metadata"], gt[lab["source"]])
            row["metadata_acc"] = json.dumps(acc)
        rows.append(row)
        print(f"[{i}/{len(labels)}] {lab['file']:<60} expected={lab['expected']:<18} -> {decision:<10} "
              f"score={rd.get('score')}  ({row['seconds']}s, ${cost:.4f})")

    # ---------------- metrics ----------------
    gate = [r for r in rows if r["expected"] in ("ready", "not_ready")]
    tp = sum(1 for r in gate if r["expected"] == "not_ready" and r["outcome"] == "not_ready")
    fp = sum(1 for r in gate if r["expected"] == "ready" and r["outcome"] == "not_ready")
    fn = sum(1 for r in gate if r["expected"] == "not_ready" and r["outcome"] != "not_ready")
    tn = sum(1 for r in gate if r["expected"] == "ready" and r["outcome"] == "ready")
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    per_variant = {}
    for r in rows:
        v = per_variant.setdefault(r["variant"], {"n": 0, "flagged_not_ready": 0, "approved": 0, "duplicate": 0})
        v["n"] += 1
        v["flagged_not_ready"] += r["outcome"] == "not_ready"
        v["approved"] += r["outcome"] == "ready"
        v["duplicate"] += r["outcome"] == "duplicate"
    dups = [r for r in rows if r["expected"] == "duplicate"]
    conv = [r for r in rows if r["expected"] == "duplicate_or_ready"]
    field_hits: dict[str, list] = {}
    for r in rows:
        for k, v in json.loads(r.get("metadata_acc") or "{}").items():
            field_hits.setdefault(k, []).append(v)
    # Operational view: a degraded file that is reused as a duplicate also never enters the vector DB.
    bad = [r for r in rows if r["expected"] == "not_ready"]
    good = [r for r in rows if r["expected"] in ("ready", "duplicate_or_ready")]
    kept_out = sum(1 for r in bad if r["outcome"] != "ready")
    good_ok = sum(1 for r in good if r["outcome"] in ("ready", "duplicate"))
    summary = {
        "name": args.name, "provider": settings["llm"]["provider"],
        "neural_classifier": bool(settings.get("neural_dq", {}).get("enabled")) and not args.no_neural,
        "models": {a: settings["agents"][a]["model"] for a in settings["agents"]},
        "n_files": len(rows),
        "gate_confusion": {"tp_not_ready_caught": tp, "fp_ready_flagged": fp, "fn_not_ready_missed": fn,
                           "tn_ready_approved": tn},
        "gate_precision": round(precision, 3), "gate_recall": round(recall, 3), "gate_f1": round(f1, 3),
        "degraded_kept_out_of_vector_db": f"{kept_out}/{len(bad)}",
        "clean_content_available_in_vector_db": f"{good_ok}/{len(good)}",
        "per_variant": per_variant,
        "exact_duplicate_detection": f"{sum(r['outcome'] == 'duplicate' for r in dups)}/{len(dups)}",
        "cross_format_duplicate_detection": f"{sum(r['outcome'] == 'duplicate' for r in conv)}/{len(conv)}",
        "metadata_field_accuracy": {k: round(sum(v) / len(v), 3) for k, v in field_hits.items()},
        "total_cost_usd": round(sum(r["cost_usd"] for r in rows), 4),
        "mean_seconds_per_doc": round(sum(r["seconds"] for r in rows) / max(1, len(rows)), 2),
    }
    with open(work / "results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader()
        w.writerows(rows)
    (work / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nResults written to {work}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
