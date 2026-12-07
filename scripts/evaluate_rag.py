"""Hypothesis 2: does a readiness-GATED knowledge base give better RAG answers than an UNGATED one?

Builds two isolated knowledge bases from the same labeled evaluation set:
  * gated   - normal ClinReady pipeline (only approved documents are vectorized)
  * ungated - identical pipeline with the gate disabled (every non-duplicate document is vectorized)
then asks registry-derived questions (sponsor, phase, enrollment, condition, primary endpoint) of each
and scores RAGAS-style metrics:

  context_precision  share of retrieved passages that come from a clean source of the right trial
  context_recall     does any retrieved passage contain the ground-truth answer?
  answer_correctness token recall of the ground-truth answer in the generated answer
  faithfulness       are the answer's statements supported by the retrieved context? (LLM judge when an
                     LLM is configured; lexical support otherwise)

Usage:
    python scripts/evaluate_rag.py --set data/eval/set1 --name rag_offline
    python scripts/evaluate_rag.py --set data/eval/set1 --name rag_groq --provider groq
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from clinready import config as cfg  # noqa: E402
from clinready import textutil as tu  # noqa: E402
from clinready.db import Store  # noqa: E402
from clinready.llm import LLMClient  # noqa: E402
from clinready.orchestrator import run_pipeline  # noqa: E402
from clinready.rag import ask  # noqa: E402
from clinready.vectorstore import VectorStore  # noqa: E402

JUDGE_SYSTEM = "You grade RAG answers. Respond with a single JSON object only."
JUDGE_USER = """Question: {q}
Retrieved context:
{ctx}

Answer: {a}

Score faithfulness: the fraction (0-1) of factual statements in the answer that are directly supported by
the context. An answer that says the information is not available scores 1 if the context indeed lacks it.
Return JSON: {{"faithfulness": float, "reason": str}}"""


def build_kb(eval_dir: Path, labels: list[dict], settings: dict, work: Path) -> tuple[Store, VectorStore]:
    """Process every file into an isolated knowledge base (registry + vector store)."""
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    store = Store(work / "clinready.db")
    vs = VectorStore(settings, path=work / "vectorstore")
    for lab in labels:
        run_pipeline(eval_dir / lab["file"], lab["file"], settings=settings, store=store,
                     vectorstore_factory=lambda: vs, copy_upload=False)
    return store, vs


def questions_from_truth(gt: dict, sources: set[str]) -> list[dict]:
    """Questions with reference answers derived from the registry records."""
    qs = []
    for src, t in gt.items():
        if src not in sources or not t.get("nct_id"):
            continue
        n = t["nct_id"]
        if t.get("sponsor"):
            qs.append({"nct": n, "q": f"Who is the sponsor of trial {n}?", "truth": t["sponsor"]})
        if t.get("target_enrollment"):
            qs.append({"nct": n, "q": f"How many participants are planned to be enrolled in {n}?",
                       "truth": str(t["target_enrollment"])})
        if t.get("primary_endpoints"):
            qs.append({"nct": n, "q": f"What is the primary endpoint of study {n}?", "truth": t["primary_endpoints"][0]})
        if t.get("conditions"):
            qs.append({"nct": n, "q": f"Which disease or condition is studied in {n}?", "truth": t["conditions"][0]})
        if t.get("interventions"):
            qs.append({"nct": n, "q": f"What intervention is being tested in {n}?", "truth": t["interventions"][0]})
    return qs


def recall_tokens(text: str, truth: str) -> float:
    """Share of the reference answer's content words found in a text."""
    tt = [w for w in tu.normalize(truth).split() if w not in tu.STOPWORDS]
    if not tt:
        return 0.0
    body = " " + tu.normalize(text) + " "
    return sum(1 for w in tt if f" {w} " in body) / len(tt)


def lexical_faithfulness(answer: str, context: str) -> float:
    """Share of answer sentences whose content words are supported by the context."""
    sents = [s for s in re.split(r"(?<=[.!?])\s+|\n", re.sub(r"\[\d+\]", "", answer)) if len(s.split()) >= 4]
    if not sents:
        return 1.0
    ctx = " " + tu.normalize(context) + " "
    ok = 0
    for s in sents:
        toks = [w for w in tu.normalize(s).split() if w not in tu.STOPWORDS and len(w) > 2]
        if toks and sum(1 for w in toks if f" {w} " in ctx) / len(toks) >= 0.6:
            ok += 1
    return ok / len(sents)


def evaluate(kind: str, store: Store, vs: VectorStore, settings: dict, qs: list[dict], variant_of: dict) -> list[dict]:
    """Ask every question of one knowledge base and score the RAGAS-style metrics."""
    judge = LLMClient(settings, store)
    out = []
    for q in qs:
        res = ask(q["q"], settings=settings, store=store, vectorstore=vs)
        srcs = res["sources"]
        context = "\n\n".join(s["text"] for s in srcs)
        clean_right = [s for s in srcs if s["metadata"].get("nct_id") == q["nct"]
                       and variant_of.get(s["metadata"].get("filename"), "clean").startswith("clean")]
        cp = len(clean_right) / len(srcs) if srcs else 0.0
        cr = float(any(recall_tokens(s["text"], q["truth"]) >= 0.6 for s in srcs))
        ac = recall_tokens(res["answer"], q["truth"])
        if judge.is_offline:
            faith = lexical_faithfulness(res["answer"], context)
        else:
            try:
                j, _ = judge.json("rag_chat", "eval_faithfulness_judge", JUDGE_SYSTEM,
                                  JUDGE_USER.format(q=q["q"], ctx=context[:6000], a=res["answer"]))
                faith = float(j.get("faithfulness", 0))
            except Exception:
                faith = lexical_faithfulness(res["answer"], context)
        out.append({"kb": kind, **q, "answer": res["answer"][:500], "context_precision": round(cp, 3),
                    "context_recall": cr, "answer_correctness": round(ac, 3), "faithfulness": round(faith, 3),
                    "n_sources": len(srcs)})
        print(f"[{kind}] {q['q'][:70]:<70} CP={cp:.2f} CR={cr:.0f} AC={ac:.2f} F={faith:.2f}")
    return out


def main() -> int:
    """Build gated and ungated knowledge bases and compare them."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default=str(ROOT / "data/eval/set1"))
    ap.add_argument("--name", default="rag_eval")
    ap.add_argument("--provider", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--embedding", default=None)
    args = ap.parse_args()

    eval_dir = Path(args.set)
    labels = list(csv.DictReader(open(eval_dir / "labels.csv", encoding="utf-8")))
    order = {"clean": 0, "clean_converted": 2, "exact_copy": 3}
    labels.sort(key=lambda r: order.get(r["variant"], 1))
    gt = json.loads((eval_dir / "ground_truth.json").read_text(encoding="utf-8"))
    variant_of = {r["file"]: r["variant"] for r in labels}

    gated = cfg.load_settings()
    if args.provider:
        gated["llm"]["provider"] = args.provider
    if args.model:
        for a in gated["agents"].values():
            a["model"] = args.model
    if args.embedding:
        gated["embedding"]["provider"] = args.embedding
    ungated = copy.deepcopy(gated)
    ungated["scoring"].update({"approve_threshold": 0, "remediate_threshold": 0, "min_text_chars": 0,
                               "block_on_high_risk_phi": False})

    base = ROOT / "data/eval/runs" / args.name
    print("Building GATED knowledge base...")
    g_store, g_vs = build_kb(eval_dir, labels, gated, base / "gated")
    print("Building UNGATED knowledge base...")
    u_store, u_vs = build_kb(eval_dir, labels, ungated, base / "ungated")

    sources = {r["source"] for r in labels}
    qs = questions_from_truth(gt, sources)
    print(f"{len(qs)} questions")
    rows = evaluate("gated", g_store, g_vs, gated, qs, variant_of) + \
        evaluate("ungated", u_store, u_vs, ungated, qs, variant_of)

    metrics = ["context_precision", "context_recall", "answer_correctness", "faithfulness"]
    summary = {"name": args.name, "provider": gated["llm"]["provider"], "n_questions": len(qs),
               "chunks": {"gated": g_vs.count(), "ungated": u_vs.count()}}
    for kb in ("gated", "ungated"):
        sub = [r for r in rows if r["kb"] == kb]
        summary[kb] = {m: round(sum(r[m] for r in sub) / max(1, len(sub)), 3) for m in metrics}
    summary["delta_gated_minus_ungated"] = {m: round(summary["gated"][m] - summary["ungated"][m], 3) for m in metrics}
    with open(base / "rag_results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["kb"])
        w.writeheader()
        w.writerows(rows)
    (base / "rag_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
