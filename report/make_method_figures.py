"""Architecture diagram for the Methodology section.   python report/make_method_figures.py"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
INK, INK2 = "#191919", "#666666"
FILL = {"det": "#eef3fb", "llm": "#fdeee5", "nn": "#e6f6f1", "out_ok": "#e3f5e6", "out_hold": "#fff3d6",
        "out_bad": "#fbe3e3", "out_reuse": "#eeeeee"}


def box(ax, x, y, w, h, text, kind, sub=None):
    """Draw one rounded pipeline box with a title and optional subtitle."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.01,rounding_size=0.12",
                                fc=FILL[kind], ec="#9aa4b2", lw=.8))
    ax.text(x, y + (0.09 if sub else 0), text, ha="center", va="center", fontsize=7.2, color=INK, weight="bold")
    if sub:
        ax.text(x, y - 0.17, sub, ha="center", va="center", fontsize=5.8, color=INK2)


def arrow(ax, x1, y1, x2, y2, label=None, dashed=False, lx=0.0, ly=0.0):
    """Draw an arrow between two points, optionally dashed and labelled."""
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7, lw=.8, color="#6b7280",
                                 linestyle=(0, (3, 2)) if dashed else "-", shrinkA=0, shrinkB=0))
    if label:
        ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, fontsize=5.6, color=INK2, ha="center", va="center",
                bbox=dict(fc="white", ec="none", pad=.4))


def main() -> int:
    """Create the pipeline architecture diagram."""
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(3.4, 5.6))
    ax.set_xlim(0, 4.1); ax.set_ylim(-0.25, 11.4); ax.axis("off")
    cx, w, h = 1.55, 2.5, 0.62
    steps = [
        (10.8, "Upload: PDF / DOCX / PPTX / TXT", "det", None),
        (9.85, "1  Registry agent", "det", "SHA-256 file fingerprint"),
        (8.9, "2  Ingestion + cleaning", "det", "parse, headers/footers, sections"),
        (7.95, "3  Near-duplicate agent", "det", "MinHash, 128 perms, 5-shingles"),
        (7.0, "4  Metadata extraction", "llm", "LLM, JSON schema + evidence"),
        (6.05, "5  Classic DQ agent", "det", "9 rule-based dimensions"),
        (5.1, "6  Context DQ agent", "llm", "LLM-as-a-judge + section coverage"),
        (4.15, "7  Neural DQ agent", "nn", "fine-tuned transformer, 5 classes"),
        (3.2, "8  Readiness scoring", "det", "weighted score + hard rules"),
    ]
    for y, t, k, s in steps:
        box(ax, cx, y, w, h, t, k, s)
    for (y1, *_), (y2, *_) in zip(steps, steps[1:]):
        arrow(ax, cx, y1 - h / 2, cx, y2 + h / 2)
    # outcomes
    box(ax, 0.62, 1.95, 1.15, 0.56, "Approve", "out_ok", "9 vectorize")
    box(ax, 1.9, 1.95, 1.2, 0.56, "Remediate", "out_hold", "human review")
    box(ax, 3.3, 1.95, 1.05, 0.56, "Reject", "out_bad", "not AI-ready")
    for x in (0.62, 1.9, 3.3):
        arrow(ax, cx, 3.2 - h / 2, x, 1.95 + 0.28)
    box(ax, 0.85, 0.75, 1.6, 0.56, "Shared vector DB", "out_ok", "RAG assistant")
    arrow(ax, 0.62, 1.95 - 0.28, 0.62, 0.75 + 0.28)
    arrow(ax, 1.9, 1.95 - 0.28, 1.65, 0.75 + 0.1, "reviewer approves", dashed=True, lx=.35, ly=.08)
    box(ax, 3.5, 8.9, 1.15, 0.56, "Reuse", "out_reuse", "existing vectors")
    arrow(ax, cx + w / 2, 9.85, 3.5, 8.9 + 0.28, "exact dup", dashed=True, lx=.15, ly=.16)
    arrow(ax, cx + w / 2, 7.95, 3.5, 8.9 - 0.28, "near dup", dashed=True, lx=.2, ly=-.12)
    # legend
    for i, (k, lab) in enumerate([("det", "deterministic"), ("llm", "LLM agent"), ("nn", "trained model")]):
        ax.add_patch(FancyBboxPatch((0.05 + i * 1.32, -0.15), 0.22, 0.2, boxstyle="round,pad=0.01", fc=FILL[k], ec="#9aa4b2", lw=.6))
        ax.text(0.33 + i * 1.32, -0.05, lab, fontsize=5.8, va="center", color=INK2)
    fig.savefig(OUT / "fig_method_1_pipeline.png", dpi=300, bbox_inches="tight")
    print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
