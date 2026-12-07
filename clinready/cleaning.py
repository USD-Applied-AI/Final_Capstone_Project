"""Data cleaning for extracted document text.

Applied to every parsed document before any agent sees it (and to the training corpus):

1. Running headers / footers - short lines that repeat on a large share of pages (sponsor name, protocol
   number, "Confidential") are removed: they add no information and pollute every chunk and embedding.
2. Page-number lines ("Page 3 of 87", "- 12 -", bare numbers).
3. Hyphenated line breaks ("treat-\nment" -> "treatment").
4. Whitespace normalisation (tabs, runs of spaces, 3+ blank lines).
5. Control / zero-width characters.

Every removal is counted so the cleaning report can be shown in the trace and analysed in EDA.
"""
from __future__ import annotations

import re
from collections import Counter

PAGE_NUM = re.compile(r"^\s*(?:page\s+\d+(?:\s+of\s+\d+)?|-?\s*\d{1,4}\s*-?|\d{1,4}\s*/\s*\d{1,4})\s*$", re.I)
HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
CONTROL = re.compile(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f​-‏﻿]")


def _norm_line(line: str) -> str:
    """Normalise a line for repetition counting (digits masked so 'Page 3' and 'Page 4' match)."""
    return re.sub(r"\d+", "#", line.strip().lower())


def find_boilerplate(pages: list[str], min_share: float = 0.4, max_len: int = 120) -> set[str]:
    """Lines (normalised) that appear on at least `min_share` of pages - running headers/footers."""
    if len(pages) < 4:
        return set()
    counts: Counter = Counter()
    for text in pages:
        lines = {_norm_line(l) for l in text.split("\n") if 0 < len(l.strip()) <= max_len}
        counts.update(lines)
    threshold = max(3, int(len(pages) * min_share))
    return {line for line, c in counts.items() if c >= threshold and len(line) > 2}


def clean_pages(pages: list[str]) -> tuple[list[str], dict]:
    """Clean a list of page texts. Returns (cleaned_pages, report)."""
    boiler = find_boilerplate(pages)
    report = {"boilerplate_patterns": len(boiler), "boilerplate_lines_removed": 0, "page_number_lines_removed": 0,
              "hyphen_breaks_fixed": 0, "control_chars_removed": 0, "chars_before": sum(len(p) for p in pages)}
    out = []
    for text in pages:
        report["control_chars_removed"] += len(CONTROL.findall(text))
        text = CONTROL.sub("", text)
        kept = []
        for line in text.split("\n"):
            if boiler and _norm_line(line) in boiler:
                report["boilerplate_lines_removed"] += 1
                continue
            if PAGE_NUM.match(line):
                report["page_number_lines_removed"] += 1
                continue
            kept.append(line)
        text = "\n".join(kept)
        report["hyphen_breaks_fixed"] += len(HYPHEN_BREAK.findall(text))
        text = HYPHEN_BREAK.sub(r"\1\2", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r" *\n *", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        out.append(text.strip())
    report["chars_after"] = sum(len(p) for p in out)
    report["chars_removed_pct"] = round(100 * (1 - report["chars_after"] / max(1, report["chars_before"])), 2)
    report["examples"] = sorted(boiler)[:8]
    return out, report
