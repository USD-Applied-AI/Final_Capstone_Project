"""Ingestion agent: any supported format -> pages, headings, sections."""
from __future__ import annotations

from .. import config as cfg
from ..parsing import parse_file, split_sections
from .base import AgentResult, Ctx


def ingestion_agent(state: dict, ctx: Ctx) -> AgentResult:
    """Parse and clean the file, split it into sections and report structural statistics."""
    max_pages = cfg.get(ctx.settings, "ingestion.max_pages", 600)
    min_chars = cfg.get(ctx.settings, "ingestion.min_chars_per_page", 200)
    parsed = parse_file(state["file_path"], max_pages=max_pages,
                        table_scan_pages=cfg.get(ctx.settings, "ingestion.table_scan_pages", 5))
    sections = split_sections(parsed)

    low_text = [p.number for p in parsed.pages if p.chars < min_chars]
    scanned = [p.number for p in parsed.pages if p.chars < 50 and p.image_count > 0]
    full_text = parsed.full_text
    stats = {
        "file_type": parsed.file_type,
        "pages": parsed.n_pages,
        "characters": len(full_text),
        "words": len(full_text.split()),
        "headings_detected": len(parsed.headings),
        "toc_entries": sum(1 for h in parsed.headings if h.in_toc),
        "sections": len(sections),
        "tables_detected": parsed.tables_count,
        "low_text_pages": len(low_text),
        "scanned_pages_without_text": len(scanned),
        "warnings": parsed.warnings,
        "cleaning": parsed.cleaning,
        "properties": parsed.properties,
    }
    warnings = list(parsed.warnings)
    if scanned:
        warnings.append(f"{len(scanned)} page(s) look scanned (image only, no text layer) - OCR required: "
                        f"pages {scanned[:10]}{'...' if len(scanned) > 10 else ''}")
    status = "warning" if warnings or not full_text.strip() else "ok"
    summary = (f"Parsed {parsed.file_type.upper()}: {parsed.n_pages} pages, {stats['words']:,} words, "
               f"{len(sections)} sections, {parsed.tables_count} tables, {len(low_text)} low-text pages. "
               f"Cleaning removed {parsed.cleaning.get('boilerplate_lines_removed', 0)} header/footer lines, "
               f"{parsed.cleaning.get('page_number_lines_removed', 0)} page numbers, fixed "
               f"{parsed.cleaning.get('hyphen_breaks_fixed', 0)} hyphenation breaks.")
    if warnings:
        summary += " " + " ".join(warnings)
    return AgentResult(
        updates={
            "file_type": parsed.file_type,
            "pages": [{"number": p.number, "text": p.text, "chars": p.chars, "images": p.image_count}
                      for p in parsed.pages],
            "headings": [{"text": h.text, "page": h.page, "level": h.level, "in_toc": h.in_toc}
                         for h in parsed.headings],
            "sections": sections,
            "full_text": full_text,
            "parse_stats": stats,
        },
        summary=summary, status=status,
        details={**stats, "low_text_page_numbers": low_text[:50], "scanned_page_numbers": scanned[:50],
                 "section_titles": [s["title"] for s in sections[:80]]},
    )
