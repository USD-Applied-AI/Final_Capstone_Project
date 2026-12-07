"""Format-specific parsers (PDF, DOCX, PPTX, TXT/MD) producing a common ParsedDocument."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED = {".pdf": "pdf", ".docx": "docx", ".pptx": "pptx", ".txt": "txt", ".md": "txt"}

HEADING_NUMBERED = re.compile(r"^\s*(\d{1,2}(?:\.\d{1,2}){0,3})\.?\s+([A-Z][^\n]{2,90})$")
HEADING_APPENDIX = re.compile(r"^\s*(appendix|section|annex)\s+[A-Z0-9IVX]{1,4}[.:\s-]+[A-Za-z][^\n]{2,80}$", re.I)
TOC_LINE = re.compile(r"(\.{4,}|\s{3,})\s*\d{1,4}\s*$")


@dataclass
class Page:
    """One page (or synthetic page for DOCX/TXT) of extracted text."""
    number: int
    text: str
    image_count: int = 0

    @property
    def chars(self) -> int:
        """Number of non-whitespace-trimmed characters on the page."""
        return len(self.text.strip())


@dataclass
class Heading:
    """A detected section heading and whether it came from the table of contents."""
    text: str
    page: int
    level: int = 1
    in_toc: bool = False


@dataclass
class ParsedDocument:
    """Common parser output for every format: pages, headings, tables, warnings and cleaning report."""
    file_type: str
    pages: list[Page] = field(default_factory=list)
    headings: list[Heading] = field(default_factory=list)
    tables_count: int = 0
    warnings: list[str] = field(default_factory=list)
    properties: dict = field(default_factory=dict)
    cleaning: dict = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        """All pages joined with blank lines."""
        return "\n\n".join(p.text for p in self.pages)

    @property
    def n_pages(self) -> int:
        """Number of pages parsed."""
        return len(self.pages)


def detect_type(filename: str) -> str | None:
    """Map a filename to a supported format key, or None if unsupported."""
    return SUPPORTED.get(Path(filename).suffix.lower())


def parse_file(path: str | Path, max_pages: int = 600, table_scan_pages: int = 5,
               clean: bool = True) -> ParsedDocument:
    """Parse any supported file into pages/headings; optionally apply data cleaning (see cleaning.py)."""
    path = Path(path)
    ftype = detect_type(path.name)
    if ftype is None:
        raise ValueError(f"Unsupported file type: {path.suffix}. Supported: {', '.join(SUPPORTED)}")
    parser = {"pdf": _parse_pdf, "docx": _parse_docx, "pptx": _parse_pptx, "txt": _parse_txt}[ftype]
    doc = _parse_pdf(path, max_pages, table_scan_pages) if ftype == "pdf" else parser(path, max_pages)
    if clean:
        from .cleaning import clean_pages

        cleaned, doc.cleaning = clean_pages([p.text for p in doc.pages])
        for page, text in zip(doc.pages, cleaned):
            page.text = text
    if ftype in ("pdf", "txt"):
        doc.headings = detect_headings(doc.pages)
    return doc


# --------------------------------------------------------------------------- PDF
def _parse_pdf(path: Path, max_pages: int, table_scan_pages: int = 5) -> ParsedDocument:
    import pymupdf as fitz

    doc = ParsedDocument("pdf")
    with fitz.open(path) as pdf:
        doc.properties = {k: v for k, v in (pdf.metadata or {}).items() if v}
        total = pdf.page_count
        if total > max_pages:
            doc.warnings.append(f"Document has {total} pages; only the first {max_pages} were parsed.")
        table_budget = table_scan_pages  # table detection is slow (~0.5 s/page); sample the first N pages
        for i in range(min(total, max_pages)):
            page = pdf[i]
            text = page.get_text("text", sort=True)
            images = len(page.get_images(full=False))
            doc.pages.append(Page(i + 1, _clean(text), images))
            if i < table_budget:
                try:
                    doc.tables_count += len(page.find_tables().tables)
                except Exception:
                    pass
        if pdf.is_encrypted:
            doc.warnings.append("PDF is encrypted.")
    return doc


# --------------------------------------------------------------------------- DOCX
def _parse_docx(path: Path, max_pages: int) -> ParsedDocument:
    import docx
    from docx.oxml.ns import qn

    d = docx.Document(str(path))
    doc = ParsedDocument("docx")
    cp = d.core_properties
    doc.properties = {k: str(getattr(cp, k)) for k in ("title", "author", "created", "modified", "revision")
                      if getattr(cp, k, None)}
    # DOCX has no fixed pages: emit a synthetic page every ~3000 characters, preserving order of
    # paragraphs and tables as they appear in the body.
    buf: list[str] = []
    page_no = 1
    size = 0

    def flush():
        nonlocal buf, size, page_no
        if buf:
            doc.pages.append(Page(page_no, _clean("\n".join(buf))))
            page_no += 1
            buf, size = [], 0

    body = d.element.body
    for child in body.iterchildren():
        if child.tag == qn("w:p"):
            para = docx.text.paragraph.Paragraph(child, d)
            text = para.text.strip()
            if not text:
                continue
            style = (para.style.name or "").lower() if para.style is not None else ""
            if style.startswith("heading") or style == "title":
                level = int(re.sub(r"\D", "", style) or 1)
                doc.headings.append(Heading(text, page_no, level))
            buf.append(text)
            size += len(text)
        elif child.tag == qn("w:tbl"):
            table = docx.table.Table(child, d)
            doc.tables_count += 1
            for row in table.rows:
                cells = []
                for c in row.cells:
                    t = c.text.strip()
                    if t and (not cells or cells[-1] != t):
                        cells.append(t)
                if cells:
                    line = " | ".join(cells)
                    buf.append(line)
                    size += len(line)
        if size > 3000:
            flush()
        if page_no > max_pages:
            doc.warnings.append(f"Document truncated at {max_pages} synthetic pages.")
            break
    flush()
    if not doc.headings:
        doc.headings = detect_headings(doc.pages)
    return doc


# --------------------------------------------------------------------------- PPTX
def _parse_pptx(path: Path, max_pages: int) -> ParsedDocument:
    from pptx import Presentation

    prs = Presentation(str(path))
    doc = ParsedDocument("pptx")
    for i, slide in enumerate(prs.slides, start=1):
        if i > max_pages:
            doc.warnings.append(f"Only the first {max_pages} slides were parsed.")
            break
        parts, images = [], 0
        title = slide.shapes.title.text.strip() if slide.shapes.title is not None and slide.shapes.title.has_text_frame else ""
        if title:
            doc.headings.append(Heading(title, i, 1))
        for shape in slide.shapes:
            if shape.shape_type == 13:  # picture
                images += 1
            if getattr(shape, "has_table", False) and shape.has_table:
                doc.tables_count += 1
                for row in shape.table.rows:
                    parts.append(" | ".join(c.text.strip() for c in row.cells if c.text.strip()))
            elif shape.has_text_frame:
                t = shape.text_frame.text.strip()
                if t:
                    parts.append(t)
        if slide.has_notes_slide:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(f"[Speaker notes] {notes}")
        doc.pages.append(Page(i, _clean("\n".join(parts)), images))
    return doc


# --------------------------------------------------------------------------- TXT
def _parse_txt(path: Path, max_pages: int) -> ParsedDocument:
    raw = path.read_bytes()
    doc = ParsedDocument("txt")
    for enc in ("utf-8", "utf-16", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            if enc != "utf-8":
                doc.warnings.append(f"Decoded as {enc} (not UTF-8).")
            break
        except UnicodeDecodeError:
            continue
    # split on form feeds if present, else every ~3000 chars at paragraph boundaries
    chunks = text.split("\f") if "\f" in text else _split_paragraph_pages(text, 3000)
    for i, c in enumerate(chunks[:max_pages], start=1):
        doc.pages.append(Page(i, _clean(c)))
    if len(chunks) > max_pages:
        doc.warnings.append(f"Text truncated at {max_pages} pages.")
    return doc


def _split_paragraph_pages(text: str, size: int) -> list[str]:
    out, buf, n = [], [], 0
    for para in re.split(r"\n\s*\n", text):
        buf.append(para)
        n += len(para)
        if n >= size:
            out.append("\n\n".join(buf))
            buf, n = [], 0
    if buf:
        out.append("\n\n".join(buf))
    return out or [""]


# --------------------------------------------------------------------------- helpers
def _clean(text: str) -> str:
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def detect_headings(pages: list[Page]) -> list[Heading]:
    """Heuristic heading detection for formats without structural markup."""
    found: list[Heading] = []
    for p in pages:
        for line in p.text.split("\n"):
            s = line.strip()
            if not (3 <= len(s) <= 110):
                continue
            in_toc = bool(TOC_LINE.search(s))
            s_clean = TOC_LINE.sub("", s).strip(" .")
            m = HEADING_NUMBERED.match(s_clean)
            if m and not s_clean.endswith((",", ";")) and len(s_clean.split()) <= 14:
                level = m.group(1).count(".") + 1
                found.append(Heading(s_clean, p.number, level, in_toc))
                continue
            if HEADING_APPENDIX.match(s_clean):
                found.append(Heading(s_clean, p.number, 1, in_toc))
                continue
            letters = re.sub(r"[^A-Za-z]", "", s_clean)
            if (len(letters) >= 6 and s_clean.isupper() and len(s_clean.split()) <= 10
                    and not s_clean.endswith(".")):
                found.append(Heading(s_clean, p.number, 1, in_toc))
    return found


def split_sections(parsed: ParsedDocument) -> list[dict]:
    """Split the document into sections using detected (non-TOC) headings."""
    body_heads = [h for h in parsed.headings if not h.in_toc]
    text_by_page = {p.number: p.text for p in parsed.pages}
    if not body_heads:
        return [{"title": "Document", "page": 1, "text": parsed.full_text}]
    sections: list[dict] = []
    current = {"title": "Front matter", "page": 1, "lines": []}
    head_lookup: dict[tuple[int, str], Heading] = {(h.page, h.text): h for h in body_heads}
    for pno in sorted(text_by_page):
        for line in text_by_page[pno].split("\n"):
            key = (pno, TOC_LINE.sub("", line.strip()).strip(" ."))
            if key in head_lookup:
                if current["lines"]:
                    sections.append(current)
                current = {"title": key[1], "page": pno, "lines": []}
            current["lines"].append(line)
    if current["lines"]:
        sections.append(current)
    return [{"title": s["title"], "page": s["page"], "text": "\n".join(s["lines"]).strip()}
            for s in sections if "\n".join(s["lines"]).strip()]
