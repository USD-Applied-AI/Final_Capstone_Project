"""Build report drafts from the AAI-590 Capstone template.

    python report/build_report.py --sections intro --out Assignment_1/ClinReady_Assignment1_Introduction.docx
    python report/build_report.py --sections intro data --out ...

Keeps the template's title block, styles, two-column layout, caption and Works Cited formatting; removes the
template's guidance/example sections; fills the requested sections; builds the Works Cited from the citations
used by the included sections (alphabetical, APA 7, hanging indent).
"""
from __future__ import annotations

import argparse
import copy
import re
import sys
from pathlib import Path

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "report"))
import content as C  # noqa: E402

TEMPLATE = ROOT / "AAI590 Capstone Project Template (1).docx"
W = qn("w:p"), qn("w:tbl")


def _text(el) -> str:
    return "".join(t.text or "" for t in el.iter(qn("w:t")))


def _is_heading1(el) -> bool:
    ps = el.find(qn("w:pPr") + "/" + qn("w:pStyle")) if el.tag == qn("w:p") else None
    return ps is not None and ps.get(qn("w:val")) == "Heading1"


def _body_children(d):
    return [c for c in d.element.body.iterchildren() if c.tag in W]


def _find_heading(d, startswith: str):
    for el in _body_children(d):
        if _is_heading1(el) and re.sub(r"\s", "", _text(el)).lower().startswith(re.sub(r"\s", "", startswith).lower()):
            return el
    return None


def _section_body(d, heading_el):
    """Elements after a Heading1 up to (not incl.) the next Heading1 or the 'Works Cited' paragraph."""
    out, started = [], False
    for el in _body_children(d):
        if el is heading_el:
            started = True
            continue
        if started:
            if _is_heading1(el) or _text(el).strip() == "Works Cited":
                break
            out.append(el)
    return out


def _remove(el):
    # never delete a paragraph carrying a section break - just empty it
    if el.find(".//" + qn("w:sectPr")) is not None:
        for r in el.findall(qn("w:r")):
            el.remove(r)
        return
    el.getparent().remove(el)


class Writer:
    """Inserts content before an anchor element, cloning the template's paragraph formatting."""

    def __init__(self, d, body_proto, ref_proto):
        self.d = d
        self.body_proto = body_proto
        self.ref_proto = ref_proto

    def _new_p(self, anchor, proto=None, style=None):
        if proto is not None:
            p = copy.deepcopy(proto)
            for child in list(p):
                if child.tag != qn("w:pPr"):
                    p.remove(child)
        else:
            p = self.d.add_paragraph().paragraph_format.element if False else copy.deepcopy(self.body_proto)
            for child in list(p):
                if child.tag != qn("w:pPr"):
                    p.remove(child)
        anchor.addprevious(p)
        para = docx.text.paragraph.Paragraph(p, self.d._body)
        if style:
            para.style = self.d.styles[style]
        return para

    def para(self, anchor, text):
        """Insert a justified body paragraph."""
        p = self._new_p(anchor)
        p.add_run(text)
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        return p

    def h2(self, anchor, text):
        """Insert a level-2 heading."""
        p = self._new_p(anchor, style="Heading 2")
        p.add_run(text)

    def figure(self, anchor, file, label, caption, width=3.25):
        """Insert a centred figure with the template's two-line caption below it."""
        p = self._new_p(anchor)
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(C.FIG / file), width=Inches(width))
        c1 = self._new_p(anchor, style="Caption")
        c1.add_run(label)
        c1.paragraph_format.keep_with_next = True
        c2 = self._new_p(anchor, style="Caption")
        c2.add_run(caption)

    def table(self, anchor, label, caption, header, rows, widths):
        """Insert a captioned table with a shaded header row."""
        c1 = self._new_p(anchor, style="Caption"); c1.add_run(label); c1.paragraph_format.keep_with_next = True
        c2 = self._new_p(anchor, style="Caption"); c2.add_run(caption); c2.paragraph_format.keep_with_next = True
        t = self.d.add_table(rows=1 + len(rows), cols=len(header))
        t.style = self.d.styles["Table Grid"]
        t.autofit = False
        for i, row in enumerate([header] + rows):
            for j, val in enumerate(row):
                cell = t.cell(i, j)
                cell.width = Inches(widths[j])
                cp = cell.paragraphs[0]
                run = cp.add_run(str(val))
                run.font.size = Pt(7.5)
                run.bold = i == 0
                cp.paragraph_format.space_after = Pt(0)
                cp.paragraph_format.space_before = Pt(0)
                if i == 0:
                    shd = cell._tc.get_or_add_tcPr()
                    el = shd.makeelement(qn("w:shd"), {qn("w:val"): "clear", qn("w:color"): "auto", qn("w:fill"): "EEF3FB"})
                    shd.append(el)
        anchor.addprevious(t._tbl)
        spacer = self._new_p(anchor)
        spacer.paragraph_format.space_after = Pt(2)

    def ref(self, anchor, runs):
        """Insert one Works Cited entry (APA, hanging indent, italic runs)."""
        p = self._new_p(anchor, proto=self.ref_proto)
        for text, italic in runs:
            r = p.add_run(text)
            r.italic = italic


def write_blocks(w: Writer, anchor, blocks):
    """Write paragraphs, sub-headings, figures and tables before an anchor element."""
    for b in blocks:
        kind = b[0]
        if kind == "p":
            w.para(anchor, b[1])
        elif kind == "h2":
            w.h2(anchor, b[1])
        elif kind == "fig":
            w.figure(anchor, b[1], b[2], b[3])
        elif kind == "table":
            w.table(anchor, *b[1:])


def build(sections: list[str], out: Path, extra: dict | None = None, abstract: bool = True,
          note: str | None = None, cite_from: list[str] | None = None) -> Path:
    """cite_from: sections whose references go into Works Cited (default: the included sections)."""
    extra = extra or {}
    d = docx.Document(str(TEMPLATE))
    body = d.element.body
    paras = d.paragraphs

    # ---- title block --------------------------------------------------------------------------------
    def set_text(p, text):
        for hl in p._p.findall(qn("w:hyperlink")):  # e.g. the template's placeholder e-mail link
            p._p.remove(hl)
        for r in p.runs[1:]:
            r._r.getparent().remove(r._r)
        p.runs[0].text = text

    set_text(paras[0], C.TITLE)
    set_text(paras[1], C.SUBTITLE)
    set_text(paras[4], C.AUTHOR)
    set_text(paras[6], "Shiley Marcos School of Engineering / University of San Diego")
    for p in paras[7:15]:  # second and third author blocks
        _remove(p._p)
    for cols in body.iter(qn("w:cols")):
        if cols.get(qn("w:num")) == "3":
            del cols.attrib[qn("w:num")]

    # prototypes for cloning formatting
    intro_h = _find_heading(d, "1 Introduction")
    body_proto = copy.deepcopy(_section_body(d, intro_h)[0])
    works = next(el for el in _body_children(d) if _text(el).strip() == "Works Cited")
    refs_existing = []
    el = works.getnext()
    while el is not None:
        if el.tag == qn("w:p") and _text(el).strip():
            refs_existing.append(el)
        el = el.getnext()
    ref_proto = copy.deepcopy(refs_existing[0])
    w = Writer(d, body_proto, ref_proto)

    # ---- remove template guidance sections ---------------------------------------------------------
    for name in ("GENERAL WRITING GUIDELINES", "7FORMATTING EXAMPLES", "ACKNOWLEDGMENTS"):
        h = _find_heading(d, name)
        if h is not None:
            for e in _section_body(d, h):
                _remove(e)
            _remove(h)

    # ---- abstract / keywords --------------------------------------------------------------------------
    for name, blocks in (("ABSTRACT", C.ABSTRACT if abstract else None), ("KEYWORDS", [("p", C.KEYWORDS)])):
        h = _find_heading(d, name)
        old = _section_body(d, h)
        anchor = old[-1].getnext() if old else h.getnext()
        for e in old:
            _remove(e)
        if blocks:
            write_blocks(w, anchor, blocks)
        else:
            _remove(h)

    # ---- numbered sections ------------------------------------------------------------------------------
    template_heads = {"intro": "1 Introduction", "data": "2 Data Summary", "lit": "3 Literature Review",
                      "methods": "4 Methodology", "results": "5 Results", "conclusion": "6Conclusion"}
    cites: list[str] = []
    for key, head_text in template_heads.items():
        h = _find_heading(d, head_text)
        old = _section_body(d, h)
        nxt = (old[-1] if old else h).getnext()
        for e in old:
            _remove(e)
        if key in sections:
            title, blocks, sec_cites = extra.get(key) or C.SECTIONS[key]
            # normalise template heading typo ("6Conclusion") to the section title
            for t in h.iter(qn("w:t")):
                t.text = ""
            next(h.iter(qn("w:t"))).text = title.replace(" ", " ", 1)  # template uses an em-space
            write_blocks(w, nxt, blocks)
            cites += sec_cites
        else:
            _remove(h)

    for key in cite_from or []:
        cites += (extra.get(key) or C.SECTIONS[key])[2]
    if note:
        anchor = _find_heading(d, "ABSTRACT")
        p = w.para(anchor, note)
        for r in p.runs:
            r.italic = True
            r.font.size = Pt(8.5)

    # ---- works cited -----------------------------------------------------------------------------------
    for e in refs_existing:
        _remove(e)
    anchor = works.makeelement(qn("w:p"), {})   # temporary anchor right after the "Works Cited" line
    works.addnext(anchor)
    keys = sorted(set(cites), key=lambda k: "".join(t for t, _ in C.REFS[k]).lower())
    for k in keys:
        w.ref(anchor, C.REFS[k])
    anchor.getparent().remove(anchor)

    out.parent.mkdir(parents=True, exist_ok=True)
    d.save(str(out))
    return out


def main() -> int:
    """Command-line entry point."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--sections", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-abstract", action="store_true")
    a = ap.parse_args()
    print(build(a.sections, ROOT / a.out, abstract=not a.no_abstract))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
