"""Build the labeled AI-readiness evaluation set from downloaded ClinicalTrials.gov documents.

For each source PDF it writes:
  * clean variants in several formats (PDF original, DOCX, PPTX, TXT)       -> expected_ready = 1
  * degraded variants (OCR noise, missing sections, truncation, PHI,
    shuffled, structure lost, scanned image-only PDF)                       -> expected_ready = 0
  * an exact byte-copy (tests the registry / duplicate detection)          -> expected = duplicate

Usage:
    python scripts/build_eval_set.py --src data/raw/ctgov --out data/eval/set1 --max-docs 15
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from clinready.eval.degrade import DEGRADATIONS  # noqa: E402
from clinready.parsing import parse_file  # noqa: E402


def write_txt(text: str, path: Path) -> None:
    """Write text as a UTF-8 .txt file."""
    path.write_text(text, encoding="utf-8")


def write_docx(text: str, path: Path) -> None:
    """Write text as a Word document (short upper-case/numbered lines become headings)."""
    import docx

    d = docx.Document()
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        lines = para.split("\n")
        first = lines[0].strip()
        if len(first) < 100 and (first.isupper() or re.match(r"^\d+(\.\d+)*\s+[A-Z]", first)):
            d.add_heading(first[:200], level=2)
            lines = lines[1:]
        body = " ".join(lines).replace("\x0c", " ").strip()
        if body:
            d.add_paragraph(body)
    d.save(path)


def write_pptx(text: str, path: Path, chars_per_slide: int = 1400) -> None:
    """Write text as a PowerPoint deck, one section per slide."""
    from pptx import Presentation
    from pptx.util import Inches, Pt

    prs = Presentation()
    layout = prs.slide_layouts[1]
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    buf, title = [], None
    def flush():
        if not buf:
            return
        s = prs.slides.add_slide(layout)
        s.shapes.title.text = (title or buf[0].split("\n")[0])[:120]
        body = s.placeholders[1].text_frame
        body.text = "\n".join(buf)[:chars_per_slide * 2]
        for p in body.paragraphs:
            for r in p.runs:
                r.font.size = Pt(9)
    size = 0
    for p in paras:
        if len(p) < 100 and (p.isupper() or p[:1].isdigit()):
            flush(); buf, size, title = [], 0, p
            continue
        buf.append(p.replace("\n", " ")); size += len(p)
        if size > chars_per_slide:
            flush(); buf, size = [], 0
    flush()
    prs.save(path)


def write_pdf(text: str, path: Path) -> None:
    """Write text as a PDF with a text layer."""
    import pymupdf as fitz

    doc = fitz.open()
    chunk = 2800
    for i in range(0, len(text), chunk):
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(50, 50, 545, 790), text[i:i + chunk], fontsize=8.5, fontname="helv")
    doc.save(path)


def scanned_pdf(src: Path, path: Path, max_pages: int = 25) -> None:
    """Rasterise pages into an image-only PDF (no text layer) - simulates a scan without OCR."""
    import pymupdf as fitz

    with fitz.open(src) as s:
        out = fitz.open()
        for i in range(min(max_pages, s.page_count)):
            pix = s[i].get_pixmap(dpi=70)
            page = out.new_page(width=s[i].rect.width, height=s[i].rect.height)
            page.insert_image(page.rect, pixmap=pix)
        out.save(path)


WRITERS = {"txt": write_txt, "docx": write_docx, "pptx": write_pptx, "pdf": write_pdf}


def main() -> int:
    """Build the labelled evaluation set."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "data/raw/ctgov"))
    ap.add_argument("--out", default=str(ROOT / "data/eval/set1"))
    ap.add_argument("--max-docs", type=int, default=15)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--split-file", default=None,
                    help="data/training/dataset_summary.json - restrict to documents of one classifier split")
    ap.add_argument("--split", default="test", help="which split to use with --split-file (avoids train leakage)")
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gt = {}
    gt_file = src / "ground_truth.jsonl"
    if gt_file.exists():
        for line in gt_file.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            gt[r["local_file"]] = r
    rnd = random.Random(args.seed)
    rows = []
    pdfs = sorted(src.glob("*.pdf"))
    if args.split_file:
        summary = json.loads(Path(args.split_file).read_text(encoding="utf-8"))
        keep = {d["doc"] for d in summary["per_document"] if d["split"] == args.split}
        pdfs = [p for p in pdfs if p.name in keep]
        print(f"Using {len(pdfs)} documents from the classifier's '{args.split}' split")
    pdfs = pdfs[: args.max_docs]
    for n, pdf in enumerate(pdfs, start=1):
        text = parse_file(pdf).full_text
        if len(text) < 3000:
            print(f"skip {pdf.name}: too little text ({len(text)} chars)")
            continue
        stem = pdf.stem
        base = {"source": pdf.name, "nct_id": gt.get(pdf.name, {}).get("nct_id")}
        # clean: original + one converted format (rotating) so all formats are represented
        shutil.copyfile(pdf, out / f"{stem}__clean.pdf")
        rows.append({**base, "file": f"{stem}__clean.pdf", "variant": "clean", "format": "pdf", "expected": "ready"})
        fmt = ["docx", "pptx", "txt"][n % 3]
        f = out / f"{stem}__clean_converted.{fmt}"
        WRITERS[fmt](text, f)
        rows.append({**base, "file": f.name, "variant": "clean_converted", "format": fmt, "expected": "duplicate_or_ready"})
        # degraded variants: two random degradations per doc + scanned for every third doc
        for name in rnd.sample(sorted(DEGRADATIONS), 2):
            fmt = rnd.choice(["txt", "docx", "pdf"])
            fn = DEGRADATIONS[name]
            degraded = fn(text, seed=n) if "seed" in fn.__code__.co_varnames else fn(text)
            f = out / f"{stem}__{name}.{fmt}"
            WRITERS[fmt](degraded, f)
            rows.append({**base, "file": f.name, "variant": name, "format": fmt, "expected": "not_ready"})
        if n % 3 == 0:
            f = out / f"{stem}__scanned.pdf"
            scanned_pdf(pdf, f)
            rows.append({**base, "file": f.name, "variant": "scanned", "format": "pdf", "expected": "not_ready"})
        if n % 4 == 0:
            f = out / f"{stem}__exact_copy.pdf"
            shutil.copyfile(pdf, f)
            rows.append({**base, "file": f.name, "variant": "exact_copy", "format": "pdf", "expected": "duplicate"})
        print(f"[{n}/{len(pdfs)}] {pdf.name}")

    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "source", "nct_id", "variant", "format", "expected"])
        w.writeheader()
        w.writerows(rows)
    if gt:
        (out / "ground_truth.json").write_text(json.dumps(gt, indent=1), encoding="utf-8")
    print(f"Wrote {len(rows)} labeled files to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
