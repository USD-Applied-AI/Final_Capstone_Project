"""Execute the submission notebooks and export each to PDF (notebooks/pdf/).

    python scripts/run_notebooks.py                 # all six
    python scripts/run_notebooks.py 03 06           # selected ones
    python scripts/run_notebooks.py --pdf-only      # export already-executed notebooks

PDF export: nbconvert -> HTML, then Microsoft Edge (headless) prints the HTML to PDF (no LaTeX needed).
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB = ROOT / "notebooks"
PDF = NB / "pdf"
EDGE = [Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")]
JUPYTER = Path(sys.executable).parent / "jupyter"


def main() -> int:
    """Execute the selected notebooks and export PDFs."""
    pdf_only = "--pdf-only" in sys.argv
    wanted = [a for a in sys.argv[1:] if not a.startswith("--")]
    PDF.mkdir(exist_ok=True)
    edge = next((e for e in EDGE if e.exists()), None)
    for nb in sorted(NB.glob("0[1-6]_*.ipynb")):
        if wanted and not any(nb.name.startswith(w) for w in wanted):
            continue
        if not pdf_only:
            r = subprocess.run([str(JUPYTER), "nbconvert", "--to", "notebook", "--execute", "--inplace",
                                "--ExecutePreprocessor.timeout=3600", "--ExecutePreprocessor.kernel_name=clinready",
                                str(nb)], capture_output=True, text=True, cwd=ROOT)
            print(("OK   " if r.returncode == 0 else "FAIL ") + nb.name, flush=True)
            if r.returncode:
                print(r.stderr[-2000:])
                continue
        subprocess.run([str(JUPYTER), "nbconvert", "--to", "html", "--output-dir", str(PDF), str(nb)],
                       capture_output=True, cwd=ROOT)
        html = PDF / nb.with_suffix(".html").name
        if edge and html.exists():
            pdf = PDF / nb.with_suffix(".pdf").name
            pdf.unlink(missing_ok=True)
            subprocess.run([str(edge), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                            f"--print-to-pdf={pdf}", html.as_uri()], capture_output=True, timeout=180)
            for _ in range(60):  # Edge may return before the PDF is fully written
                if pdf.exists() and pdf.stat().st_size > 10_000:
                    size = pdf.stat().st_size
                    time.sleep(1)
                    if pdf.stat().st_size == size:
                        break
                else:
                    time.sleep(1)
            if pdf.exists() and pdf.stat().st_size > 10_000:
                html.unlink()
                print("     pdf ->", pdf.relative_to(ROOT), flush=True)
            else:
                print("     PDF export failed - HTML kept at", html.relative_to(ROOT), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
