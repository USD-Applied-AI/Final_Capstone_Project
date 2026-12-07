"""Execute the submission notebooks and export each to PDF (notebooks/pdf/).

    python scripts/run_notebooks.py                 # all six
    python scripts/run_notebooks.py 03 06           # selected ones

PDF export: nbconvert -> HTML, then Microsoft Edge (headless) prints the HTML to PDF (no LaTeX needed).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB = ROOT / "notebooks"
PDF = NB / "pdf"
EDGE = [Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")]
JUPYTER = Path(sys.executable).parent / "jupyter"


def main() -> int:
    wanted = sys.argv[1:]
    PDF.mkdir(exist_ok=True)
    edge = next((e for e in EDGE if e.exists()), None)
    for nb in sorted(NB.glob("0[1-6]_*.ipynb")):
        if wanted and not any(nb.name.startswith(w) for w in wanted):
            continue
        r = subprocess.run([str(JUPYTER), "nbconvert", "--to", "notebook", "--execute", "--inplace",
                            "--ExecutePreprocessor.timeout=3600", "--ExecutePreprocessor.kernel_name=clinready", str(nb)],
                           capture_output=True, text=True, cwd=ROOT)
        print(("OK   " if r.returncode == 0 else "FAIL ") + nb.name, flush=True)
        if r.returncode:
            print(r.stderr[-2000:])
            continue
        subprocess.run([str(JUPYTER), "nbconvert", "--to", "html", "--output-dir", str(PDF), str(nb)],
                       capture_output=True, cwd=ROOT)
        html = PDF / nb.with_suffix(".html").name
        if edge and html.exists():
            subprocess.run([str(edge), "--headless", "--disable-gpu", "--no-pdf-header-footer",
                            f"--print-to-pdf={PDF / nb.with_suffix('.pdf').name}", html.as_uri()],
                           capture_output=True, timeout=180)
            html.unlink()
            print("     pdf ->", (PDF / nb.with_suffix(".pdf").name).relative_to(ROOT), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
