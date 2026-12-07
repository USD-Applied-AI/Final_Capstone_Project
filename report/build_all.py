"""Build every assignment deliverable that does not depend on pending results.

    python report/build_all.py          (requires Microsoft Word for the PDF export via docx2pdf)
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "report"))
from build_report import build  # noqa: E402

ORDER = ["intro", "data", "lit", "methods", "results", "conclusion"]
JOBS = [
    # (folder, file stem, sections in body, sections whose citations are included)
    ("Assignment_1", "Gaurav_Kulkarni_Assignment_1.2", ["intro"], ["intro"]),
    ("Assignment_3", "Gaurav_Kulkarni_Assignment_3.1", ["data"], ["intro", "data"]),
    ("Assignment_4", "Gaurav_Kulkarni_Assignment_4.1", ["lit"], ["intro", "data", "lit"]),
    ("Assignment_5", "Gaurav_Kulkarni_Assignment_5.1", ["methods"], ORDER[:4]),
    ("Assignment_6", "Gaurav_Kulkarni_Assignment_6.1", ["results", "conclusion"], ORDER),
    ("report", "ClinReady_Full_Report_Draft", ORDER, ORDER),
]


def to_pdf(docx_path: Path) -> None:
    """Convert with Microsoft Word (docx2pdf). Uses the system Python where docx2pdf/pywin32 are installed."""
    code = f"from docx2pdf import convert; convert(r'{docx_path}', r'{docx_path.with_suffix('.pdf')}')"
    subprocess.run(["python", "-c", code], check=True, capture_output=True)


def main() -> int:
    """Build every weekly draft and the full report (.docx + .pdf)."""
    for folder, stem, sections, cites in JOBS:
        out = ROOT / folder / f"{stem}.docx"
        build(sections, out, abstract=(folder == "report"), cite_from=cites)
        to_pdf(out)
        print("built", out.relative_to(ROOT), "+ pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
