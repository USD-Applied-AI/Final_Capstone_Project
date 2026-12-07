"""Package the held-out evaluation for Colab: code, config, scripts and the labelled test documents.
(Model weights are taken from colab_results.zip - on Drive or uploaded separately.)

    python scripts/make_colab_eval_bundle.py   -> dist/clinready_eval_bundle.zip
"""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    """Write dist/clinready_eval_bundle.zip."""
    out = ROOT / "dist" / "clinready_eval_bundle.zip"
    out.parent.mkdir(exist_ok=True)
    files = [p for p in (ROOT / "clinready").rglob("*.py") if "__pycache__" not in p.parts]
    files += list((ROOT / "config").glob("*.yaml"))
    files += [ROOT / "scripts" / f for f in ("evaluate_gate.py", "evaluate_rag.py")]
    files += [p for p in (ROOT / "data" / "eval" / "test_docs").iterdir() if p.is_file()]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, p.relative_to(ROOT).as_posix())
    print(f"{out}  ({out.stat().st_size / 1e6:.1f} MB, {len(files)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
