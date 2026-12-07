"""Package what the Colab sweep needs (package code, config, training data) into one zip to upload.

    python scripts/make_colab_bundle.py        -> dist/clinready_colab_bundle.zip
"""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    """Write dist/clinready_colab_bundle.zip."""
    out = ROOT / "dist" / "clinready_colab_bundle.zip"
    out.parent.mkdir(exist_ok=True)
    files = [p for p in (ROOT / "clinready").rglob("*.py") if "__pycache__" not in p.parts]
    files += list((ROOT / "config").glob("*.yaml"))
    files += list((ROOT / "data" / "training").glob("*"))
    if not any(p.name == "readiness_train.jsonl" for p in files):
        raise SystemExit("data/training/readiness_train.jsonl missing - run `python -m clinready.training.dataset` first")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, p.relative_to(ROOT).as_posix())
    print(f"{out}  ({out.stat().st_size / 1e6:.1f} MB, {len(files)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
