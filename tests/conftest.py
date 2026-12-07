"""Shared pytest fixtures: synthetic documents in every format and an isolated store / vector database."""
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from build_eval_set import write_docx, write_pdf, write_pptx, write_txt  # noqa: E402
from clinready import config as cfg  # noqa: E402
from clinready.db import Store  # noqa: E402
from clinready.eval.degrade import inject_phi, ocr_noise, truncate  # noqa: E402
from clinready.vectorstore import VectorStore  # noqa: E402
from make_demo_docs import ICF, PROTOCOL  # noqa: E402


@pytest.fixture(scope="session")
def samples(tmp_path_factory) -> dict[str, Path]:
    """Synthetic documents in every format (clean, duplicates, degraded, PHI, slides)."""
    d = tmp_path_factory.mktemp("samples")
    files = {
        "protocol_pdf": d / "protocol.pdf", "protocol_docx": d / "protocol_same.docx", "protocol_copy": d / "protocol_copy.pdf",
        "icf_docx": d / "icf.docx", "ocr_txt": d / "bad_ocr.txt", "trunc_pdf": d / "truncated.pdf",
        "phi_txt": d / "phi.txt", "slides": d / "slides.pptx",
    }
    write_pdf(PROTOCOL, files["protocol_pdf"])
    write_docx(PROTOCOL, files["protocol_docx"])
    shutil.copyfile(files["protocol_pdf"], files["protocol_copy"])
    write_docx(ICF, files["icf_docx"])
    write_txt(ocr_noise(PROTOCOL, rate=0.25, seed=3), files["ocr_txt"])
    write_pdf(truncate(PROTOCOL, keep=0.18), files["trunc_pdf"])
    write_txt(inject_phi(PROTOCOL, n=4, seed=2), files["phi_txt"])
    write_pptx(PROTOCOL, files["slides"])
    return files


@pytest.fixture()
def settings() -> dict:
    """Offline settings with the hashing embedder and the neural agent disabled."""
    s = cfg.load_settings()
    s["llm"]["provider"] = "offline"
    s["embedding"]["provider"] = "hash"
    s["neural_dq"] = {"enabled": False}  # deterministic by default; test_neural.py enables it explicitly
    return s


@pytest.fixture()
def workspace(tmp_path, settings):
    """Isolated SQLite store and vector store in a temporary directory."""
    store = Store(tmp_path / "test.db")
    vs = VectorStore(settings, path=tmp_path / "vs")
    return store, vs
