"""Unit tests: parsers, deduplication, PHI detection, text integrity, chunking, extraction and LLM cost accounting."""
import json
from types import SimpleNamespace

import pytest

from clinready import textutil as tu
from clinready.agents.extraction import normalize_phase, pre_extract
from clinready.config import load_schema
from clinready.llm import LLMClient, cost_usd, parse_json_loose
from clinready.parsing import parse_file, split_sections
from make_demo_docs import PROTOCOL


@pytest.mark.parametrize("key", ["protocol_pdf", "protocol_docx", "icf_docx", "ocr_txt", "slides"])
def test_parsers_extract_text_and_headings(samples, key):
    doc = parse_file(samples[key])
    assert len(doc.full_text) > 1000
    assert doc.n_pages >= 1
    if key != "ocr_txt":
        assert len(doc.headings) >= 5
        assert len(split_sections(doc)) >= 5


def test_minhash_detects_same_content_across_formats(samples):
    a = parse_file(samples["protocol_pdf"]).full_text
    b = parse_file(samples["protocol_docx"]).full_text
    c = parse_file(samples["icf_docx"]).full_text
    sig = lambda t: tu.minhash_signature(t)  # noqa: E731
    assert tu.minhash_similarity(sig(a), sig(b)) > 0.9
    assert tu.minhash_similarity(sig(a), sig(c)) < 0.3


def test_phi_detection_severity():
    hits = tu.detect_phi("Patient Name: Maria Gonzalez  MRN: 00483920  SSN: 512-44-8391  contact: a.b@site.org")
    sev = {h["type"]: h["severity"] for h in hits}
    assert sev["US SSN"] == "high" and sev["Medical record number"] == "high" and sev["Email address"] == "low"
    assert all("*" in e for h in hits for e in h["examples"])  # examples are masked
    assert tu.detect_phi("Date of birth will be collected at screening.") == []


def test_text_integrity_flags_ocr_noise(samples):
    clean = tu.text_integrity(PROTOCOL)
    noisy = tu.text_integrity(samples["ocr_txt"].read_text(encoding="utf-8"))
    assert noisy["garbage_token_ratio"] > 5 * max(clean["garbage_token_ratio"], 0.005)


def test_chunking_respects_size_and_overlap():
    chunks = tu.chunk_text(PROTOCOL, size=600, overlap=80)
    assert len(chunks) > 5
    assert max(len(c) for c in chunks) <= 600


def test_pre_extraction_finds_core_metadata():
    meta = pre_extract(PROTOCOL, "protocol.pdf", load_schema())
    assert meta["nct_id"] == "NCT09990001"
    assert meta["phase"] == "PHASE2"
    assert meta["doc_type"] == "protocol"
    assert meta["target_enrollment"] == 240
    assert meta["protocol_version"] == "3.0"


@pytest.mark.parametrize("raw,expected", [("Phase 2", "PHASE2"), ("phase II/III", "PHASE2/PHASE3"),
                                          ("PHASE1/PHASE2", "PHASE1/PHASE2"), ("N/A", "NA"), (None, None)])
def test_normalize_phase(raw, expected):
    assert normalize_phase(raw) == expected


def test_parse_json_loose_handles_fences_and_think_blocks():
    assert parse_json_loose('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_loose('<think>hmm {"x":0}</think> Here: {"a": 2}') == {"a": 2}


def test_cost_calculation(settings):
    settings["pricing"]["m"] = [1.0, 2.0]
    assert cost_usd(settings, "m", 1_000_000, 500_000) == pytest.approx(2.0)


class _FakeCompletions:
    def __init__(self, content):
        self.content = content

    def create(self, **kwargs):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))],
                               usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=200))


def test_llm_client_logs_tokens_and_cost(workspace, settings):
    store, _ = workspace
    settings["llm"]["provider"] = "groq"
    settings["pricing"]["llama-3.3-70b-versatile"] = [0.59, 0.79]
    client = LLMClient(settings, store, run_id="run_x", doc_id="doc_x")
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions('{"ok": true}')))
    data, usage = client.json("extraction", "test", "sys", "user")
    assert data == {"ok": True}
    row = store.query("SELECT * FROM llm_calls")[0]
    assert row["prompt_tokens"] == 1000 and row["completion_tokens"] == 200
    assert row["cost_usd"] == pytest.approx(1000 / 1e6 * 0.59 + 200 / 1e6 * 0.79)
    assert row["model"] == "llama-3.3-70b-versatile" and row["agent"] == "extraction"


def test_llm_client_falls_back_on_bad_output(workspace, settings):
    store, _ = workspace
    settings["llm"]["provider"] = "groq"
    client = LLMClient(settings, store)
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions("not json at all")))
    data, usage = client.json("extraction", "test", "sys", "user", offline_fn=lambda: {"fallback": 1})
    assert data["fallback"] == 1 and "_fallback_reason" in data
    assert json.loads(json.dumps(usage))["fallback"] is True
