"""Neural readiness classifier: dataset construction, (baseline) training and pipeline integration.

Uses the TF-IDF baseline so the test needs no GPU / model download; the agent code path is identical for a
fine-tuned transformer (ReadinessClassifier.predict_proba).
"""
import random

import pytest

pytest.importorskip("sklearn")

from clinready.orchestrator import run_pipeline  # noqa: E402
from clinready.training import dataset as ds  # noqa: E402
from clinready.training.optimize import rule_based_predict  # noqa: E402
from clinready.training.train import train_baseline  # noqa: E402


def test_corruptions_change_text_and_phi_is_detectable():
    rnd = random.Random(0)
    text = ("The primary endpoint is the proportion of participants achieving PASI 75 at Week 16. "
            "Secondary endpoints include sPGA 0/1. Safety will be assessed through Week 20. "
            "Participants will take four tablets once daily. Compliance is assessed by tablet counts.")
    for label in ds.LABELS[1:]:
        out = ds.corrupt(text, label, rnd)
        assert out != text, label
    assert rule_based_predict(ds.corrupt(text, "phi", random.Random(1))) == ds.LABEL2ID["phi"]
    assert rule_based_predict(text) == ds.LABEL2ID["clean"]


@pytest.fixture(scope="module")
def tiny_model(samples, tmp_path_factory):
    """Train a small TF-IDF classifier on the synthetic corpus for integration tests."""
    src = tmp_path_factory.mktemp("corpus")
    # a small corpus: the synthetic protocol + consent form, duplicated under different names so every split has docs
    for i in range(7):
        for key in ("protocol_pdf", "icf_docx"):
            p = samples[key]
            (src / f"{i}_{p.name}").write_bytes(p.read_bytes())
    data = tmp_path_factory.mktemp("training")
    summary = ds.build(src, data, max_chunks_per_doc=20, seed=1)
    assert sum(sum(c.values()) for c in summary["examples"].values()) > 50
    out = tmp_path_factory.mktemp("models") / "baseline"
    res = train_baseline(data_dir=data, out_dir=out)
    # integration check only: the tiny duplicated corpus says nothing about accuracy (measured in notebook 04)
    assert (out / "model.joblib").exists()
    assert 0.0 <= res["test"]["macro_f1"] <= 1.0 and len(res["test"]["confusion_matrix"]) == len(ds.LABELS)
    return out


def test_neural_agent_runs_in_pipeline(samples, settings, workspace, tiny_model):
    store, vs = workspace
    settings["neural_dq"] = {"enabled": True, "model_path": str(tiny_model), "max_chunks": 16, "device": "cpu"}
    final = run_pipeline(samples["protocol_pdf"], "p.pdf", settings=settings, store=store,
                         vectorstore_factory=lambda: vs, copy_upload=False)
    nd = final["neural_dq"]
    assert nd and 0 <= nd["score"] <= 100 and nd["chunks_scored"] > 0
    assert final["readiness"]["neural_score"] == nd["score"]
    assert store.query("SELECT COUNT(*) AS n FROM llm_calls WHERE agent='neural_dq'")[0]["n"] == 1


def test_missing_model_is_skipped(samples, settings, workspace, tmp_path):
    store, vs = workspace
    settings["neural_dq"] = {"enabled": True, "model_path": str(tmp_path / "nope"), "max_chunks": 16}
    final = run_pipeline(samples["protocol_pdf"], "p.pdf", settings=settings, store=store,
                         vectorstore_factory=lambda: vs, copy_upload=False)
    assert final["neural_dq"] is None and final["readiness"]["neural_score"] is None
    assert final["final_status"] == "approved"
