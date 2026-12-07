"""End-to-end tests: decision for every document variant, PHI hard rule, human approval and RAG retrieval."""
from clinready.orchestrator import approve_and_vectorize, run_pipeline
from clinready.rag import ask


def _run(path, settings, store, vs):
    return run_pipeline(path, path.name, settings=settings, store=store, vectorstore_factory=lambda: vs,
                        copy_upload=False)


def test_end_to_end_decisions(samples, settings, workspace):
    store, vs = workspace
    expected = [
        ("protocol_pdf", "approved"),
        ("protocol_copy", "duplicate"),     # exact byte copy
        ("protocol_docx", "duplicate"),     # same content, different format
        ("slides", "duplicate"),            # same content as PowerPoint
        ("icf_docx", "approved"),
        ("ocr_txt", "remediate"),           # garbled OCR must not be auto-approved
        ("trunc_pdf", "rejected"),          # too little text
        ("phi_txt", "remediate"),           # PHI blocks auto-approval
    ]
    for key, want in expected:
        final = _run(samples[key], settings, store, vs)
        assert final["final_status"] == want, (key, final.get("readiness"), final.get("registry"))

    docs = store.list_documents()
    assert len(docs) == len(expected)
    assert docs.vectorized.sum() == 2
    assert vs.count() > 10
    # every run produced a full trace and the duplicate runs logged savings
    assert store.query("SELECT COUNT(*) AS n FROM savings")[0]["n"] == 3
    steps = store.query("SELECT DISTINCT agent FROM agent_steps")
    assert {"registry", "ingestion", "dedup", "extraction", "classic_dq", "context_dq", "scoring",
            "vectorization", "reuse", "finalize"} <= {s["agent"] for s in steps}


def test_phi_hard_rule_is_explained(samples, settings, workspace):
    store, vs = workspace
    final = _run(samples["phi_txt"], settings, store, vs)
    assert any("PHI" in r for r in final["readiness"]["hard_rules"])
    assert final["classic_dq"]["dimensions"]["privacy"]["score"] < 50


def test_human_approval_vectorizes_held_document(samples, settings, workspace):
    store, vs = workspace
    final = _run(samples["phi_txt"], settings, store, vs)
    assert final["final_status"] == "remediate" and vs.count() == 0
    res = approve_and_vectorize(final["doc_id"], "synthetic PHI - test data", settings=settings, store=store,
                                vectorstore_factory=lambda: vs)
    assert res["vectorization"]["n_chunks"] > 0
    doc = store.get_document(final["doc_id"])
    assert doc["status"] == "approved" and doc["vectorized"] == 1 and doc["reviewer_note"]


def test_rag_retrieves_relevant_section(samples, settings, workspace):
    store, vs = workspace
    _run(samples["protocol_pdf"], settings, store, vs)
    res = ask("What are the exclusion criteria of NCT09990001?", settings=settings, store=store, vectorstore=vs)
    assert res["plan"]["nct_id"] == "NCT09990001"
    assert "exclusion" in res["sources"][0]["metadata"]["section"].lower()
    assert res["answer"]
