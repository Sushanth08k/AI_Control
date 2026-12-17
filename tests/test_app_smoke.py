"""Streamlit smoke tests: every workflow page renders, with and without results."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest

from src.pipeline import ControlExtractionPipeline

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "ai_controls_unstructured_sample_evidence" / "data_archival" / "DA-01_retention_and_disposition_policy.pdf"
PAGES = ["overview", "upload", "requirements", "graphs", "evaluate", "results", "evidence", "library", "research"]


def _app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=240)


def _clean(at):
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("page", PAGES)
def test_pages_render_without_results(page):
    at = _app()
    at.session_state["page"] = page
    at.run()
    _clean(at)


@pytest.mark.skipif(not POLICY.exists(), reason="Sample evidence bundle not present.")
def test_full_workflow_with_extraction_and_evaluation():
    result = ControlExtractionPipeline(use_embeddings=False).run_file(POLICY)
    at = _app()
    at.session_state["extraction_result"] = result
    for page in ["requirements", "graphs", "evaluate"]:
        at.session_state["page"] = page
        at.run()
        _clean(at)
    at.button(key="evaluate_controls_btn").click().run()
    _clean(at)
    run = at.session_state["evaluation_run"]
    assert run.mode == "M1" and run.records
    for page in ["results", "evidence", "overview", "research"]:
        at.session_state["page"] = page
        at.run()
        _clean(at)
    # Every verdict shown is one the engine produced.
    assert {r.report.result.verdict.value for r in run.records} <= {"PASS", "FAIL", "INCONCLUSIVE", "NON_EVALUABLE"}
