"""Stage H: requirements are linked to their pieces in other sections."""
from pathlib import Path

import pytest

from src.cross_section import CrossSectionAssembler, _split_role_line, terms
from src.pipeline import ControlExtractionPipeline

FIXTURE = Path(__file__).parent / "fixtures" / "cross_section_policy.md"


@pytest.fixture(scope="module")
def result():
    return ControlExtractionPipeline(use_embeddings=False).run_file(FIXTURE)


def _req(result, phrase):
    return next(r for r in result.requirements if phrase.casefold() in r.requirement_text.casefold())


def _linked(req):
    return " | ".join(l.text for l in req.cross_section_context)


def test_actor_inferred_from_roles_section(result):
    req = _req(result, "Critical patches must be installed")
    assert req.actor and "server operations" in req.actor.casefold()
    assert req.review_required
    assert any(ref.extraction_method == "cross_section_role" for ref in req.attribute_provenance["actor"])


def test_exception_and_approval_rules_linked_across_sections(result):
    req = _req(result, "Critical patches must be installed")
    linked = _linked(req)
    assert "require approval from the Chief Information Security Officer" in linked
    assert all(l.section != "6" or l.role == "actor" for l in req.cross_section_context)


def test_explicit_section_reference_resolved(result):
    req = _req(result, "request a time-bound exception under Section 4")
    refs = [l for l in req.cross_section_context if l.role == "reference"]
    assert {l.section for l in refs} == {"4"}
    assert len(refs) == 2


def test_evidence_item_assigned_to_activity(result):
    req = _req(result, "may be closed only after a compliance scan")
    assert "Compliance scan results" in _linked(req)


def test_extracted_fields_are_not_rewritten(result):
    req = _req(result, "Critical patches must be installed")
    assert req.exceptions == []  # linked text lives in cross_section_context only


def test_pass_can_be_disabled():
    res = ControlExtractionPipeline(use_embeddings=False, cross_section=False).run_file(FIXTURE)
    assert all(not r.cross_section_context for r in res.requirements)


def test_role_line_split_and_terms():
    assert _split_role_line("Security Operations Detects, triages and preserves evidence.") == (
        "Security Operations", "Detects, triages and preserves evidence.")
    assert _split_role_line("Incident Manager Coordinates response and closure.")[0] == "Incident Manager"
    assert terms("records were deleted") & terms("disposal of records") == {"dispos", "record"}
    assert CrossSectionAssembler().assemble is not None
