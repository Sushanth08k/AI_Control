"""Regressions for exception scope, independent actions and dependency direction."""
from pathlib import Path

import pytest

from src.pipeline import ControlExtractionPipeline


@pytest.fixture(scope="module")
def pipeline():
    return ControlExtractionPipeline()


def edges(result, kind):
    return {(e.source_requirement_id, e.target_requirement_id)
            for e in result.dependencies if e.relationship_type.value == kind}


def test_named_exemption_preserves_source_and_both_targets(pipeline):
    r = pipeline.run_file(Path(__file__).parent / "fixtures/orion.txt")
    mandate, archive, freeze, hold, delete = r.requirements
    for rule in (archive, delete):
        assert "investigation_status" in rule.exception
        assert freeze.source_fragments[0].fragment_id in {
            ref.fragment_id for ref in rule.attribute_provenance["exception"]}
        assert (freeze.requirement_id, rule.requirement_id) in edges(r, "EXCEPTION_TO")
    assert not mandate.exception and not hold.exception
    assert archive.actor is None and archive.modality.value == "must"
    assert delete.modality.value == "may"


def test_ambiguous_exemption_does_not_attach_to_every_deletion(pipeline):
    text = """1. Records
Source invoices must be deleted after verification.
Source receipts must be deleted after approval.
2. Exceptions
Exception EXC-03 (Legal hold): Any record under investigation is exempt from source deletion."""
    result = pipeline.run_bytes(text.encode(), "ambiguous.txt")
    assert not edges(result, "EXCEPTION_TO")
    assert result.requirements[-1].review_required
    assert all(not q.exception for q in result.requirements[:-1])


def test_related_words_do_not_mean_approval_or_exemption(pipeline):
    text = """1. Changes
Developers must not approve their own production changes.
Production changes must be implemented using approved deployment mechanisms.
2. Handling
Confidential information must be encrypted with approved algorithms.
Legacy algorithms must not be used for confidential information unless a formally approved exception is in place."""
    result = pipeline.run_bytes(text.encode(), "controls.txt")
    assert not edges(result, "PREREQUISITE_OF")
    assert not edges(result, "EXCEPTION_TO")
    assert "approved exception" in result.requirements[-1].exception


def test_other_services_are_a_separate_population(pipeline):
    text = "Sponsors must confirm access quarterly for critical services and annually for other services."
    r = pipeline.run_bytes(text.encode(), "cadence.txt")
    assert len(r.requirements) == 2
    assert not edges(r, "CONFLICTS_WITH")


def test_state_and_independent_followup(pipeline):
    text = ("Transfer operations must be logged and subject to independent review. "
            "Approved downtime must be time-bound, risk-assessed and supported by compensating monitoring.")
    r = pipeline.run_bytes(text.encode(), "followup.txt")
    assert [q.action_lemma for q in r.requirements] == ["log", "review", "limit", "assess", "support"]
    assert all(q.actor is None for q in r.requirements)
    assert "independent" in r.requirements[1].requirement_text


def test_inline_exception_and_hold_release(pipeline):
    r = pipeline.run_bytes((
        "Access must be disabled no later than the termination time, subject to approved legal exceptions. "
        "Backups under legal hold must be excluded from routine deletion until formally released."
    ).encode(), "holds.txt")
    access, hold = r.requirements
    assert access.exception == "subject to approved legal exceptions"
    assert "exceptions" not in (access.deadline or "")
    assert hold.condition == "until formally released"
    assert "excluded from routine deletion" in hold.exception


def test_completed_batch_duration_is_an_observation(pipeline):
    text = "| Batch | Status | Duration |\n| --- | --- | --- |\n| June | Completed | 90 minutes |"
    result = pipeline.run_bytes(text.encode(), "history.md")
    assert not result.requirements
    assert result.tables[0].rows


def test_nominal_prohibition_preserves_meaning(pipeline):
    text = "Direct exposure of service interfaces to public networks is prohibited unless explicitly approved."
    rule, = pipeline.run_bytes(text.encode(), "scope.txt").requirements
    assert rule.modality.value == "must_not"
    assert rule.action_lemma == "expose"
    assert rule.exception == "unless explicitly approved"
    assert rule.original_requirement_text == text


def test_passive_gate_matches_only_the_named_object(pipeline):
    r = pipeline.run_bytes((
        "Permit officers must verify permit applications. "
        "Permit officers must verify permit fees. "
        "Permit officers must issue permits only after permit applications are verified."
    ).encode(), "permits.txt")
    applications, fees, issue = r.requirements
    assert edges(r, "PREREQUISITE_OF") == {(applications.requirement_id, issue.requirement_id)}


def test_paraphrases_merge_but_different_retention_and_actors_do_not(pipeline):
    r = pipeline.run_bytes((
        "Operations must retain customer records for seven years. "
        "Operations shall keep customer records for 7 years. "
        "Operations must retain customer records for 7 business days. "
        "Finance must retain customer records for 7 years."
    ).encode(), "repeat.txt")
    merged, shorter, finance = r.requirements
    assert {s.text for s in merged.source_fragments} == {
        "Operations must retain customer records for seven years.",
        "Operations shall keep customer records for 7 years."}
    assert len(merged.attribute_provenance["retention_period"]) == 2
    assert shorter.retention_period == "7 business days" and finance.actor == "Finance"
    assert not edges(r, "DUPLICATES")


def test_equivalent_asset_terms_keep_both_sources(pipeline):
    result = pipeline.run_bytes((
        "Information assets must be classified by the Data Owner. "
        "Data assets must be categorized by the Data Owner."
    ).encode(), "assets.txt")
    rule, = result.requirements
    assert len(rule.source_fragments) == 2


def test_named_exception_requires_matching_action_and_object(pipeline):
    r = pipeline.run_bytes((
        "1. Equipment\nEngineers must inspect generators. Engineers must test generators.\n"
        "2. Exceptions\nPortable units are exempt from inspection of generators."
    ).encode(), "exceptions.txt")
    inspect, test = r.requirements
    assert "Portable units" in inspect.exception
    assert not test.exception


def test_ambiguous_inspection_exception_is_unresolved(pipeline):
    r = pipeline.run_bytes((
        "Engineers must inspect generators. Managers must inspect generators. "
        "Portable units are exempt from inspection of generators."
    ).encode(), "ambiguous.txt")
    assert all(not q.exception for q in r.requirements)
    assert any("Portable units" in f.text for f in r.unresolved_fragments)


def test_citation_alone_is_not_an_execution_gate(pipeline):
    r = pipeline.run_bytes((
        "1. Reporting\nFinance must retain payment records.\n"
        "2. Guidance\nStaff must publish reports described in Section 1."
    ).encode(), "references.txt")
    assert not edges(r, "PREREQUISITE_OF")
