from pathlib import Path

import pytest

from src.pipeline import ControlExtractionPipeline


@pytest.fixture(scope="module")
def pipeline():
    return ControlExtractionPipeline()


def test_same_id_same_section_no_shared_context(pipeline):
    a = b"Policy ID: SAME-1\n1. Reviews\nAdministrators must perform account reviews."
    b = b"Policy ID: SAME-1\n1. Reviews\nThese reviews must be performed every 30 days."
    for batch in [[(a, "a.txt"), (b, "b.txt")], [(b, "b.txt"), (a, "a.txt")]]:
        result = pipeline.run_bytes_batch(batch)
        assert len({f.document_id for f in result.fragments}) == 2
        admin, = [q for q in result.requirements if q.actor == "Administrators"]
        assert not admin.frequency
        assert all(len(q.document_ids) == 1 for q in result.requirements)
        assert all(e.source_document_id == e.target_document_id for e in result.dependencies)
        with pytest.raises(ValueError):
            pipeline.associator.associate_detailed(result.fragments)
        with pytest.raises(ValueError):
            pipeline.reconstructor.reconstruct(result.fragments, {})


def test_activity_matrix_supports_and_exceptions(pipeline):
    text = """# Discovery
Authenticated infrastructure scans must be performed at least once every calendar month.
Internet-facing assets and assets supporting critical banking services must be scanned at least once every 14 calendar days.
The following discovery activities and minimum frequencies apply:

| Discovery activity | Minimum frequency | Additional condition |
| --- | --- | --- |
| Authenticated infrastructure scan | Monthly | Every 14 calendar days for internet-facing or critical-service assets |
| External review | Quarterly | New systems must be registered before deployment |
"""
    result = pipeline.run_bytes(text.encode(), "sample.md")
    scan, external = result.requirements
    assert scan.requirement_text == ("Authenticated infrastructure scans must be performed monthly, "
                                     "and every 14 calendar days for internet-facing or critical-service assets.")
    assert scan.actor is None and scan.modality.value == "must"
    assert scan.normalized_frequency == "monthly"
    assert len(scan.source_fragments) == 5
    assert scan.attribute_provenance["condition"][0].column_header == "Additional condition"
    assert external.normalized_frequency == "quarterly"
    assert "registered before deployment" in external.requirement_text


def test_equivalent_obligations_preserve_distinctions(pipeline):
    text = """1. Reviews
System owners must review supplier accounts monthly.
System owners shall review supplier accounts every month.
Security officers must review supplier accounts monthly.
System owners must review supplier accounts monthly when risk increases.
System owners must review supplier accounts within 2 business days.
System owners must review supplier accounts within 2 calendar days.
"""
    result = pipeline.run_bytes(text.encode(), "rules.txt")
    assert len(result.requirements) == 5
    assert len(result.requirements[0].source_fragments) == 2
    assert {q.normalized_deadline for q in result.requirements if q.deadline} == {
        "within 2 business days", "within 2 calendar days"}


def test_event_list_and_approval_deadline(pipeline):
    text = """1. Changes
When a supplier changes role, leaves the organisation or no longer supports the service, the Business Relationship Owner must notify the system owner within one business day.
The asset owner must approve changes within two calendar days.
"""
    notice, approval = pipeline.run_bytes(text.encode(), "changes.txt").requirements
    assert notice.actor == "Business Relationship Owner"
    assert "leaves the organisation" in notice.condition
    assert notice.normalized_deadline == "within 1 business day"
    assert approval.normalized_deadline == "within 2 calendar days"


def test_isolated_qualifier_is_not_a_control(pipeline):
    result = pipeline.run_bytes(b"Monthly.\n\n| Tier | Frequency |\n| --- | --- |\n| High | Monthly |", "note.md")
    assert not result.requirements


def test_independent_actions_share_trigger_and_source(pipeline):
    sentence = ("Where a finding remains detectable because a vendor has supplied a documented mitigation, "
                "Information Security must assess the mitigation and record the residual risk.")
    assess, record = pipeline.run_bytes(sentence.encode(), "mitigation.txt").requirements
    assert assess.requirement_text.endswith("must assess the mitigation.")
    assert record.requirement_text.endswith("must record the residual risk.")
    assert assess.condition == record.condition == sentence.split(",")[0]
    assert all(q.source_fragments[0].text == sentence for q in (assess, record))


def test_status_and_process_heading_do_not_assign_responsibility(pipeline):
    text = """1. Periodic Review and Change Management
An 'Approved with Conditions' outcome must identify each condition.
Privileged supplier access must additionally be reviewed at least once every month.
"""
    outcome, review = pipeline.run_bytes(text.encode(), "process.txt").requirements
    assert outcome.actor is None and not outcome.condition
    assert review.actor is None
