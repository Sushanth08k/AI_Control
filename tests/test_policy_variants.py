"""Field and provenance checks for policies with non-adjacent controls."""
from pathlib import Path

import pytest

from src.pipeline import ControlExtractionPipeline


@pytest.fixture(scope="module")
def pipeline():
    return ControlExtractionPipeline()


def extract(pipeline, name, expected):
    result = pipeline.run_file(Path(__file__).parent / "fixtures" / "policies" / name)
    reqs = result.requirements
    assert len(reqs) == expected
    assert len({r.requirement_text for r in reqs}) == expected
    assert all(r.source_fragments and not r.contradictions for r in reqs)
    return reqs


def test_payments(pipeline):
    reqs = extract(pipeline, "payments.txt", 2)
    approval = next(r for r in reqs if r.action_lemma == "approve")
    assert approval.actor == "Treasury officers"
    assert approval.deadline == "within 2 business days"
    assert "Low-value transfers" in approval.exception
    assert len(approval.source_fragments) == 3
    assert not approval.review_reasons
    for field, section in [("actor", "1"), ("deadline", "3"), ("exception", "4")]:
        assert approval.attribute_provenance[field][0].section == section
    receipts = next(r for r in reqs if r.retention_period)
    assert receipts.retention_period == "6 years"
    assert len(receipts.source_fragments) == 2


def test_incident(pipeline):
    reqs = extract(pipeline, "incident.md", 4)
    notify = next(r for r in reqs if r.action == "notify")
    assert notify.actor == "Service owners" and notify.deadline == "within 24 hours"
    assert len(notify.source_fragments) == 2
    for severity, deadline in [("Critical", "4 hours"), ("High", "12 hours"), ("Standard", "3 business days")]:
        rule = next(r for r in reqs if severity in r.scope)
        assert rule.actor == "response team" and rule.action == "resolve"
        assert rule.modality.value == "must" and rule.deadline == deadline
        assert any(ref.table_id for ref in rule.attribute_provenance["deadline"])
        assert len(rule.source_fragments) == 2
        assert rule.action_lemma == "resolve"
        assert not rule.review_reasons
        for field in ("action", "object", "actor", "modality"):
            assert "resolve incidents" in rule.attribute_provenance[field][0].text


def test_privacy(pipeline):
    reqs = extract(pipeline, "privacy.md", 4)
    actors = {r.actor: r for r in reqs}
    assert actors["Privacy officers"].frequency == "every 6 months"
    assert actors["Security analysts"].frequency == "quarterly"
    assert actors["Contractors"].modality.value == "must_not"
    assert actors["Contractors"].action == "export"
    assert actors["Contractors"].object == "customer profiles"
    assert next(r for r in reqs if r.object == "Consent review records").retention_period == "3 years"


def test_similar_review_names(pipeline):
    reqs = extract(pipeline, "supplier.txt", 2)
    assert {(r.actor, r.frequency) for r in reqs} == {
        ("Procurement officers", "annually"), ("Finance analysts", "monthly")}
    for r in reqs:
        assert len(r.source_fragments) == 2
        assert r.object in r.attribute_provenance["frequency"][0].text


def test_unfamiliar_action_is_flagged(pipeline):
    result = pipeline.run_bytes(b"Operators must pseudonymize customer identifiers.", "data.txt")
    rule, = result.requirements
    assert rule.action == "pseudonymize"
    assert rule.review_required
    assert any("unrecognized action" in reason for reason in rule.review_reasons)


def test_audit_results_are_not_obligations(pipeline):
    folder = Path(__file__).parents[1] / "ai_controls_unstructured_sample_evidence" / "data_archival"
    audit = next(folder.glob("DA-02*.pdf")).read_bytes()
    policy = next(folder.glob("DA-01*.pdf")).read_bytes()
    report = pipeline.run_bytes(audit, "renamed.pdf")
    assert not report.requirements and report.tables
    assert any("observed result rows" in w for w in report.metadata.warnings)
    combined = pipeline.run_bytes_batch([(audit, "first.pdf"), (policy, "second.pdf")])
    assert combined.policy_metadata.document_id == "DA-POL-014"
    assert len(combined.requirements) == 10
    assert [d["num_single_doc_requirements"] for d in combined.document_results] == [0, 10]
    assert all(s.document_name == "second.pdf" for r in combined.requirements for s in r.source_fragments)
    ban, = [r for r in combined.requirements if r.actor == "requester"]
    assert ban.modality.value == "must_not"
    mismatch = [r for r in combined.requirements if "mismatch" in r.requirement_text]
    assert {r.modality.value for r in mismatch} == {"must", "must_not"}


def test_mixed_report_preserves_real_controls(pipeline):
    text = """# Findings
Reviewers must investigate discrepancies.

| Metric | Observed result |
| --- | --- |
| Transfers | 102 complete |

# Safeguards
Employees cannot approve their own requests.
"""
    rules = pipeline.run_bytes(text.encode(), "unseen.md").requirements
    assert [(r.action, r.modality.value) for r in rules] == [("investigate", "must"), ("approve", "must_not")]


def test_conflicting_summary_duration_remains_separate(pipeline):
    text = """# Governance
Transaction records must be retained for three years.

| Requirement | Control expectation | Evidence to inspect |
| --- | --- | --- |
| X-7 | Retain transaction records for 7 years | Record dates |
"""
    rules = pipeline.run_bytes(text.encode(), "conflict.md").requirements
    assert {r.retention_period for r in rules} == {"three years", "7 years"}
