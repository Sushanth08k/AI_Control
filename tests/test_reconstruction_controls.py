"""Synthetic policies for structured reconstruction outside banking."""
import pytest

from src.pipeline import ControlExtractionPipeline


@pytest.fixture(scope="module")
def extract():
    pipeline = ControlExtractionPipeline(use_embeddings=False)
    return lambda text: pipeline.run_bytes(text.encode(), "operations.md").requirements


def test_named_role_precedes_imperative(extract):
    source = "Review Coordinators inspect proofs and submit corrections."
    rules = extract("# Roles and Responsibilities\n\n" + source)
    assert [(r.actor, r.action_lemma, r.object) for r in rules] == [
        ("Review Coordinators", "inspect", "proofs"),
        ("Review Coordinators", "submit", "corrections"),
    ]
    assert all(r.original_requirement_text == source and r.review_required for r in rules)


def test_passive_method(extract):
    rule, = extract("# Laboratory controls\n\nSamples must be tested using calibrated instruments.")
    assert rule.method == "calibrated instruments"
    assert rule.actor is None
    assert rule.attribute_provenance["method"][0].text.endswith("calibrated instruments.")


def test_distinct_role_schedules(extract):
    source = "Site managers review permits weekly and approve renewals within 3 business days."
    review, approve = extract("# Duties\n\n" + source)
    assert review.frequency == "weekly" and review.deadline is None
    assert approve.deadline == "within 3 business days" and approve.frequency is None
    assert approve.attribute_provenance["deadline"][0].text == source


def test_preserve_scope(extract):
    rule, = extract("# Facilities\n\nWindows must be protected against airborne debris.")
    assert rule.scope == "Windows against airborne debris"


def test_inanimate_subject(extract):
    rule, = extract("# Publishing\n\nSubmission forms must include author details.")
    assert rule.actor is None
    assert rule.grammatical_subject == "Submission forms"


def test_mandatory_schedule_without_lead(extract):
    rules = extract("""# Facilities

| Task | Required frequency | Responsible role | Condition |
| --- | --- | --- | --- |
| Ventilation inspection | Monthly | Site technician | During operation |
| Filter check | Weekly | Site manager | During construction |
""")
    assert len(rules) == 2
    assert {(r.actor, r.frequency, r.condition) for r in rules} == {
        ("Site technician", "Monthly", "During operation"),
        ("Site manager", "Weekly", "During construction"),
    }
    for rule in rules:
        assert rule.modality.value == "must"
        assert rule.attribute_provenance["modality"][0].column_header == "Required frequency"


def test_observation_is_not_mandatory(extract):
    rules = extract("""# Trial

| Task | Observed frequency |
| --- | --- |
| Pump inspection | Weekly |
""")
    assert not any(r.modality.value == "must" for r in rules)
