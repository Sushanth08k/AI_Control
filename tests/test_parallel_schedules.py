"""Regression cases for multiple schedules sharing one source sentence."""
import pytest

from src.pipeline import ControlExtractionPipeline


@pytest.fixture(scope="module")
def extract():
    pipeline = ControlExtractionPipeline()
    return lambda text: pipeline.run_bytes(text.encode(), "schedules.txt").requirements


def test_parallel_deadlines(extract):
    text = ("Critical defects must be resolved within 3 business days; "
            "High within 12 calendar days; and Low within 6 weeks.")
    rules = extract(text)
    assert [(r.object.lower(), r.deadline) for r in rules] == [
        ("critical defects", "within 3 business days"),
        ("high defects", "within 12 calendar days"),
        ("low defects", "within 6 weeks")]
    assert all(r.source_fragments[0].text == text for r in rules)


@pytest.mark.parametrize("sentence", [
    "Managers must review access to stores monthly and access to offices annually.",
    "Managers must review accounts monthly and confirm inventory annually.",
    "Managers must review accounts monthly for stores and annually for offices.",
])
def test_cadences_remain_separate(extract, sentence):
    first, second = extract(sentence)
    assert [first.frequency, second.frequency] == ["monthly", "annually"]
    assert all(r.source_fragments[0].text == sentence for r in (first, second))
    assert "annually" not in first.requirement_text
    assert "monthly" not in second.requirement_text


def test_timing_bounds_and_event(extract):
    a, b = extract("Security logs must be retained for at least one year, with at least 90 days readily searchable. "
                   "Recovery tests must be performed at least annually and after major upgrades.")
    assert a.normalized_retention_period == "at least 1 year"
    assert "90 days" in a.condition
    assert b.frequency == "at least annually" and "after major upgrades" in b.condition


def test_confirmation_and_noun_lists(extract):
    review, confirm = extract(
        "Managers must review access events and handling exceptions quarterly and "
        "confirm that inventory details remain accurate annually."
    )
    assert review.frequency == "quarterly" and confirm.frequency == "annually"
    assert "handling exceptions" in review.object


def test_passive_and_conditional_scope(extract):
    rule, = extract("Where ownership is uncertain, information must be handled with care.")
    assert rule.action_lemma == "handle" and rule.actor is None
    assert rule.condition == "Where ownership is uncertain"


def test_review_populations_have_distinct_structured_scopes(extract):
    first, second = extract("Managers must review access to shops monthly and access to offices annually.")
    assert first.scope == "access to shops"
    assert second.scope == "access to offices"


def test_state_and_followup_keep_independent_timing(extract):
    source = "Temporary authorization must be time-bound and reviewed after use."
    state, followup = extract(source)
    assert state.action == "time-bound" and not state.condition
    assert followup.action_lemma == "review" and followup.condition == "after use"
    assert all(rule.original_requirement_text == source for rule in (state, followup))
