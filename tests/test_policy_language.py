"""Control-language regressions independent of the banking PDFs."""
import pytest

from src.pipeline import ControlExtractionPipeline
from src.linguistics import verb_lemma


@pytest.fixture(scope="module")
def extract():
    pipeline = ControlExtractionPipeline(use_embeddings=False)
    return lambda s: pipeline.run_bytes(s.encode(), "duties.txt").requirements


def test_role_assignment_preserves_implicit_source(extract):
    original = "Branch managers review invoices and approve refunds."
    rules = extract("1. Responsibilities\n" + original)
    assert [q.action_lemma for q in rules] == ["review", "approve"]
    assert all(q.actor == "Branch managers" and q.review_required for q in rules)
    assert all(q.original_requirement_text == original for q in rules)


def test_prohibited_role_preserves_condition(extract):
    q, = extract("Requesters must not be sole approvers where dual control applies.")
    assert q.modality.value == "must_not" and q.actor == "Requesters"
    assert q.condition == "where dual control applies"


def test_separate_passive_objects(extract):
    first, second = extract("Identity must be verified and requests tracked against approved timelines.")
    assert (first.action_lemma, second.action_lemma) == ("verify", "track")
    assert second.object.lower() == "requests"
    assert "timelines" not in first.requirement_text


def test_modifiers_sharing_a_noun_are_not_two_actors(extract):
    source = "Public and partner APIs must implement rate limits and abuse protections proportionate to risk."
    q, = extract(source)
    assert q.requirement_text == source and q.actor != "Public"


def test_series_has_distinct_text_and_local_modifier(extract):
    source = "Incidents must be investigated, assigned and tracked to resolution."
    rules = extract(source)
    assert len({q.requirement_text for q in rules}) == 3
    assert [q.action_lemma for q in rules if "to resolution" in q.requirement_text] == ["track"]
    assert all(q.original_requirement_text == source for q in rules)


def test_properties_and_nominal_duty(extract):
    rules = extract("Reports must be complete, accurate and accessible. Exceptions require documented justification.")
    assert [q.action_lemma for q in rules] == ["complete", "accurate", "accessible", "require"]


def test_equivalent_duties_merge_but_prohibition_survives(extract):
    rules = extract("Clerks must retain invoices for seven years. Clerks shall keep invoices for 7 years. "
                    "Clerks must not delete invoices during litigation.")
    assert len(rules) == 2 and len(rules[0].source_fragments) == 2
    assert rules[1].modality.value == "must_not"


def test_article_variation_preserves_qualified_population(extract):
    rules = extract("Managers must review the payment reports. Managers shall review payment reports. "
                    "Managers must review overdue payment reports.")
    assert len(rules) == 2
    assert len(rules[0].source_fragments) == 2
    assert "overdue" in rules[1].object


@pytest.mark.parametrize("word,lemma", [
    ("inventoried", "inventory"), ("processed", "process"), ("minimized", "minimize"),
    ("prioritized", "prioritize"), ("enrolled", "enroll"), ("exercised", "exercise"),
])
def test_action_inflections(word, lemma):
    assert verb_lemma(word) == lemma
