import pytest

from src.pipeline import ControlExtractionPipeline
from src.link_model import features, predict, parameters


@pytest.fixture(scope="module")
def pipeline():
    return ControlExtractionPipeline(use_embeddings=False)


@pytest.mark.parametrize("section,expected", [
    ("Controls", "must"), ("Guidance", "should"), ("", "unknown"),
])
def test_assurance_without_modal(pipeline, section, expected):
    text = "The organization ensures continuous availability of critical services."
    heading = f"1. {section}\n" if section else ""
    result = pipeline.run_bytes((heading + text).encode(), "service.txt")
    q, = result.requirements
    assert q.modality.value == expected and q.review_required
    assert q.actor.lower() == "organization" and q.action_lemma == "ensure"
    assert q.object == "continuous availability of critical services"
    assert q.original_requirement_text == text
    assert q.attribute_provenance["modality"][0].text == text


def test_context_filters(pipeline):
    result = pipeline.run_bytes(
        b"1. Background\nThe organization ensures reliable delivery.\n"
        b"2. Findings\nManagers review invoices.\n"
        b"3. Controls\nStaff currently review supplies.", "observations.txt")
    assert not any(f.extraction_method == "implicit_duty" for f in result.fragments)


def test_declarative_duties(pipeline):
    rules = pipeline.run_bytes(
        b"1. Controls\nAnalysts review invoices weekly.\n"
        b"Staff do not share access codes.\n"
        b"Shipments are inspected monthly.\n"
        b"Editors may release drafts.", "desk.txt").requirements
    assert [q.modality.value for q in rules] == ["must", "must_not", "must", "may"]
    assert rules[0].frequency == "weekly"
    assert rules[2].frequency == "monthly" and rules[2].actor is None


def test_learned_features_and_explanation(pipeline):
    first, second = pipeline.run_bytes(
        b"Editors must review articles. Article review records must be retained.", "desk.txt").fragments[:2]
    values = features(second, first, "general:artifact_support", None)
    assert values.keys() == parameters()["lexical"]["weights"].keys()
    score, reasons = predict(second, first, "general:artifact_support", None)
    assert 0 < score < 1 and any("contribution" in reason for reason in reasons)
    class Similarity:
        def similarity(self, a, b):
            return 0.82
    _, reasons = predict(second, first, "general:artifact_support", Similarity())
    assert "learned_link=semantic" in reasons and any("cosine=" in line for line in reasons)
