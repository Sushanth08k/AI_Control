from pathlib import Path

import pytest

from src.associator import CrossContextAssociator
from src.pipeline import ControlExtractionPipeline


SAMPLE = Path(__file__).resolve().parents[1] / "datasets/dev/semantic_retrieval/distant_support.txt"


@pytest.fixture(scope="module")
def baseline():
    return ControlExtractionPipeline(use_embeddings=False).run_file(SAMPLE)


def test_calendar_is_not_a_list_of_obligations(baseline):
    assert len(baseline.requirements) == 4
    assert len(baseline.unresolved_fragments) == 3
    assert all(not r.frequency for r in baseline.requirements)
    assert not any(r.retrieval_rank for r in baseline.fragment_relationships)


def test_real_retrieval_across_sections(baseline):
    pipeline = ControlExtractionPipeline()
    if pipeline.embedding_provider is None:
        pytest.skip("MiniLM not configured")
    result = pipeline.run_file(SAMPLE)
    links = [r for r in result.fragment_relationships if r.retrieval_rank]
    assert [(r.source_reference.text, r.target_reference.text) for r in links] == [
        ("Vendor assessments take place quarterly.", "Procurement officers must evaluate third-party suppliers."),
        ("Privileged access recertification occurs every 90 days.", "System owners must review administrator permissions."),
    ]
    assert all(r.source_document_id == r.target_document_id for r in links)
    assert links[0].resolved and not links[0].review_required
    assert links[1].review_required and not links[1].resolved
    assert links[1].contradictory_signals
    first = result.requirements[0]
    assert first.requirement_text == "Procurement officers must evaluate third-party suppliers quarterly."
    assert first.frequency == "quarterly"
    assert first.attribute_provenance["frequency"][0].fragment_id == links[0].source_fragment_id
    assert {s.fragment_id for s in first.attribute_provenance["requirement_text"]} == {
        links[0].source_fragment_id, links[0].target_fragment_id}
    assert all(not q.frequency for q in result.requirements[1:])
    assert len(result.unresolved_fragments) == 2


def test_competing_schedules_do_not_overwrite_each_other(baseline):
    anchor, schedule = baseline.fragments[0], baseline.fragments[4]
    other = schedule.model_copy(deep=True)
    other.fragment_id = "another"
    other.attributes["frequency"] = "monthly"
    other.text = other.text.replace("quarterly", "monthly")
    for pair in ([schedule, other], [other, schedule]):
        assoc = CrossContextAssociator(embedding_provider=EqualScores())
        matches, pending, links, _ = assoc.associate_detailed([anchor, *pair])
        assert not matches[anchor.fragment_id] and len(pending) == 2
        assert all(not link.resolved for link in links)


class EqualScores:
    def similarity(self, a, b):
        return 0.91


def test_object_retrieval_keeps_full_anchor_citation(baseline):
    class ObjectMatch:
        def similarity(self, query, text):
            return 0.41 if text == "third-party suppliers" else 0.2

    assoc = CrossContextAssociator(embedding_provider=ObjectMatch())
    link, = assoc._retrieve_support(baseline.fragments[4], baseline.fragments[:4])
    assert link.target_reference.text == baseline.fragments[0].text
    assert "anchor object" in link.explanation
    assert link.semantic_similarity == 0.41
    assert not link.resolved and link.review_required


def test_ambiguous_candidates_are_bounded_and_unresolved(baseline):
    assoc = CrossContextAssociator(embedding_provider=EqualScores())
    anchors = baseline.fragments[:4]
    options = assoc._retrieve_support(baseline.fragments[4], list(reversed(anchors)))
    assert [r.retrieval_rank for r in options] == [1, 2, 3]
    assert [r.target_fragment_id for r in options] == [f.fragment_id for f in anchors[:3]]
    assert all(r.contradictory_signals and not r.resolved for r in options)


def test_high_similarity_cannot_override_guard_or_explicit_reference(baseline):
    assoc = CrossContextAssociator(embedding_provider=EqualScores())
    source = baseline.fragments[4].model_copy(deep=True)
    target = baseline.fragments[0].model_copy(deep=True)
    assert not assoc._retrieve_support(source, [target.model_copy(update={"document_id": "different"})])
    source.ref_targets = ["section:99"]
    assert not assoc._retrieve_support(source, [target])
    source.ref_targets = []
    source.attributes["actor"] = "Warehouse staff"
    target.attributes["actor"] = "Procurement officers"
    assert not assoc._retrieve_support(source, [target])
