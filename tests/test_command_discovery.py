import pytest

from src.pipeline import ControlExtractionPipeline


@pytest.fixture(scope="module")
def pipeline():
    return ControlExtractionPipeline(use_embeddings=False)


def test_implicit_commands(pipeline):
    result = pipeline.run_bytes(
        b"1. Control Requirements\n- Review accounts monthly.\n- Do not share passwords.", "policy.txt")
    review, prohibit = result.requirements
    assert review.action_lemma == "review" and review.frequency == "monthly"
    assert review.actor is None and review.review_required
    assert review.modality.value == "must"
    assert prohibit.modality.value == "must_not"
    assert prohibit.original_requirement_text == "Do not share passwords."


def test_shared_role_object(pipeline):
    result = pipeline.run_bytes(
        b"1. Responsibilities\nBranch managers review and approve requests.", "roles.txt")
    assert [(q.action_lemma, q.object) for q in result.requirements] == [
        ("review", "requests"), ("approve", "requests")]


def test_independent_commands_keep_original_source(pipeline):
    source = "Maintain an inventory; disable default credentials."
    result = pipeline.run_bytes(("1. Controls\n- " + source).encode(), "inventory.txt")
    assert [q.action_lemma for q in result.requirements] == ["maintain", "disable"]
    assert all(q.original_requirement_text == source for q in result.requirements)


def test_advice_and_explicit_modality(pipeline):
    result = pipeline.run_bytes(
        b"1. Recommendations\n- Review incidents weekly.\n- Staff must report breaches.", "guide.txt")
    assert [q.modality.value for q in result.requirements] == ["should", "must"]


def test_background_and_semantic_review_are_isolated(pipeline, monkeypatch):
    class Provider:
        def similarity(self, text, example):
            return 0.95

    monkeypatch.setattr(pipeline.extractor, "embedding_provider", Provider())
    result = pipeline.run_bytes_batch([
        (b"1. Purpose\n- Protect confidential data.", "purpose.txt"),
        (b"1. Controls\n- Historical incidents appear in this register.", "history.txt"),
    ])
    assert not result.requirements
    statements = {s.document_name: s for s in result.unclassified_statements}
    assert statements["purpose.txt"].semantic_similarity is None
    assert statements["history.txt"].semantic_similarity == 0.95
    assert len({s.document_id for s in statements.values()}) == 2
