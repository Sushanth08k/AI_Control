import pytest

from src.dependency_graph import RequirementDependencyBuilder
from src.evaluation.compiler import RequirementIRCompiler
from src.local_embeddings import local_provider
from src.models import ControlRequirement, SourceFragmentRef


class Similarity:
    def similarity(self, a, b):
        return 0.93


def rule(key, action, scope, text, doc="A", **fields):
    ref = SourceFragmentRef(fragment_id=key, document_id=doc, text=text, attribute="action_and_scope")
    return ControlRequirement(requirement_id=key, document_ids=[doc], source_fragments=[ref],
                              requirement_text=text, scope=scope, action=action,
                              action_lemma=action, **fields)


def test_high_similarity_cannot_override_action_scope_or_document():
    hold = rule("h", "exclude", "invoices", "Invoices on hold must be excluded from routine deletion until released.")
    delete = rule("d", "delete or destroy", "invoices", "Expired invoices must be deleted or destroyed.")
    rules = [hold, delete, rule("x", "retain", "invoices", "Invoices must be retained."),
             rule("y", "delete", "receipts", "Receipts must be deleted."),
             rule("z", "delete", "invoices", "Invoices must be deleted.", doc="B")]
    edge, = RequirementDependencyBuilder(Similarity())._conditional_candidates(rules)
    assert (edge.source_fragment_id, edge.target_fragment_id) == ("h", "d")
    assert edge.applicability == hold.requirement_text and edge.review_only
    assert edge.relationship_type.value == "EXCEPTION_TO"
    assert not RequirementIRCompiler().compile_all(rules, [edge])[1].defeaters


def test_after_gate_does_not_make_alternatives_unconditional():
    rules = [rule("a", "approve or reject", "requests", "Staff must approve or reject requests."),
             rule("b", "issue", "requests", "After approval, staff must issue requests.",
                  dependency="After approval")]
    edge, = RequirementDependencyBuilder(Similarity())._conditional_candidates(rules)
    assert edge.review_only and edge.review_required and edge.applicability == "After approval"
    assert edge.relationship_type.value == "PREREQUISITE_OF"
    assert "approve" in edge.explanation
    assert not RequirementIRCompiler().compile_all(rules, [edge])[1].prerequisite_ids
    assert not list(RequirementDependencyBuilder()._conditional_candidates(rules))


def test_missing_model(monkeypatch, tmp_path):
    monkeypatch.setenv("CONTROL_MINILM_DIR", str(tmp_path))
    assert local_provider() is None


def test_real_local_embeddings():
    model = local_provider()
    if model is None:
        pytest.skip("Local MiniLM not configured")
    assert model.similarity("Keep customer files", "Retain client records") > model.similarity(
        "Keep customer files", "Check the temperature of the warehouse")
