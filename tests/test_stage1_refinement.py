from __future__ import annotations

from pathlib import Path

from src.models import DependencyRelationType, ModalityType
from src.pipeline import ControlExtractionPipeline
from src.taxonomy import TerminologyNormalizer


def test_compound_obligation_splitting_preserves_distinct_modalities(tmp_path: Path):
    p = tmp_path / "compound.txt"
    p.write_text(
        "The reason for granting access must be documented, "
        "and the exception should not become a permanent change to the employee's access privileges.\n",
        encoding="utf-8",
    )
    res = ControlExtractionPipeline().run_file(p)
    assert res.metadata.num_requirements == 2
    assert res.requirements[0].modality == ModalityType.MANDATORY
    assert res.requirements[1].modality == ModalityType.PROHIBITION
    # Shared block traceability
    assert res.fragments[0].block_id == res.fragments[1].block_id


def test_passive_voice_scope_and_no_invented_actor(tmp_path: Path):
    p = tmp_path / "passive_scope.txt"
    p.write_text(
        "Activities performed through employee accounts, including successful access and changes to access privileges, "
        "must be recorded. These records should remain available for audit and investigation purposes for a minimum period of 90 days.\n",
        encoding="utf-8",
    )
    res = ControlExtractionPipeline().run_file(p)
    assert res.metadata.num_requirements == 1
    req = res.requirements[0]
    assert req.actor is None
    assert (req.action or "").lower() == "recorded"
    assert req.scope is not None
    assert "activities performed through employee accounts" in req.scope.lower()
    assert len(req.source_fragments) == 2


def test_restores_to_dependency_and_exception_to_mfa(tmp_path: Path):
    p1 = tmp_path / "mfa_policy.txt"
    p1.write_text(
        "Employees working with the organization's banking applications are expected to use multi-factor authentication "
        "whenever they access systems containing customer or financial information.\n",
        encoding="utf-8",
    )
    p2 = tmp_path / "mfa_exception.txt"
    p2.write_text(
        "Employees with approved emergency access exceptions may temporarily bypass multi-factor authentication.\n"
        "Employees must return to standard authentication once normal operations are restored.\n",
        encoding="utf-8",
    )
    res = ControlExtractionPipeline().run_files([p1, p2])
    assert res.metadata.num_requirements == 3

    comparisons = ControlExtractionPipeline().compare_documents(res)
    assert all(d.source_document_id == d.target_document_id for d in res.dependencies)
    types = {d.relationship_type for d in comparisons}
    assert DependencyRelationType.EXCEPTION_TO in types
    assert DependencyRelationType.RESTORES_TO in types

    # Restoration sentence must NOT be classified as EXCEPTION_TO
    exc_deps = [d for d in res.dependencies if d.relationship_type == DependencyRelationType.EXCEPTION_TO]
    assert not any("return to standard authentication" in d.evidence.lower() for d in exc_deps)


def test_weak_taxonomy_mappings_suppressed():
    norm = TerminologyNormalizer()
    # Single generic terms like "Access", "a record", "authorization" must not map to specific concepts
    m1 = norm.normalize_fragment("Employees need access to a banking application.", candidate_terms=["access", "a banking application", "a record", "authorization"])
    canonicals = {m.suggested_canonical_term for m in m1}
    assert "Access review" not in canonicals
    assert "Technical exception" not in canonicals
    assert "Data retention" not in canonicals
    assert "Change approval" not in canonicals


def test_document_local_coreference_does_not_cross_unrelated_docs(tmp_path: Path):
    p1 = tmp_path / "doc1.txt"
    p1.write_text(
        "Access permissions must be reviewed every 30 days. "
        "These reviews are expected to take place at least once every month.\n",
        encoding="utf-8",
    )
    p2 = tmp_path / "doc2.txt"
    p2.write_text(
        "Approved emergency access exception records must be maintained. "
        "These records must be examined every 30 days.\n",
        encoding="utf-8",
    )
    res = ControlExtractionPipeline().run_files([p1, p2])
    # Each coreference stays within its own document
    for req in res.requirements:
        doc_ids = {s.document_id for s in req.source_fragments}
        assert len(doc_ids) == 1


def test_invalid_metadata_rejected_and_flagged(tmp_path: Path):
    p = tmp_path / "prose_only.txt"
    p.write_text(
        "Access Policy\n"
        "This policy applies to all system owners, including temporary staff and contractors who have access.\n",
        encoding="utf-8",
    )
    res = ControlExtractionPipeline().run_file(p)
    pm = res.policy_metadata
    assert pm is not None
    assert pm.department is None
    assert pm.applicable_scope is None
    assert pm.review_required is True
