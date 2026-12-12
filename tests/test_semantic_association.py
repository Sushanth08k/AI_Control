from __future__ import annotations

from src.associator import CrossContextAssociator
from src.models import (
    AttributeType,
    ModalityType,
    RequirementFragment,
)
from src.pipeline import ControlExtractionPipeline


def _frag(
    fid: str,
    text: str,
    *,
    doc_id: str = "doc-1",
    is_anchor: bool = True,
    kind: str = "obligation",
    section_id: str = "sec-1",
    modality: ModalityType = ModalityType.MANDATORY,
    actor: str | None = None,
    action: str | None = None,
    action_lemma: str | None = None,
    obj: str | None = None,
    ref_targets: list[str] | None = None,
) -> RequirementFragment:
    attrs = {}
    if actor:
        attrs["actor"] = actor
    if action:
        attrs["action"] = action
    if obj:
        attrs["object"] = obj
    attrs["modality"] = modality.value
    return RequirementFragment(
        fragment_id=fid,
        document_id=doc_id,
        document_name=f"{doc_id}.txt",
        text=text,
        page=1,
        section_id=section_id,
        section_number=section_id.replace("sec-", ""),
        block_id=f"blk-{fid}",
        order_index=0,
        primary_attribute=AttributeType.ACTION,
        is_anchor=is_anchor,
        fragment_kind=kind,
        action_lemma=action_lemma,
        attributes=attrs,
        ref_targets=ref_targets or [],
    )


def test_1_logically_related_without_explicit_reference():
    f1 = _frag(
        "F-1",
        "All production databases must be backed up daily.",
        action="backed up",
        action_lemma="backup",
        obj="production databases",
    )
    f2 = _frag(
        "F-2",
        "Backup logs must be retained for 90 days.",
        action="retained",
        action_lemma="retain",
        obj="backup logs",
    )
    assoc = CrossContextAssociator()
    _, _, rels, _ = assoc.associate_detailed([f1, f2], None)

    sem_rels = [r for r in rels if r.evidence_type == "SEMANTIC_RELATIONSHIP"]
    assert len(sem_rels) == 1
    rel = sem_rels[0]
    assert rel.source_fragment_id == "F-2"
    assert rel.target_fragment_id == "F-1"
    assert rel.semantic_relationship == "backup_to_log_retention"
    assert rel.guard_result == "passed"
    assert 0.55 <= rel.confidence <= 0.68
    assert "backup" in rel.explanation.lower()


def test_2_high_word_similarity_different_meaning_not_associated():
    f1 = _frag(
        "F-1",
        "All production servers must be patched within 7 days.",
        action="patched",
        action_lemma="patch",
        obj="production servers",
    )
    f2 = _frag(
        "F-2",
        "All production server naming conventions must be documented within 7 days.",
        action="documented",
        action_lemma="document",
        obj="production server naming conventions",
    )
    assoc = CrossContextAssociator()
    _, _, rels, _ = assoc.associate_detailed([f1, f2], None)
    assert not [r for r in rels if r.evidence_type == "SEMANTIC_RELATIONSHIP"]


def test_3_different_environment_tiers_blocked():
    f1 = _frag(
        "F-1",
        "All production databases must be backed up daily.",
        action="backed up",
        action_lemma="backup",
        obj="production databases",
    )
    f2 = _frag(
        "F-2",
        "Staging backup logs must be retained for 90 days.",
        action="retained",
        action_lemma="retain",
        obj="staging backup logs",
    )
    assoc = CrossContextAssociator()
    _, _, rels, _ = assoc.associate_detailed([f1, f2], None)
    assert not [r for r in rels if r.evidence_type == "SEMANTIC_RELATIONSHIP"]


def test_4_conflicting_actors_or_actions_blocked():
    # Conflicting actors
    f1 = _frag(
        "F-1",
        "All production databases must be backed up daily.",
        actor="Database Reliability Team",
        action="backed up",
        action_lemma="backup",
    )
    f2 = _frag(
        "F-2",
        "Backup logs must be retained for 90 days.",
        actor="Facilities Reception",
        action="retained",
        action_lemma="retain",
    )
    assoc = CrossContextAssociator()
    _, _, rels, _ = assoc.associate_detailed([f1, f2], None)
    assert not [r for r in rels if r.evidence_type == "SEMANTIC_RELATIONSHIP"]

    # Conflicting actions (encrypt vs delete)
    f3 = _frag(
        "F-3",
        "Audit records must be encrypted at rest.",
        action="encrypted",
        action_lemma="encrypt",
    )
    f4 = _frag(
        "F-4",
        "Audit logs must be deleted after 90 days.",
        action="deleted",
        action_lemma="delete",
    )
    _, _, rels2, _ = assoc.associate_detailed([f3, f4], None)
    assert not [r for r in rels2 if r.evidence_type == "SEMANTIC_RELATIONSHIP"]


def test_5_different_modalities_blocked():
    f1 = _frag(
        "F-1",
        "All production databases must be backed up daily.",
        modality=ModalityType.MANDATORY,
        action="backed up",
        action_lemma="backup",
    )
    f2 = _frag(
        "F-2",
        "Backup logs should be retained for 90 days.",
        modality=ModalityType.RECOMMENDED,
        action="retained",
        action_lemma="retain",
    )
    assoc = CrossContextAssociator()
    _, _, rels, _ = assoc.associate_detailed([f1, f2], None)
    assert not [r for r in rels if r.evidence_type == "SEMANTIC_RELATIONSHIP"]


def test_6_related_statements_across_unrelated_documents_blocked():
    f1 = _frag(
        "F-1",
        "All production databases must be backed up daily.",
        doc_id="doc-1",
        action="backed up",
        action_lemma="backup",
    )
    f2 = _frag(
        "F-2",
        "Backup logs must be retained for 90 days.",
        doc_id="doc-2",
        action="retained",
        action_lemma="retain",
    )
    assoc = CrossContextAssociator()
    _, _, rels, _ = assoc.associate_detailed([f1, f2], None)
    assert not [r for r in rels if r.evidence_type == "SEMANTIC_RELATIONSHIP"]


def test_7_insufficient_semantic_confidence_left_unresolved():
    f1 = _frag(
        "F-1",
        "All production databases must be backed up daily.",
        action="backed up",
        action_lemma="backup",
    )
    f2 = _frag(
        "F-2",
        "Backup logs must be retained for 90 days.",
        is_anchor=False,
        kind="qualifier",
        section_id="sec-2",
        action="retained",
        action_lemma="retain",
    )
    # Require higher confidence threshold than semantic max (0.68)
    assoc = CrossContextAssociator(min_score=0.72)
    _, unresolved, rels, _ = assoc.associate_detailed([f1, f2], None)
    assert not [r for r in rels if r.evidence_type == "SEMANTIC_RELATIONSHIP"]
    assert any(u.fragment_id == "F-2" for u in unresolved)


def test_8_explicit_reference_and_table_no_regression_and_ranking():
    pipe = ControlExtractionPipeline()
    res = pipe.run_file("tests/fixtures/Doc2 Retention Standard.docx")
    assert len(res.requirements) == 3
    table_rels = [r for r in res.fragment_relationships if r.relationship_type.value == "REFERS_TO"]
    assert table_rels
    assert all(r.confidence >= 0.85 for r in table_rels)


def test_9_unseen_relationship_generalizes_without_hardcoded_type():
    f1 = _frag(
        "F-1",
        "Encryption keys must be rotated every 90 days.",
        action="rotated",
        action_lemma="rotate",
        obj="encryption keys",
    )
    f2 = _frag(
        "F-2",
        "Encryption key rotation records must be retained for 5 years.",
        section_id="sec-2",
        action="retained",
        action_lemma="retain",
        obj="encryption key rotation records",
    )
    assoc = CrossContextAssociator()
    _, _, rels, _ = assoc.associate_detailed([f1, f2], None)
    sem = [r for r in rels if r.evidence_type == "SEMANTIC_RELATIONSHIP"]
    assert len(sem) == 1
    assert sem[0].target_fragment_id == "F-1"
    assert sem[0].semantic_relationship.startswith("general:")
    assert 0.55 <= sem[0].confidence <= 0.63


def test_10_topical_only_and_contradictory_obligations_rejected():
    f1 = _frag(
        "F-1",
        "Production databases must be backed up daily.",
        action="backed up",
        action_lemma="backup",
        obj="production databases",
    )
    f_topical = _frag(
        "F-T",
        "Production databases must be monitored continuously.",
        section_id="sec-2",
        action="monitored",
        action_lemma="monitor",
        obj="production databases",
    )
    f_contra = _frag(
        "F-C",
        "Production databases must be deleted after 30 days.",
        section_id="sec-3",
        action="deleted",
        action_lemma="delete",
        obj="production databases",
    )
    assoc = CrossContextAssociator()
    _, _, rels, _ = assoc.associate_detailed([f1, f_topical, f_contra], None)
    assert not [r for r in rels if r.evidence_type == "SEMANTIC_RELATIONSHIP"]
