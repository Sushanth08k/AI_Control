from __future__ import annotations

from pathlib import Path

import pytest

from src.models import DependencyRelationType
from src.pipeline import ControlExtractionPipeline


@pytest.fixture(scope="module")
def pipeline() -> ControlExtractionPipeline:
    return ControlExtractionPipeline()


def test_unrelated_same_section_produces_no_dependencies(
    pipeline: ControlExtractionPipeline, tmp_path: Path
):
    p = tmp_path / "unrelated.txt"
    p.write_text(
        "1. General Controls\n"
        "All laptops must have full disk encryption enabled.\n"
        "Visitor badges must be returned at the reception desk.\n",
        encoding="utf-8",
    )
    res = pipeline.run_file(p)
    assert res.metadata.num_requirements == 2
    assert res.dependencies == []


def test_conflicting_obligations_flagged_for_review(
    pipeline: ControlExtractionPipeline, tmp_path: Path
):
    p = tmp_path / "conflict.txt"
    p.write_text(
        "1. Retention\n"
        "Audit logs must be retained for 90 days.\n"
        "Audit logs must not be retained for 90 days.\n",
        encoding="utf-8",
    )
    res = pipeline.run_file(p)
    conflicts = [
        d for d in res.dependencies if d.relationship_type == DependencyRelationType.CONFLICTS_WITH
    ]
    assert len(conflicts) == 1
    assert conflicts[0].review_required is True


def test_opposite_modalities_with_distinct_conditions_are_not_assumed_conflicting(
    pipeline: ControlExtractionPipeline,
):
    different = pipeline.run_bytes(
        b"Payment records must be disclosed when legally required.\n"
        b"Payment records must not be disclosed when prohibited by contract.\n",
        "conditional_disclosure.txt",
    )
    assert not any(d.relationship_type == DependencyRelationType.CONFLICTS_WITH for d in different.dependencies)

    same = pipeline.run_bytes(
        b"Audit logs must be retained for 90 days if created in production.\n"
        b"Audit logs must not be retained for 90 days if created in production.\n",
        "same_condition_conflict.txt",
    )
    assert any(d.relationship_type == DependencyRelationType.CONFLICTS_WITH for d in same.dependencies)

    different_actions = pipeline.run_bytes(
        b"Records must be retained for five years.\n"
        b"Records must not be archived for disposal.\n",
        "different_actions.txt",
    )
    assert not any(d.relationship_type == DependencyRelationType.CONFLICTS_WITH for d in different_actions.dependencies)


def test_cross_section_dependency_and_prerequisite(
    pipeline: ControlExtractionPipeline, tmp_path: Path
):
    p = tmp_path / "cross_dep.md"
    p.write_text(
        "# 2. Backup Schedule\n"
        "The System Owner must approve the backup schedule.\n\n"
        "# 5. Execution\n"
        "Technology Operations must run backups in accordance with Section 2.\n",
        encoding="utf-8",
    )
    res = pipeline.run_file(p)
    types = {d.relationship_type for d in res.dependencies}
    assert DependencyRelationType.PREREQUISITE_OF in types
    assert len(res.dependencies) == res.dependency_graph_stats["total_dependency_edges"]


def test_backup_policy_legal_hold_and_exception(
    pipeline: ControlExtractionPipeline, tmp_path: Path
):
    p = tmp_path / "backup_policy.txt"
    p.write_text(
        "1. Backup Requirements\n"
        "Backup copies must be retained for 90 days from the date the backup is created.\n"
        "2. Exceptions and Legal Hold\n"
        "Any exception to the backup copies retention requirements must be approved in writing.\n"
        "If a legal hold applies to backup copies, the affected copies must not be deleted until the Legal Department confirms release.\n",
        encoding="utf-8",
    )
    res = pipeline.run_file(p)
    types = {d.relationship_type for d in res.dependencies}
    assert DependencyRelationType.EXCEPTION_TO in types
    assert DependencyRelationType.CONSTRAINS in types


def test_archival_policy_modifies_and_duplicates(
    pipeline: ControlExtractionPipeline, tmp_path: Path
):
    p = tmp_path / "archival_policy.txt"
    p.write_text(
        "1. Archival\n"
        "Financial transaction records must be retained for five years.\n"
        "Financial transaction records retention must be extended to ten years if an investigation occurs.\n"
        "Financial transaction records must be retained for five years.\n",
        encoding="utf-8",
    )
    res = pipeline.run_file(p)
    types = {d.relationship_type for d in res.dependencies}
    assert DependencyRelationType.MODIFIES in types
    assert DependencyRelationType.DUPLICATES not in types
    assert len(res.requirements) == 2
    assert len(res.requirements[0].source_fragments) == 2
