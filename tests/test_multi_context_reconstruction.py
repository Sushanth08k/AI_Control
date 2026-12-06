from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import docx
import pytest

from src.experiments import run_annotated_benchmark_evaluation
from src.models import (
    BlockType,
    DependencyRelationType,
    FragmentRelationType,
    ValidationIssueCategory,
)
from src.pipeline import ControlExtractionPipeline
from src.reconstructor import DocumentExtractionPackage, MultiDocumentRequirementReconstructor


@pytest.fixture(scope="module")
def pipeline() -> ControlExtractionPipeline:
    return ControlExtractionPipeline()


def test_a_multi_section_reconstruction(pipeline: ControlExtractionPipeline, tmp_path: Path):
    """Test A: One requirement distributed across three sections -> one requirement with three source references."""
    p = tmp_path / "three_sections.md"
    p.write_text(
        "# 1. Privileged Access\n"
        "Privileged database accounts must undergo access reviews.\n\n"
        "# 2. Review Frequency\n"
        "These reviews must be performed every 90 days.\n\n"
        "# 3. Review Evidence\n"
        "Evidence of these reviews must be retained for 7 years.\n",
        encoding="utf-8",
    )
    res = pipeline.run_file(p)
    assert res.metadata.num_requirements == 1
    req = res.requirements[0]
    assert len(req.source_fragments) == 3
    sections = {s.section for s in req.source_fragments}
    assert sections == {"1", "2", "3"}
    assert req.frequency == "every 90 days"
    assert req.retention_period is not None and "7 years" in req.retention_period.lower()
    assert "frequency" in req.attribute_provenance
    assert "retention_period" in req.attribute_provenance


def test_b_table_based_extraction(pipeline: ControlExtractionPipeline, tmp_path: Path):
    """Test B: Table containing multiple controls -> row-level associations without mixing across rows."""
    p = tmp_path / "control_table.md"
    p.write_text(
        "# 1. Security Control Schedule\n"
        "Table 1: Control Matrix\n"
        "| Control | Responsible Role | Frequency | Retention |\n"
        "| --- | --- | --- | --- |\n"
        "| Database Backup | DBA | Daily | 90 days |\n"
        "| Access Review | Security Officer | Quarterly | 1 year |\n"
        "Note: Applies to all Tier-1 systems.\n",
        encoding="utf-8",
    )
    res = pipeline.run_file(p)
    assert len(res.tables) == 1
    assert res.tables[0].caption == "Table 1: Control Matrix"
    assert len(res.tables[0].footnotes) == 1
    assert res.metadata.num_requirements == 2

    db_req = next(r for r in res.requirements if "database backup" in r.requirement_text.lower())
    ar_req = next(r for r in res.requirements if "access review" in r.requirement_text.lower())

    assert db_req.actor == "DBA"
    assert db_req.frequency == "Daily"
    assert db_req.retention_period == "90 days"
    assert db_req.source_fragments[0].table_id == "tbl-1"
    assert db_req.source_fragments[0].row_index == 1

    assert ar_req.actor == "Security Officer"
    assert ar_req.frequency == "Quarterly"
    assert ar_req.retention_period == "1 year"
    assert ar_req.source_fragments[0].row_index == 2


def test_c_paragraph_plus_table(pipeline: ControlExtractionPipeline, tmp_path: Path):
    """Test C: Obligation in paragraph + attributes in table -> unified reconstruction with dual provenance."""
    p = tmp_path / "para_table.md"
    p.write_text(
        "# 1. Database Backup Controls\n"
        "Database backups must be performed by the Database Administrator.\n\n"
        "| Control | Frequency | Retention |\n"
        "| --- | --- | --- |\n"
        "| Database Backup | Daily | 90 days |\n",
        encoding="utf-8",
    )
    res = pipeline.run_file(p)
    assert res.metadata.num_requirements == 1
    req = res.requirements[0]
    assert req.actor == "Database Administrator"
    assert req.frequency == "Daily"
    assert req.retention_period == "90 days"
    assert len(req.source_fragments) == 2
    assert any(s.table_id is not None for s in req.source_fragments)
    assert any(s.table_id is None for s in req.source_fragments)
    assert "frequency" in req.attribute_provenance
    assert req.attribute_provenance["frequency"][0].table_id == "tbl-1"


def test_d_cross_document_reconstruction(pipeline: ControlExtractionPipeline, tmp_path: Path):
    """Test D: Actor defined in Doc A, obligation and frequency in Doc B -> cross-document reconstruction."""
    p1 = tmp_path / "doc_roles.txt"
    p1.write_text(
        "Policy ID: POL-ROLES | Version 1.0\n"
        "1. Database Roles\n"
        "The Database Administrator is responsible for maintaining database backups.\n",
        encoding="utf-8",
    )
    p2 = tmp_path / "doc_backup.txt"
    p2.write_text(
        "Policy ID: STD-BACKUP | Version 1.0\n"
        "1. Backup Standard\n"
        "Full database backups must be performed every 24 hours.\n",
        encoding="utf-8",
    )
    res = pipeline.run_files([p1, p2])
    assert res.metadata.num_requirements == 1
    req = res.requirements[0]
    assert req.actor == "Database Administrator"
    assert req.frequency == "every 24 hours"
    assert set(req.document_names) == {"doc_roles.txt", "doc_backup.txt"}
    assert len(req.source_fragments) == 2
    assert "actor" in req.attribute_provenance
    assert req.attribute_provenance["actor"][0].document_name == "doc_roles.txt"
    assert req.attribute_provenance["frequency"][0].document_name == "doc_backup.txt"


def test_e_independent_requirements_not_merged(pipeline: ControlExtractionPipeline, tmp_path: Path):
    """Test E: Two documents sharing domain terminology but describing different obligations stay separate."""
    p1 = tmp_path / "doc_mfa.txt"
    p1.write_text(
        "Policy ID: POL-1 | Version 1.0\n"
        "1. Access\n"
        "Administrators must enable MFA for production databases.\n",
        encoding="utf-8",
    )
    p2 = tmp_path / "doc_enc.txt"
    p2.write_text(
        "Policy ID: POL-2 | Version 1.0\n"
        "1. Encryption\n"
        "Production databases must be encrypted at rest using AES-256.\n",
        encoding="utf-8",
    )
    res = pipeline.run_files([p1, p2])
    assert res.metadata.num_requirements == 2
    assert not any(
        d.relationship_type in (DependencyRelationType.DUPLICATES, DependencyRelationType.CONFLICTS_WITH)
        for d in res.dependencies
    )


def test_f_conflicting_requirements_cross_document(pipeline: ControlExtractionPipeline, tmp_path: Path):
    """Test F: Two applicable documents specify different frequencies -> conflict reported without choosing winner."""
    p1 = tmp_path / "conflict_a.txt"
    p1.write_text(
        "Policy ID: POL-CA | Version 1.0\n"
        "1. Access Review\n"
        "Privileged accounts must be reviewed every 30 days.\n",
        encoding="utf-8",
    )
    p2 = tmp_path / "conflict_b.txt"
    p2.write_text(
        "Policy ID: POL-CB | Version 1.0\n"
        "1. Access Standard\n"
        "Privileged accounts must be reviewed every 90 days.\n",
        encoding="utf-8",
    )
    res = pipeline.run_files([p1, p2])
    assert res.metadata.num_requirements == 2
    conflicts = [d for d in res.dependencies if d.relationship_type == DependencyRelationType.CONFLICTS_WITH]
    assert len(conflicts) == 1
    assert conflicts[0].review_required is True
    assert all(r.review_required for r in res.requirements)
    assert any(vi.category == ValidationIssueCategory.REQUIREMENT_CONFLICT for vi in res.validation_issues)


def test_g_exception_handling_across_sections(pipeline: ControlExtractionPipeline, tmp_path: Path):
    """Test G: Exception in one section qualifies a requirement elsewhere."""
    p = tmp_path / "exception_sections.md"
    p.write_text(
        "# 1. Authentication\n"
        "Employees must use multi-factor authentication when accessing banking systems.\n\n"
        "# 4. Exceptions\n"
        "Except for approved emergency maintenance on banking systems.\n",
        encoding="utf-8",
    )
    res = pipeline.run_file(p)
    assert res.metadata.num_requirements == 1
    req = res.requirements[0]
    assert req.exception is not None
    assert "emergency maintenance" in req.exception.lower()
    assert len(req.exceptions) == 1
    assert any(fr.relationship_type == FragmentRelationType.EXCEPTION_TO for fr in res.fragment_relationships)


def test_h_duplicate_requirements_different_terminology(pipeline: ControlExtractionPipeline, tmp_path: Path):
    """Test H: Same obligation expressed with different terminology across two documents -> DUPLICATES identified."""
    p1 = tmp_path / "dup_a.txt"
    p1.write_text(
        "Policy ID: POL-DA | Version 1.0\n"
        "1. Classification\n"
        "Information assets must be classified by the Data Owner.\n",
        encoding="utf-8",
    )
    p2 = tmp_path / "dup_b.txt"
    p2.write_text(
        "Policy ID: POL-DB | Version 1.0\n"
        "1. Governance\n"
        "Data assets must be categorized by the Data Owner.\n",
        encoding="utf-8",
    )
    res = pipeline.run_files([p1, p2])
    assert res.metadata.num_requirements == 2
    dups = [d for d in res.dependencies if d.relationship_type == DependencyRelationType.DUPLICATES]
    assert len(dups) == 1
    assert {r.document_names[0] for r in res.requirements} == {"dup_a.txt", "dup_b.txt"}


def test_i_ambiguous_association_unresolved_and_flagged(pipeline: ControlExtractionPipeline, tmp_path: Path):
    """Test I: Similar fragments lacking sufficient evidence remain unresolved and flagged."""
    p1 = tmp_path / "ambig_1.txt"
    p1.write_text(
        "Policy ID: POL-A1 | Version 1.0\n"
        "1. Encryption\n"
        "Customer databases must be encrypted at rest.\n",
        encoding="utf-8",
    )
    p2 = tmp_path / "ambig_2.txt"
    p2.write_text(
        "Policy ID: POL-A2 | Version 1.0\n"
        "1. Schedule\n"
        "Every 90 days.\n",
        encoding="utf-8",
    )
    res = pipeline.run_files([p1, p2])
    assert res.metadata.num_requirements == 1
    assert len(res.unresolved_fragments) == 1
    assert res.requirements[0].frequency is None
    assert any(vi.category == ValidationIssueCategory.ASSOCIATION_UNCERTAINTY for vi in res.validation_issues)


def test_j_backward_compatibility_and_cli(tmp_path: Path, monkeypatch):
    """Test J: Single-doc and multi-doc CLI execution continue working cleanly."""
    import cli

    p1 = tmp_path / "cli_doc1.txt"
    p1.write_text("1. MFA\nAll users must enable MFA.\n", encoding="utf-8")
    p2 = tmp_path / "cli_doc2.txt"
    p2.write_text("1. Backups\nDatabases must be backed up daily.\n", encoding="utf-8")

    out1 = tmp_path / "cli_out_single.json"
    monkeypatch.setattr(sys, "argv", ["cli.py", str(p1), "-o", str(out1)])
    assert cli.main() == 0
    data1 = json.loads(out1.read_text(encoding="utf-8"))
    assert data1["metadata"]["num_requirements"] == 1

    out2 = tmp_path / "cli_out_multi.json"
    monkeypatch.setattr(sys, "argv", ["cli.py", str(p1), str(p2), "-o", str(out2)])
    assert cli.main() == 0
    data2 = json.loads(out2.read_text(encoding="utf-8"))
    assert data2["metadata"]["num_requirements"] == 2
    assert len(data2["policy_metadata_list"]) == 2


def test_hierarchical_parsing_nested_lists_and_docx_tables(pipeline: ControlExtractionPipeline, tmp_path: Path):
    """Verify nested list hierarchy, captions, footnotes, and DOCX table structure."""
    md_path = tmp_path / "nested.md"
    md_path.write_text(
        "# 1. Access\n"
        "## 1.1 Controls\n"
        "- Primary accounts must enforce MFA.\n"
        "  - Hardware tokens must be used for administrators.\n",
        encoding="utf-8",
    )
    parsed = pipeline.parser.parse_file(md_path)
    list_blocks = [b for b in parsed.blocks if b.block_type == BlockType.LIST_ITEM]
    assert len(list_blocks) == 2
    assert list_blocks[0].list_level == 0
    assert list_blocks[1].list_level == 1
    assert list_blocks[1].parent_block_id == list_blocks[0].block_id
    assert list_blocks[1].section_hierarchy == ["1. Access", "1.1. Controls"]

    # DOCX table with caption and cells
    docx_path = tmp_path / "tbl.docx"
    d = docx.Document()
    d.add_heading("1. Controls", level=1)
    d.add_paragraph("Table 1: Backup Schedule")
    t = d.add_table(rows=2, cols=3)
    t.cell(0, 0).text = "Control"
    t.cell(0, 1).text = "Owner"
    t.cell(0, 2).text = "Frequency"
    t.cell(1, 0).text = "Database Backup"
    t.cell(1, 1).text = "DBA"
    t.cell(1, 2).text = "Daily"
    d.save(str(docx_path))

    res = pipeline.run_file(docx_path)
    assert len(res.tables) == 1
    assert res.tables[0].caption == "Table 1: Backup Schedule"
    assert len(res.tables[0].cells) == 3
    assert res.requirements[0].actor == "DBA"
    assert res.requirements[0].frequency == "Daily"


def test_annotated_benchmark_evaluation_suite():
    """Run manually annotated ground-truth evaluation across all 8 required categories."""
    report = run_annotated_benchmark_evaluation()
    assert report.dataset_type == "manually_annotated"
    assert report.cases_evaluated == 8
    assert len(report.by_category) == 8
    assert report.requirement_f1 >= 0.85
    assert report.attribute_f1 >= 0.85
    assert report.provenance_completeness == 1.0
    assert report.table_extraction_accuracy == 1.0
    assert report.cross_section_reconstruction_accuracy == 1.0
    assert report.cross_document_reconstruction_accuracy == 1.0
    assert report.conflict_identification_accuracy == 1.0
