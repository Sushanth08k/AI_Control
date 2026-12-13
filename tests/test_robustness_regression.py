from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import docx
import pymupdf
import pytest

from src.experiments import run_annotated_benchmark_evaluation
from src.graph_evaluation import run_external_evaluation
from src.models import (
    DependencyRelationType,
    FragmentRelationType,
    ValidationIssueCategory,
)
from src.pipeline import ControlExtractionPipeline


@pytest.fixture(scope="module")
def pipeline() -> ControlExtractionPipeline:
    return ControlExtractionPipeline()


def test_cross_doc_no_false_actor_assignment_for_incompatible_action(
    pipeline: ControlExtractionPipeline,
):
    """Defect 1 regression: 'DBA responsible for maintaining backups' must NOT assign DBA to 'backups must be encrypted'."""
    res = pipeline.run_bytes_batch(
        [
            (
                b"Policy ID: POL-1 | Version 1.0\n1. Roles\n"
                b"The Database Administrator is responsible for maintaining database backups.\n",
                "d1.txt",
            ),
            (
                b"Policy ID: POL-2 | Version 1.0\n1. Encryption\n"
                b"Database backups must be encrypted at rest every 24 hours.\n",
                "d2.txt",
            ),
        ]
    )
    assert res.metadata.num_requirements == 2
    enc_req = next(r for r in res.requirements if "encrypted" in r.requirement_text.lower())
    assert enc_req.actor is None
    assert not res.fragment_relationships
    assert not res.dependencies

    # Even an exact verb match cannot transfer responsibility between policies.
    res_valid = pipeline.run_bytes_batch(
        [
            (
                b"Policy ID: POL-VAL-1 | Version 1.0\n1. Roles\n"
                b"The Database Administrator is responsible for performing database backups.\n",
                "rv1.txt",
            ),
            (
                b"Policy ID: POL-VAL-2 | Version 1.0\n1. Schedule\n"
                b"Database backups must be performed every 24 hours.\n",
                "rv2.txt",
            ),
        ]
    )
    assert res_valid.metadata.num_requirements == 2
    assert res_valid.requirements[0].actor == "Database Administrator"
    assert res_valid.requirements[1].actor is None
    assert not res_valid.fragment_relationships
    assert not res_valid.dependencies

    # Also vague actor without matching object must remain independent
    res_vague = pipeline.run_bytes_batch(
        [
            (
                b"Policy ID: POL-V1 | Version 1.0\n1. Roles\n"
                b"The Security Team is responsible for security governance.\n",
                "v1.txt",
            ),
            (
                b"Policy ID: POL-V2 | Version 1.0\n1. Governance\n"
                b"Security logs must be reviewed weekly.\n",
                "v2.txt",
            ),
        ]
    )
    assert res_vague.metadata.num_requirements == 2
    log_req = next(r for r in res_vague.requirements if "security logs" in r.requirement_text.lower())
    assert log_req.actor is None


def test_table_no_false_actor_multi_frequency_and_intro_paragraph(
    pipeline: ControlExtractionPipeline,
):
    """Defects 2, 3, 4 regression: 'Patch Management' does not invent 'Management' actor, multi-frequency preserved, intro text skipped."""
    md_tbl = b"""# 1. Control Standards
The following table defines operational backup and review schedules.

Table 1: Operational Controls
| Control | Normal Frequency | Emergency Frequency | Condition | Exception |
| --- | --- | --- | --- | --- |
| Database Backup | Daily | Hourly | Production systems | Legacy read-only archives excluded |
| Patch Management | Monthly | Within 24 hours | Internet-facing hosts | Approved maintenance freeze |

Table 2: Audit Controls
| Control | Owner | Retention |
| --- | --- | --- |
| Access Logs | | 7 years |
| Change Tickets | Change Manager | 5 years |
"""
    res = pipeline.run_bytes(md_tbl, "complex_tables.md")
    assert len(res.tables) == 2
    assert res.metadata.num_requirements == 4
    assert len(res.unresolved_fragments) == 0

    patch_req = next(r for r in res.requirements if "patch management" in r.requirement_text.lower())
    assert patch_req.actor is None
    assert "Monthly" in (patch_req.frequency or "")
    assert "Within 24 hours" in (patch_req.frequency or "")

    db_req = next(r for r in res.requirements if "database backup" in r.requirement_text.lower())
    assert "Daily" in (db_req.frequency or "")
    assert "Hourly" in (db_req.frequency or "")
    assert db_req.condition == "Production systems"
    assert db_req.exception == "Legacy read-only archives excluded"

    logs_req = next(r for r in res.requirements if "access logs" in r.requirement_text.lower())
    assert logs_req.actor is None
    assert logs_req.retention_period == "7 years"


def test_multipage_pdf_table_and_docx_merged_cells_uncertainty(
    pipeline: ControlExtractionPipeline,
):
    """Defect 7 regression: multi-page PDF continuation tables stay linked; DOCX merged cells flagged uncertain."""
    doc = pymupdf.open()
    for pg, rows in [
        (1, [["Control", "Owner", "Frequency"], ["Backup", "DBA", "Daily"]]),
        (2, [["Control", "Owner", "Frequency"], ["Patching", "SysAdmin", "Monthly"]]),
    ]:
        page = doc.new_page()
        y = 72
        page.insert_text((72, y), f"Table 1: Controls (Page {pg})", fontsize=12)
        y += 20
        x_cols = [72, 200, 320, 450]
        for r_i, row in enumerate(rows):
            ry = y + r_i * 25
            for c_i, val in enumerate(row):
                page.draw_rect(pymupdf.Rect(x_cols[c_i], ry, x_cols[c_i + 1], ry + 25))
                page.insert_text((x_cols[c_i] + 5, ry + 17), val, fontsize=10)
    pdf_bytes = doc.tobytes()
    doc.close()

    res_pdf = pipeline.run_bytes(pdf_bytes, "multipage_tbl.pdf")
    assert len(res_pdf.tables) == 1
    assert res_pdf.tables[0].is_continuation is True
    assert res_pdf.tables[0].page == 1
    assert res_pdf.tables[0].page_end == 2
    assert res_pdf.metadata.num_requirements == 2

    # DOCX vertically merged cell must flag uncertainty
    d = docx.Document()
    d.add_heading("1. Schedule", level=1)
    tbl = d.add_table(rows=3, cols=3)
    tbl.cell(0, 0).text = "Control"
    tbl.cell(0, 1).text = "Owner"
    tbl.cell(0, 2).text = "Frequency"
    tbl.cell(1, 0).text = "Backup"
    tbl.cell(1, 1).text = "DBA"
    tbl.cell(1, 2).text = "Daily"
    tbl.cell(2, 0).text = "Verify"
    tbl.cell(2, 1).merge(tbl.cell(1, 1))
    tbl.cell(2, 2).text = "Weekly"
    buf = io.BytesIO()
    d.save(buf)

    res_docx = pipeline.run_bytes(buf.getvalue(), "merged.docx")
    assert len(res_docx.tables) == 1
    assert res_docx.tables[0].uncertain is True
    assert "merged" in (res_docx.tables[0].uncertainty_reason or "").lower()


def test_same_action_different_actors_general_vs_specialized_and_dangling_ref(
    pipeline: ControlExtractionPipeline,
):
    """Defect 5 regression: distinct actors are not duplicates; general vs specialized linked; missing Section 99 flagged."""
    text = (
        b"Policy ID: POL-REL | Version 1.0\n"
        b"1. Patching and Network\n"
        b"All systems must be patched within 30 days.\n"
        b"Production payment systems must be patched within 7 days.\n"
        b"The Network Team must review firewall rules quarterly.\n"
        b"The Cloud Team must review firewall rules quarterly.\n"
        b"Systems must comply with Section 99.\n"
    )
    res = pipeline.run_bytes(text, "rel.txt")
    assert res.metadata.num_requirements == 5

    cloud_req = next(r for r in res.requirements if "cloud team" in r.requirement_text.lower())
    assert cloud_req.actor == "Cloud Team"

    # Must NOT flag Network Team vs Cloud Team as DUPLICATES
    assert not any(d.relationship_type == DependencyRelationType.DUPLICATES for d in res.dependencies)

    # Specialized 'Production payment systems' refines general 'All systems'
    mod_deps = [d for d in res.dependencies if d.relationship_type == DependencyRelationType.MODIFIES]
    assert len(mod_deps) == 1

    # Dangling 'Section 99' reference flagged
    sec99_req = next(r for r in res.requirements if "section 99" in r.requirement_text.lower())
    assert sec99_req.review_required is True
    assert any(
        vi.category == ValidationIssueCategory.ASSOCIATION_UNCERTAINTY and "Section 99" in vi.message
        for vi in res.validation_issues
    )


def test_version_superseded_and_disjoint_applicable_scopes_precedence(
    pipeline: ControlExtractionPipeline,
):
    """Defect 6 regression: superseded vs active emits MODIFIES (not CONFLICTS_WITH); disjoint scopes do not conflict."""
    res = pipeline.run_bytes_batch(
        [
            (
                b"Policy ID: POL-OLD | Version 1.0\nStatus: Superseded\nApplicable Scope: Retail Banking\n"
                b"1. Access\nPrivileged accounts must be reviewed every 90 days.\n",
                "old.txt",
            ),
            (
                b"Policy ID: POL-NEW | Version 2.0\nApplicable Scope: Retail Banking\n"
                b"1. Access\nPrivileged accounts must be reviewed every 30 days.\n",
                "new.txt",
            ),
            (
                b"Policy ID: POL-INV\nApplicable Scope: Investment Banking\n"
                b"1. Access\nPrivileged accounts must be reviewed every 60 days.\n",
                "inv.txt",
            ),
        ]
    )
    assert res.metadata.num_requirements == 3
    comparisons = pipeline.compare_documents(res)
    assert not res.dependencies
    assert not any(d.relationship_type == DependencyRelationType.CONFLICTS_WITH for d in comparisons)
    assert any(d.relationship_type == DependencyRelationType.MODIFIES for d in comparisons)
    assert not any(vi.category == ValidationIssueCategory.VERSION_AMBIGUITY for vi in res.validation_issues)

    # Ambiguous precedence: two active policies with overlapping or missing applicable scope -> CONFLICTS_WITH
    res_ambig = pipeline.run_bytes_batch(
        [
            (
                b"Policy ID: POL-A1 | Version 1.0\nApplicable Scope: Enterprise Systems\n"
                b"1. Access\nPrivileged accounts must be reviewed every 30 days.\n",
                "a1.txt",
            ),
            (
                b"Policy ID: POL-A2 | Version 1.0\n"
                b"1. Access\nPrivileged accounts must be reviewed every 60 days.\n",
                "a2.txt",
            ),
        ]
    )
    before = res_ambig.model_dump()
    assert any(d.relationship_type == DependencyRelationType.CONFLICTS_WITH
               for d in pipeline.compare_documents(res_ambig))
    assert res_ambig.model_dump() == before


def test_evaluator_reports_duplicate_and_dependency_accuracy():
    """Defect 8 regression: ExtractionBenchmarkEvaluator computes duplicate, dependency, provenance & review metrics."""
    report = run_annotated_benchmark_evaluation()
    assert report.duplicate_identification_accuracy == 1.0
    assert report.dependency_identification_accuracy == 1.0
    assert report.provenance_accuracy == 1.0
    assert report.false_merge_rate == 0.0
    assert report.false_split_rate == 0.0
    assert report.review_detection_precision == 1.0
    assert report.review_detection_recall == 1.0


def test_exact_cell_level_table_provenance(pipeline: ControlExtractionPipeline):
    """Verify table-derived attributes trace directly to exact table_id, row_index, col_index, header, and cell value."""
    md = (
        b"# 1. Controls\n"
        b"| Control | Responsible Role | Frequency | Retention |\n"
        b"| --- | --- | --- | --- |\n"
        b"| Database Backup | DBA | Daily | 90 days |\n"
    )
    res = pipeline.run_bytes(md, "cells.md")
    assert res.metadata.num_requirements == 1
    req = res.requirements[0]
    assert len(req.source_fragments) == 1  # no duplicated source fragments

    actor_prov = req.attribute_provenance["actor"]
    assert len(actor_prov) == 1
    assert actor_prov[0].table_id == "tbl-1"
    assert actor_prov[0].row_index == 1
    assert actor_prov[0].col_index == 1
    assert actor_prov[0].column_header == "Responsible Role"
    assert actor_prov[0].text == "DBA"
    assert actor_prov[0].extraction_method == "table_header_mapping"

    freq_prov = req.attribute_provenance["frequency"]
    assert len(freq_prov) == 1
    assert freq_prov[0].col_index == 2
    assert freq_prov[0].column_header == "Frequency"
    assert freq_prov[0].text == "Daily"

    ret_prov = req.attribute_provenance["retention_period"]
    assert len(ret_prov) == 1
    assert ret_prov[0].col_index == 3
    assert ret_prov[0].column_header == "Retention"
    assert ret_prov[0].text == "90 days"


def test_external_evaluation_workflow_all_formats_and_cli(tmp_path: Path, monkeypatch):
    """Verify reusable external evaluation across PDF, DOCX, TXT, Markdown, multi-doc batches, and CLI --evaluate."""
    import cli

    # 1. PDF file
    pdf_p = tmp_path / "policy_a.pdf"
    pdf_doc = pymupdf.open()
    pg = pdf_doc.new_page()
    pg.insert_text((72, 72), "1. Access Control\n", fontsize=14)
    pg.insert_text((72, 100), "Administrators must enable MFA for all accounts.", fontsize=11)
    pdf_doc.save(str(pdf_p))
    pdf_doc.close()

    # 2. DOCX file with role + TXT file with schedule (cross-doc batch)
    docx_p = tmp_path / "roles.docx"
    d = docx.Document()
    d.add_heading("1. Responsibilities", level=1)
    d.add_paragraph("The Database Administrator is responsible for maintaining database backups.")
    d.save(str(docx_p))

    txt_p = tmp_path / "schedule.txt"
    txt_p.write_text(
        "Policy ID: STD-BK | Version 1.0\n"
        "1. Backup Standard\n"
        "Full database backups must be performed every 24 hours.\n",
        encoding="utf-8",
    )

    manifest_p = tmp_path / "manifest.json"
    manifest = {
        "dataset_type": "external_annotated",
        "cases": [
            {
                "case_id": "EXT-PDF-01",
                "split": "dev",
                "category": "single_section",
                "document_paths": ["policy_a.pdf"],
                "expected_requirements": [
                    {
                        "expected_id": "R1",
                        "category": "single_section",
                        "expected_text": "Administrators must enable MFA for all accounts.",
                        "anchor_substring": "enable MFA",
                        "expected_attributes": {"actor": "Administrators", "modality": "must"},
                        "expected_source_substrings": ["Administrators must enable MFA for all accounts."],
                        "expected_provenance": [{"attribute": "actor", "document_name": "policy_a.pdf", "page": 1}],
                        "expected_review_required": False,
                    }
                ],
            },
            {
                "case_id": "EXT-CROSS-02",
                "split": "test",
                "category": "cross_document",
                "document_paths": ["roles.docx", "schedule.txt"],
                "expected_requirements": [
                    {
                        "expected_id": "R2",
                        "category": "cross_document",
                        "expected_text": "Full database backups must be performed every 24 hours.",
                        "anchor_substring": "Full database backups",
                        "expected_attributes": {"frequency": "every 24 hours"},
                        "expected_source_substrings": [
                            "Full database backups must be performed every 24 hours.",
                        ],
                    },
                    {
                        "expected_id": "R3",
                        "category": "cross_document",
                        "expected_text": "The Database Administrator is responsible for maintaining database backups.",
                        "anchor_substring": "responsible for maintaining",
                        "expected_attributes": {"actor": "Database Administrator"},
                        "expected_source_substrings": [
                            "The Database Administrator is responsible for maintaining database backups.",
                        ],
                    }
                ],
            },
        ],
    }
    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Full run
    report = run_external_evaluation(manifest_p)
    assert report.dataset_type == "external_annotated"
    assert report.cases_evaluated == 2
    assert report.requirement_f1 == 1.0
    assert report.exact_reconstruction_accuracy == 1.0
    assert report.provenance_accuracy == 1.0
    assert set(report.by_split.keys()) == {"dev", "test"}

    # Split filter + CLI --evaluate
    eval_out = tmp_path / "eval_out.json"
    monkeypatch.setattr(sys, "argv", ["cli.py", "--evaluate", str(manifest_p), "--split", "test", "-o", str(eval_out)])
    assert cli.main() == 0
    cli_report = json.loads(eval_out.read_text(encoding="utf-8"))
    assert cli_report["cases_evaluated"] == 1
    assert list(cli_report["by_split"].keys()) == ["test"]

    # Verify checked-in dev template manifest runs cleanly
    dev_template = Path("datasets/dev/manifest_template.json")
    dev_report = run_external_evaluation(dev_template, split="dev")
    assert dev_report.cases_evaluated == 1
    assert dev_report.provenance_accuracy == 1.0
