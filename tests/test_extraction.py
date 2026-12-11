from __future__ import annotations

import json
from pathlib import Path

import docx
import pymupdf
import pytest

from src.pipeline import ControlExtractionPipeline


@pytest.fixture(scope="module")
def pipeline() -> ControlExtractionPipeline:
    return ControlExtractionPipeline()


def test_simple_explicit_txt(pipeline: ControlExtractionPipeline, tmp_path: Path):
    p = tmp_path / "simple.txt"
    p.write_text(
        "1. Password Policy\n"
        "All user accounts must enforce multi-factor authentication.\n"
        "The IT Security Team is responsible for monitoring failed login attempts daily.\n",
        encoding="utf-8",
    )
    res = pipeline.run_file(p)
    assert res.metadata.num_sections >= 1
    assert res.metadata.num_requirements == 2
    assert res.requirements[0].action is not None
    # Valid JSON serialization
    parsed = json.loads(res.model_dump_json())
    assert parsed["metadata"]["document_name"] == "simple.txt"


def test_cross_section_access_review_and_emergency_exception(
    pipeline: ControlExtractionPipeline, tmp_path: Path
):
    p = tmp_path / "access_reviews.md"
    p.write_text(
        "# 1. Purpose\n"
        "This standard defines access review controls.\n\n"
        "# 2. Privileged Database Accounts\n"
        "Privileged database accounts must undergo access reviews.\n\n"
        "# 5. Review Frequency\n"
        "These reviews must be performed every 90 days.\n\n"
        "# 8. Emergency Access\n"
        "Emergency service accounts are excluded from the normal review cycle.\n"
        "Following emergency access, a review must be performed.\n",
        encoding="utf-8",
    )
    res = pipeline.run_file(p)

    # Should reconstruct distinct requirements:
    # 1) Privileged database accounts access review (every 90 days)
    # 2) Emergency service accounts review (following emergency access, NOT every 90 days)
    reqs = res.requirements
    assert len(reqs) >= 2

    priv_reqs = [r for r in reqs if "privileged" in r.requirement_text.lower()]
    emerg_reqs = [r for r in reqs if "emergency" in r.requirement_text.lower()]

    assert len(priv_reqs) == 1
    assert len(emerg_reqs) >= 1

    # Emergency review must NOT have "every 90 days" attached
    for er in emerg_reqs:
        assert er.frequency is None or "90 days" not in er.frequency.lower()


def test_multiple_independent_controls_not_merged(
    pipeline: ControlExtractionPipeline, tmp_path: Path
):
    p = tmp_path / "multi_controls.txt"
    p.write_text(
        "1. Encryption\n"
        "Customer data at rest must be encrypted using AES-256.\n\n"
        "2. Backups\n"
        "Production databases must be backed up daily.\n\n"
        "3. Patching\n"
        "Critical security patches must be applied within 14 days.\n",
        encoding="utf-8",
    )
    res = pipeline.run_file(p)
    assert res.metadata.num_requirements == 3
    texts = [r.requirement_text.lower() for r in res.requirements]
    assert any("aes-256" in t for t in texts)
    assert any("backed up" in t for t in texts)
    assert any("14 days" in t for t in texts)


def test_tables_and_lists_markdown_and_docx(
    pipeline: ControlExtractionPipeline, tmp_path: Path
):
    # Markdown with table and list
    md_path = tmp_path / "tables_lists.md"
    md_path.write_text(
        "# 1. Control Matrix\n"
        "| Control | Requirement | Frequency |\n"
        "| --- | --- | --- |\n"
        "| AC-1 | Firewall rules must be reviewed by Network Team. | Quarterly |\n\n"
        "- All changes must be approved by the Change Advisory Board.\n",
        encoding="utf-8",
    )
    md_res = pipeline.run_file(md_path)
    assert md_res.metadata.num_requirements >= 2
    table_requirement = next(r for r in md_res.requirements if r.source_identifier == "AC-1")
    assert table_requirement.requirement_text == "Firewall rules must be reviewed by Network Team."
    assert table_requirement.action_lemma == "review"

    # DOCX with heading, paragraph, and table
    docx_path = tmp_path / "policy.docx"
    d = docx.Document()
    d.add_heading("1. Vendor Risk Management", level=1)
    d.add_paragraph("Third-party vendors must undergo security assessments annually.")
    tbl = d.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Tier"
    tbl.cell(0, 1).text = "Requirement"
    tbl.cell(1, 0).text = "Tier 1"
    tbl.cell(1, 1).text = "SOC 2 Type II report must be collected before onboarding."
    d.save(str(docx_path))

    docx_res = pipeline.run_file(docx_path)
    assert docx_res.metadata.file_type == "docx"
    assert docx_res.metadata.num_sections >= 1
    assert docx_res.metadata.num_requirements >= 2


def test_ambiguous_or_incomplete_flagged_for_review(
    pipeline: ControlExtractionPipeline, tmp_path: Path
):
    p = tmp_path / "ambiguous.txt"
    p.write_text(
        "1. General\n"
        "It must be reviewed.\n",
        encoding="utf-8",
    )
    res = pipeline.run_file(p)
    assert res.metadata.num_requirements == 1
    req = res.requirements[0]
    assert req.actor is None
    assert req.frequency is None
    assert req.review_required is True
    assert len(req.review_reasons) >= 1


def test_pdf_extraction_preserves_pages_and_sections(
    pipeline: ControlExtractionPipeline, tmp_path: Path
):
    pdf_path = tmp_path / "control_std.pdf"
    doc = pymupdf.open()
    page1 = doc.new_page()
    page1.insert_text((72, 72), "1. Access Control\n", fontsize=14)
    page1.insert_text((72, 100), "All production servers must log authentication events.", fontsize=11)

    page2 = doc.new_page()
    page2.insert_text((72, 72), "2. Log Retention\n", fontsize=14)
    page2.insert_text((72, 100), "Audit logs must be retained for at least 365 days.", fontsize=11)
    doc.save(str(pdf_path))
    doc.close()

    res = pipeline.run_file(pdf_path)
    assert res.metadata.file_type == "pdf"
    assert res.metadata.num_pages == 2
    assert res.metadata.num_requirements == 2
    pages = {src.page for r in res.requirements for src in r.source_fragments}
    assert 1 in pages and 2 in pages


def test_unsupported_file_type_raises(pipeline: ControlExtractionPipeline, tmp_path: Path):
    p = tmp_path / "bad.xyz"
    p.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported file type"):
        pipeline.run_file(p)
