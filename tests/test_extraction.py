from __future__ import annotations

import io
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

def test_archival_clause_boundaries(pipeline, tmp_path):
    path = tmp_path / "archival.txt"
    mixed = "Database administrators may perform archival operations but must not independently approve the disposal of records."
    path.write_text(
        "1. Archival Controls\n"
        "For high-volume transaction databases, application owners may initiate additional monthly assessments where storage capacity or operational requirements justify more frequent reviews.\n"
        "The affected package must not be approved for final archival completion until the integrity issue has been investigated and resolved.\n"
        "The archival eligibility assessment must be performed at least once every calendar quarter.\n"
        + mixed, encoding="utf-8")
    reqs = pipeline.run_file(path).requirements
    assert len(reqs) == 5
    scoped, approval, assessment, permit, prohibit = reqs
    assert scoped.actor == "application owners"
    assert "For high-volume transaction databases" in scoped.condition
    assert scoped.frequency == "monthly"
    assert any(c.endswith("investigated and resolved") for c in approval.conditions)
    assert assessment.frequency == "at least once every calendar quarter"
    assert permit.actor == prohibit.actor == "Database administrators"
    assert (permit.modality.value, prohibit.modality.value) == ("may", "must_not")
    assert prohibit.action == "approve"
    assert prohibit.original_requirement_text == permit.original_requirement_text == mixed
    assert prohibit.requirement_text != permit.requirement_text
    assert "must not independently approve" in prohibit.requirement_text


@pytest.mark.parametrize("layout", ["txt", "flat", "pdf", "docx"])
def test_orion_controls(pipeline, layout):
    text = (Path(__file__).parent / "fixtures" / "orion.txt").read_text(encoding="utf8")
    name = "orion.txt"
    data = text.encode()
    if layout == "flat":
        data = " ".join(text.split()).encode()
    elif layout == "pdf":
        with pymupdf.open() as doc:
            doc.new_page().insert_text((30, 30), text, fontsize=10)
            data, name = doc.tobytes(), "orion.pdf"
    elif layout == "docx":
        doc = docx.Document()
        doc.add_paragraph(text)
        stream = io.BytesIO()
        doc.save(stream)
        data, name = stream.getvalue(), "orion.docx"

    reqs = pipeline.run_bytes(data, name).requirements
    assert len(reqs) == 5, [r.requirement_text for r in reqs]
    mandate, archive, freeze, hold, deletion = reqs
    assert mandate.actor == "financial institutions"
    assert mandate.object == "customer transaction histories"
    assert mandate.retention_period == "7 years"
    assert mandate.requirement_text.endswith("7 years.")
    assert archive.source_identifier == "AML-01"
    assert archive.object == "Financial transaction records"
    assert "transaction_date is older than 7 years" in archive.condition
    assert archive.retention_period is None
    assert freeze.source_identifier == "EXC-01"
    assert "investigation_status = 'ACTIVE'" in freeze.condition
    assert "archival and source deletion" in freeze.action
    assert hold.source_identifier == "EXC-02"
    assert hold.object == "account or record"
    assert "legal_hold = 1" in hold.condition
    assert "until investigation resolution" in hold.condition
    assert hold.retention_period == "indefinitely"
    assert deletion.object == "Source records"
    assert deletion.modality.value == "may"
    assert "100% cryptographic reconciliation" in deletion.condition
    assert deletion.approval_requirement == "dual-officer electronic signoff"
    for req in reqs:
        assert req.requirement_text == req.original_requirement_text
        assert req.original_requirement_text in " ".join(text.split())


def test_distributed_controls(pipeline):
    result = pipeline.run_file(Path(__file__).parent / "fixtures" / "distributed_controls.md")
    assert len(result.requirements) == 4
    by_object = {r.object.lower(): r for r in result.requirements}
    privileged = by_object["privileged account reviews"]
    vendor = by_object["vendor account reviews"]
    assert privileged.actor == "Access administrators"
    assert privileged.frequency == "every 90 days"
    assert len(privileged.exceptions) == 2
    assert "Emergency accounts" in privileged.requirement_text
    assert "Temporary accounts" in privileged.requirement_text
    assert len(privileged.attribute_provenance["exception"]) == 2
    assert len(privileged.source_fragments) == 5
    assert len(privileged.attribute_provenance["actor"]) == 2
    assert privileged.requirement_text.startswith(
        "Access administrators must perform privileged account reviews every 90 days."
    )
    assert [r.requirement_id for r in result.requirements] == [f"REQ-{i:03d}" for i in range(1, 5)]
    assert vendor.actor == "Vendor managers"
    assert vendor.frequency == "every 30 days"
    assert not vendor.exceptions
    backup = by_object["backup restoration"]
    assert len(backup.source_fragments) == 2
    assert backup.frequency == "monthly"
    assert backup.retention_period is None
    assert by_object["backup restoration test results"].retention_period == "2 years"


def test_archival_policy_pdf(pipeline):
    path = (Path(__file__).parents[1] / "control_documents" /
            "POL-DATA-017_Data_Archival_and_Retention_Control_Policy.pdf")
    result = pipeline.run_bytes(path.read_bytes(), path.name)
    rules = result.requirements

    def matching(phrase):
        return [r for r in rules if phrase in r.original_requirement_text]

    assert len({r.requirement_text for r in rules}) == len(rules)
    assert {r.action for r in matching("Data archival activities must")} == {"preserve", "maintain", "provide"}
    assert result.policy_metadata.document_id == "POL-DATA-017"
    assert result.policy_metadata.department == "Data Governance and Management"
    assert result.policy_metadata.applicable_scope.endswith("Data Governance Teams")
    assert matching("Evidence must be retained")[0].retention_start_point.endswith("archival or disposal activity")
    rows = [r for r in rules if r.source_fragments[0].table_id]
    assert len(rows) == 5
    assert all(r.source_fragments[0].section == "3" for r in rows)
    assert {r.object: (r.retention_period, r.retention_start_point) for r in rows} == {
        "Customer transaction records": ("5 years", "Transaction completion date"),
        "Account activity records": ("5 years", "Account closure date"),
        "Financial reporting records": ("7 years", "Financial year-end"),
        "Operational system logs": ("2 years", "Log generation date"),
        "Regulatory correspondence": ("7 years", "Date of correspondence closure"),
    }
    assert all(r.retention_start_point in r.requirement_text for r in rows)
    for row in rows:
        assert row.modality.value == "must"
        # The rows themselves are clean; the only review flag allowed is the actor that
        # the cross-section pass inferred from the Roles section (src/cross_section.py).
        assert all(reason.startswith("Actor '") and "inferred from section" in reason
                   for reason in row.review_reasons)
        lead, source = row.attribute_provenance["modality"]
        assert lead.text == "The following retention requirements apply:"
        assert lead.page == source.page == 1
        assert lead.section == source.section == "3"
        assert source.row_index == row.source_fragments[0].row_index
        assert source.table_id and source.text == row.original_requirement_text
        assert {lead.fragment_id, source.fragment_id} == {s.fragment_id for s in row.source_fragments}
        assert len(row.attribute_provenance["retention_period"]) == 1
    assert len({r.attribute_provenance["modality"][0].fragment_id for r in rows}) == 1
    assert matching("must periodically identify")[0].frequency == "periodically"
    assert matching("must periodically review")[0].frequency == "periodically"
    assert matching("This policy must be reviewed")[0].frequency == "at least annually"
    assert matching("must also be satisfied")[0].action == "satisfied"
    deletion, = matching("No record may")
    assert deletion.modality.value == "must_not"
    assert "before the required approvals" in deletion.condition
    assert {r.action for r in matching("The execution must be recorded")} == {"recorded"}
    assert matching("must be reassessed")[0].actor == "application owner"
    assert matching("overrides the normal archival disposal schedule")
    assert matching("does not remove the requirement")
    assert len(matching("must be maintained as evidence")[0].evidence_items) == 6
    duties = [r for r in rules if r.source_fragments[0].section == "11"]
    assert len({r.original_requirement_text for r in duties}) == 13
    assert {r.actor for r in duties} == {
        "Application Owner", "Database Administration Team", "Data Governance Team", "Legal Department"
    }
    assert len(matching("Any changes to the retention period")) == 1
    assert len(matching("Changes to regulatory requirements")) == 1


def test_table_lead_does_not_leak_to_next_table(pipeline):
    text = """# Retention
The following retention requirements apply:

| Category | Minimum retention period | Retention start point |
| --- | --- | --- |
| Logs | 2 years | Creation |

For illustration only:

| Category | Minimum retention period | Retention start point |
| --- | --- | --- |
| Messages | 3 years | Delivery |
"""
    result = pipeline.run_bytes(text.encode(), "schedules.md")
    first, second = result.requirements
    assert first.modality.value == "must"
    assert second.modality.value == "unknown"
    assert len(second.source_fragments) == 1
