from __future__ import annotations

import io
import docx
import pymupdf

from src.associator import AssociationCandidate
from src.models import (
    AttributeType,
    DocumentStatus,
    FragmentRelationType,
    ModalityType,
    RequirementFragment,
)
from src.parser import DocumentParser
from src.pipeline import ControlExtractionPipeline
from src.policy_metadata import PolicyMetadataExtractor
from src.reconstructor import RequirementReconstructor


def _make_pdf_bytes(pages_lines: list[list[str]]) -> bytes:
    pdf = pymupdf.open()
    for lines in pages_lines:
        page = pdf.new_page()
        y = 50
        for ln in lines:
            page.insert_text((50, y), ln, fontsize=10)
            y += 16
    data = pdf.tobytes()
    pdf.close()
    return data


def test_example1_metadata_table_excluded_and_fields_mapped():
    doc = docx.Document()
    tbl = doc.add_table(rows=6, cols=2)
    tbl.style = "Table Grid"
    rows = [
        ("Field", "Value"),
        ("Document type / family", "Internal Control Standard / Payment Monitoring"),
        ("Owner", "Financial Crime and Transaction Monitoring"),
        ("Version / status", "1.0 / Active"),
        ("Effective date", "01-Jan-2026"),
        ("Applicable scope", "WIRE, ACH, and CHECK transactions"),
    ]
    for i, (k, v) in enumerate(rows):
        tbl.cell(i, 0).text = k
        tbl.cell(i, 1).text = v
    buf = io.BytesIO()
    doc.save(buf)
    raw = buf.getvalue()

    res = ControlExtractionPipeline().run_bytes(raw, "FIN-TXN-META.docx")
    assert len(res.requirements) == 0

    meta_text = "\n".join(f"{k}: {v}" for k, v in rows[1:])
    meta = PolicyMetadataExtractor().extract_from_bytes(meta_text.encode("utf-8"), "FIN-TXN-META.txt")
    assert meta.version == "1.0"
    assert meta.document_status == DocumentStatus.ACTIVE
    assert meta.department == "Financial Crime and Transaction Monitoring"
    assert meta.effective_date == "01-Jan-2026"
    assert meta.applicable_scope == "WIRE, ACH, and CHECK transactions"
    assert meta.policy_type == "Internal Control Standard"
    assert meta.policy_category == "Payment Monitoring"


def test_example2_actual_obligation_extraction():
    txt = (
        "1. Transaction Review\n"
        "Each review-eligible transaction must be reviewed by a Transaction Monitoring Analyst "
        "no later than two business days after transaction_date.\n"
    )
    res = ControlExtractionPipeline().run_bytes(txt.encode("utf-8"), "txn_review.txt")
    assert len(res.requirements) == 1
    r = res.requirements[0]
    assert r.modality == ModalityType.MANDATORY
    assert r.actor == "Transaction Monitoring Analyst"
    assert "review" in (r.action or "").lower()
    assert "two business days" in (r.deadline or "").lower()


def test_example3_deadline_reference_resolved_and_real_conflict_preserved():
    a = RequirementFragment(
        fragment_id="F-1", document_id="doc-1", document_name="doc.txt",
        text="Review must be completed within two business days.",
        page=1, section_id="sec-1", section_number="1", block_id="b1", order_index=1,
        primary_attribute=AttributeType.ACTION, is_anchor=True, fragment_kind="obligation",
        attributes={"modality": "must", "action": "completed", "object": "Review", "deadline": "within two business days"},
    )
    supp_ref = RequirementFragment(
        fragment_id="F-2", document_id="doc-1", document_name="doc.txt",
        text="Every eligible transaction must have a qualifying review within the deadline.",
        page=1, section_id="sec-1", section_number="1", block_id="b2", order_index=2,
        primary_attribute=AttributeType.DEADLINE, is_anchor=False, fragment_kind="qualifier",
        attributes={"deadline": "within the deadline"},
    )
    rec = RequirementReconstructor()
    reqs = rec.reconstruct(
        [a, supp_ref],
        {"F-1": [AssociationCandidate(anchor_id="F-1", fragment_id="F-2", score=0.8, reasons=["same section"], attrs=["deadline"])]},
        document_name="doc.txt",
    )
    assert len(reqs) == 1
    assert reqs[0].deadline == "within two business days"
    assert not any("Conflicting deadline" in rr for rr in reqs[0].review_reasons)

    # Genuine conflict must still be flagged
    supp_conflict = RequirementFragment(
        fragment_id="F-3", document_id="doc-1", document_name="doc.txt",
        text="Review must be completed within five business days.",
        page=1, section_id="sec-1", section_number="1", block_id="b3", order_index=3,
        primary_attribute=AttributeType.DEADLINE, is_anchor=False, fragment_kind="qualifier",
        attributes={"deadline": "within five business days"},
    )
    reqs2 = rec.reconstruct(
        [a, supp_conflict],
        {"F-1": [AssociationCandidate(anchor_id="F-1", fragment_id="F-3", score=0.8, reasons=["same section"], attrs=["deadline"])]},
        document_name="doc.txt",
    )
    assert reqs2[0].review_required is True
    assert any("Conflicting deadline" in rr for rr in reqs2[0].review_reasons)


def test_example4_and_5_duplicate_consolidation_vs_distinct_obligations():
    f_dup_a = RequirementFragment(
        fragment_id="F-1", document_id="doc-1", document_name="doc.txt",
        text="The review log must record transaction_id, reviewer and timestamp.",
        page=1, section_id="sec-1", section_number="1", block_id="b1", order_index=1,
        primary_attribute=AttributeType.ACTION, is_anchor=True, fragment_kind="obligation",
        attributes={"modality": "must", "action": "record", "object": "transaction_id, reviewer and timestamp", "scope": "review log"},
    )
    f_dup_b = RequirementFragment(
        fragment_id="F-2", document_id="doc-1", document_name="doc.txt",
        text="The review log must record transaction_id, reviewer and timestamp.",
        page=1, section_id="sec-1", section_number="1", block_id="b2", order_index=2,
        table_id="tbl-1", row_index=1,
        primary_attribute=AttributeType.ACTION, is_anchor=True, fragment_kind="obligation",
        attributes={"modality": "must", "action": "record", "object": "transaction_id, reviewer and timestamp", "scope": "review log"},
    )
    f_other = RequirementFragment(
        fragment_id="F-3", document_id="doc-1", document_name="doc.txt",
        text="Transactions must be reviewed within two business days.",
        page=2, section_id="sec-2", section_number="2", block_id="b3", order_index=3,
        primary_attribute=AttributeType.ACTION, is_anchor=True, fragment_kind="obligation",
        attributes={"modality": "must", "action": "reviewed", "object": "Transactions", "deadline": "within two business days"},
    )
    rec = RequirementReconstructor()
    reqs = rec.reconstruct([f_dup_a, f_dup_b, f_other], {}, document_name="doc.txt")
    # F-1 and F-2 merged into 1 canonical requirement; F-3 remains separate -> 2 total
    assert len(reqs) == 2
    canon = next(r for r in reqs if "record" in (r.action or ""))
    assert {sf.fragment_id for sf in canon.source_fragments} == {"F-1", "F-2"}


def test_issue_e_pdf_all_pages_processed_and_empty_page_reported():
    # Two populated pages
    pdf_2p = _make_pdf_bytes([
        ["1. Authorization", "High-value transactions must be approved by a Senior Manager."],
        ["2. Logging", "The approval log must record approver_id and timestamp."],
    ])
    res_2p = ControlExtractionPipeline().run_bytes(pdf_2p, "two_pages.pdf")
    assert res_2p.metadata.num_pages == 2
    assert len(res_2p.requirements) >= 1
    assert any("Senior Manager" in r.requirement_text or "approv" in r.requirement_text.lower() for r in res_2p.requirements)
    assert any("approval log" in r.requirement_text.lower() for r in res_2p.requirements)

    # Page 2 empty -> explicitly accounted in pages_processed and empty_pages
    pdf_empty_p2 = _make_pdf_bytes([
        ["1. Authorization", "High-value transactions must be approved by a Senior Manager."],
        [],
    ])
    parsed = DocumentParser().parse_bytes(pdf_empty_p2, "empty_p2.pdf")
    assert parsed.num_pages == 2
    assert parsed.metadata["pages_processed"] == [1, 2]
    assert parsed.metadata["empty_pages"] == [2]
    res_empty = ControlExtractionPipeline().run_bytes(pdf_empty_p2, "empty_p2.pdf")
    assert res_empty.metadata.completeness.pages_total == 2
    assert res_empty.metadata.completeness.pages_processed == 2
    assert any("empty page" in i.lower() for i in res_empty.metadata.completeness.issues)
