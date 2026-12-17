from __future__ import annotations

import email
from email.message import EmailMessage
from pathlib import Path

import docx
import pymupdf
import pytest
from PIL import Image, ImageDraw

from src.file_connector import FileEvidenceConnector, FileEvidenceRegistry, UnifiedEvidenceSourceRegistry

SAMPLE_BUNDLE = Path("ai_controls_unstructured_sample_evidence")


def test_sample_evidence_bundle_discovery_and_extraction():
    if not SAMPLE_BUNDLE.exists():
        pytest.skip("Sample evidence bundle not present.")

    reg = FileEvidenceRegistry()
    s_arch = reg.register_source("archival", SAMPLE_BUNDLE / "data_archival", domain="data_archival")
    s_vuln = reg.register_source("vuln", SAMPLE_BUNDLE / "vulnerability_management", domain="vulnerability_management")

    # The bundle ships 7 files per domain; locally generated extras (e.g. DA-08 from
    # bench/add_sample_records.py) must be discovered and parsed too.
    n_arch = sum(1 for p in (SAMPLE_BUNDLE / "data_archival").iterdir() if p.is_file())
    n_vuln = sum(1 for p in (SAMPLE_BUNDLE / "vulnerability_management").iterdir() if p.is_file())
    assert n_arch >= 7 and n_vuln >= 7
    assert s_arch.total_files_discovered == n_arch
    assert s_vuln.total_files_discovered == n_vuln
    assert s_arch.parsed_count == n_arch
    assert s_vuln.parsed_count == n_vuln
    assert s_arch.failed_count == 0
    assert s_vuln.failed_count == 0

    all_docs = reg.list_documents()
    assert len(all_docs) == n_arch + n_vuln
    for meta in all_docs:
        assert meta.content_hash
        doc = reg.get_document(meta.document_id)
        assert doc is not None
        assert len(doc.content_units) >= 1
        for u in doc.content_units:
            assert u.document_id == meta.document_id
            assert u.content_hash == meta.content_hash


def test_format_specific_extraction_and_provenance(tmp_path: Path):
    # 1. PDF
    pdf_p = tmp_path / "sample.pdf"
    pdoc = pymupdf.open()
    pg1 = pdoc.new_page()
    pg1.insert_text((72, 72), "Page 1 evidence text.")
    pg2 = pdoc.new_page()
    pg2.insert_text((72, 72), "Page 2 evidence text.")
    pdoc.save(str(pdf_p))
    pdoc.close()

    # 2. DOCX
    docx_p = tmp_path / "sample.docx"
    ddoc = docx.Document()
    ddoc.add_heading("1. Approval", level=1)
    ddoc.add_paragraph("Approved by CISO.")
    tbl = ddoc.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "ID"
    tbl.cell(0, 1).text = "Status"
    tbl.cell(1, 0).text = "V-1"
    tbl.cell(1, 1).text = "Closed"
    ddoc.save(str(docx_p))

    # 3. TXT & MD
    (tmp_path / "notes.txt").write_text("Line one\nLine two\n", encoding="utf-8")
    (tmp_path / "readme.md").write_text("# Header\nBody line\n", encoding="utf-8")

    # 4. EML with reply boundary
    msg = EmailMessage()
    msg["From"] = "alice@bank.local"
    msg["To"] = "bob@bank.local"
    msg["Subject"] = "Exception Request"
    msg["Message-ID"] = "<msg-123@bank.local>"
    msg.set_content("Please review.\n\nOn Mon, Jan 1, 2026 bob@bank.local wrote:\n> Initial request.")
    (tmp_path / "thread.eml").write_bytes(msg.as_bytes())

    # 5. LOG
    (tmp_path / "app.log").write_text(
        "2026-12-01T10:00:00Z action=archive status=ok\n2026-12-01T10:01:00Z action=verify status=ok\n",
        encoding="utf-8",
    )

    # 6. PNG image
    img = Image.new("RGB", (300, 80), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((10, 25), "APPROVED 2026", fill="black")
    img.save(tmp_path / "stamp.png")

    # 7. Duplicate + Unsupported + Malformed
    (tmp_path / "notes_copy.txt").write_text("Line one\nLine two\n", encoding="utf-8")
    (tmp_path / "unknown.bin").write_bytes(b"\x00\x01\x02")
    (tmp_path / "corrupt.pdf").write_bytes(b"not a valid pdf")

    reg = FileEvidenceRegistry()
    summary = reg.register_source("tmp", tmp_path, domain="test_domain")

    assert summary.total_files_discovered == 10
    assert summary.unsupported_count == 1
    assert summary.failed_count == 1
    assert summary.duplicate_count == 1
    assert summary.parsed_count == 8  # malformed corrupt.pdf did not stop others

    # Verify PDF pages
    pdf_doc = next(reg.get_document(m.document_id) for m in reg.list_documents(file_type="pdf") if m.document_name == "sample.pdf")
    assert {u.page_number for u in pdf_doc.content_units} == {1, 2}

    # Verify DOCX paragraph & table cells
    docx_doc = next(reg.get_document(m.document_id) for m in reg.list_documents(file_type="docx"))
    assert any(u.content_type == "table_cell" and u.row_index == 2 and u.cell_index == 2 for u in docx_doc.content_units)

    # Verify EML headers & reply boundary
    eml_doc = next(reg.get_document(m.document_id) for m in reg.list_documents(file_type="eml"))
    assert eml_doc.email_headers["message_id"] == "<msg-123@bank.local>"
    assert len(eml_doc.content_units) == 2
    assert eml_doc.content_units[1].content_type == "email_reply_or_forward"

    # Verify LOG line numbers & kv fields
    log_doc = next(reg.get_document(m.document_id) for m in reg.list_documents(file_type="log"))
    assert [u.line_number for u in log_doc.content_units] == [1, 2]
    assert log_doc.content_units[0].metadata["kv_fields"]["action"] == "archive"

    # Verify PNG OCR marked
    png_doc = next(reg.get_document(m.document_id) for m in reg.list_documents(file_type="png"))
    assert any("OCR" in w for w in png_doc.metadata.warnings)


def test_oversized_file_skipped_and_unified_registry(tmp_path: Path):
    big = tmp_path / "big.txt"
    big.write_text("x" * 200, encoding="utf-8")
    conn = FileEvidenceConnector("s1", tmp_path, max_file_size_bytes=50)
    summ, docs = conn.discover_and_extract()
    assert summ.skipped_count == 1
    assert docs[0].metadata.parse_status == "skipped"

    unified = UnifiedEvidenceSourceRegistry()
    assert unified.structured.inspect_all()["bank_core"].connected is True
    assert unified.unstructured.list_sources() == []
