from __future__ import annotations

import email
import hashlib
import io
import re
from datetime import datetime, timezone
from email import policy as email_policy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import docx
import pymupdf
from pydantic import BaseModel, Field

from .db_connector import (
    BankDatabaseRegistry,
    BaseEvidenceConnector,
    DatabaseConnectionStatus,
)

SUPPORTED_FILE_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".eml", ".log", ".png", ".jpg", ".jpeg"}
MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB safety limit

LOG_TS_RE = re.compile(
    r"(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?|\w{3}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2})"
)
LOG_KV_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)=([^\s]+)")
EMAIL_BOUNDARY_RE = re.compile(
    r"^(?:On\s+.+?wrote:|-----Original Message-----|From:\s+.+?\n(?:Sent|Date):)",
    re.IGNORECASE | re.MULTILINE,
)


class ExtractedContentUnit(BaseModel):
    document_id: str
    document_name: str
    source_path: str
    file_type: str
    content_unit_id: str
    content_type: str
    extracted_text: str
    page_number: Optional[int] = None
    section: Optional[str] = None
    paragraph_index: Optional[int] = None
    table_index: Optional[int] = None
    row_index: Optional[int] = None
    cell_index: Optional[int] = None
    line_number: Optional[int] = None
    email_message_id: Optional[str] = None
    email_sender: Optional[str] = None
    email_date: Optional[str] = None
    extraction_method: str = "direct_parse"
    extraction_confidence: Optional[float] = None
    content_hash: str
    bbox: Optional[List[int]] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DocumentMetadata(BaseModel):
    document_id: str
    document_name: str
    source_path: str
    file_type: str
    domain: Optional[str] = None
    size_bytes: int = 0
    modified_at: str
    content_hash: str = ""
    is_duplicate: bool = False
    duplicate_of: Optional[str] = None
    parse_status: str = "parsed"  # parsed, partial, failed, skipped, unsupported
    error: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)


class ExtractedDocument(BaseModel):
    metadata: DocumentMetadata
    content_units: List[ExtractedContentUnit] = Field(default_factory=list)
    full_text: str = ""
    email_headers: Optional[Dict[str, Any]] = None


class FileSourceSummary(BaseModel):
    source_id: str
    source_name: str
    root_path: str
    domain: str
    total_files_discovered: int = 0
    parsed_count: int = 0
    failed_count: int = 0
    unsupported_count: int = 0
    skipped_count: int = 0
    duplicate_count: int = 0
    errors: List[str] = Field(default_factory=list)


class BaseFileEvidenceConnector(BaseEvidenceConnector):
    """Extensible base class for read-only unstructured evidence connectors."""

    def inspect(self) -> DatabaseConnectionStatus:
        return DatabaseConnectionStatus(
            db_name=getattr(self, "source_name", "file_source"),
            db_path=str(getattr(self, "root_path", "")),
            connected=Path(getattr(self, "root_path", "")).exists(),
            read_only=True,
        )


class FileEvidenceConnector(BaseFileEvidenceConnector):
    """Read-only connector for local directories or individual unstructured evidence files."""

    def __init__(
        self,
        source_id: str,
        root_path: str | Path,
        domain: Optional[str] = None,
        max_file_size_bytes: int = MAX_FILE_SIZE_BYTES,
    ) -> None:
        self.source_id = source_id
        self.root_path = Path(root_path).resolve()
        self.source_name = self.root_path.name
        self.domain = domain or self.root_path.name
        self.max_file_size_bytes = max_file_size_bytes

    def discover_and_extract(self) -> Tuple[FileSourceSummary, List[ExtractedDocument]]:
        if not self.root_path.exists():
            raise FileNotFoundError(f"Source path does not exist: {self.root_path}")

        files = (
            [self.root_path]
            if self.root_path.is_file()
            else sorted(p for p in self.root_path.rglob("*") if p.is_file())
        )

        docs: List[ExtractedDocument] = []
        seen_hashes: Dict[str, str] = {}
        errors: List[str] = []
        parsed_cnt = failed_cnt = unsup_cnt = skip_cnt = dup_cnt = 0

        for fpath in files:
            # Security: prevent symlink escape / path traversal outside registered root
            try:
                resolved = fpath.resolve()
                if not resolved.is_relative_to(self.root_path):
                    skip_cnt += 1
                    errors.append(f"Skipped symlink outside root: {fpath}")
                    continue
            except Exception as e:
                skip_cnt += 1
                errors.append(f"Path validation failed for {fpath}: {e}")
                continue

            doc = self._process_single_file(resolved, seen_hashes)
            docs.append(doc)
            st = doc.metadata.parse_status
            if st in ("parsed", "partial"):
                parsed_cnt += 1
            elif st == "failed":
                failed_cnt += 1
                if doc.metadata.error:
                    errors.append(f"{doc.metadata.document_name}: {doc.metadata.error}")
            elif st == "unsupported":
                unsup_cnt += 1
            elif st == "skipped":
                skip_cnt += 1
            if doc.metadata.is_duplicate:
                dup_cnt += 1

        summary = FileSourceSummary(
            source_id=self.source_id,
            source_name=self.source_name,
            root_path=str(self.root_path),
            domain=self.domain,
            total_files_discovered=len(docs),
            parsed_count=parsed_cnt,
            failed_count=failed_cnt,
            unsupported_count=unsup_cnt,
            skipped_count=skip_cnt,
            duplicate_count=dup_cnt,
            errors=errors,
        )
        return summary, docs

    def _process_single_file(
        self,
        fpath: Path,
        seen_hashes: Dict[str, str],
    ) -> ExtractedDocument:
        stat = fpath.stat()
        mod_ts = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
        ext = fpath.suffix.lower()
        rel_id = hashlib.sha256(str(fpath).encode("utf-8")).hexdigest()[:12].upper()
        doc_id = f"EVD-{rel_id}"

        if stat.st_size > self.max_file_size_bytes:
            return ExtractedDocument(
                metadata=DocumentMetadata(
                    document_id=doc_id,
                    document_name=fpath.name,
                    source_path=str(fpath),
                    file_type=ext.lstrip(".") or "unknown",
                    domain=self.domain,
                    size_bytes=stat.st_size,
                    modified_at=mod_ts,
                    parse_status="skipped",
                    error=f"File exceeds size limit ({stat.st_size} > {self.max_file_size_bytes} bytes).",
                )
            )

        if ext not in SUPPORTED_FILE_EXTENSIONS:
            return ExtractedDocument(
                metadata=DocumentMetadata(
                    document_id=doc_id,
                    document_name=fpath.name,
                    source_path=str(fpath),
                    file_type=ext.lstrip(".") or "unknown",
                    domain=self.domain,
                    size_bytes=stat.st_size,
                    modified_at=mod_ts,
                    parse_status="unsupported",
                    error=f"Unsupported file format: {ext or 'none'}",
                )
            )

        try:
            raw_bytes = fpath.read_bytes()
            content_hash = hashlib.sha256(raw_bytes).hexdigest()
            is_dup = content_hash in seen_hashes
            dup_of = seen_hashes.get(content_hash)
            if not is_dup:
                seen_hashes[content_hash] = doc_id

            units, warnings, email_hdrs = self._extract_by_format(
                raw_bytes=raw_bytes,
                fpath=fpath,
                ext=ext,
                doc_id=doc_id,
                content_hash=content_hash,
            )
            full_text = "\n".join(u.extracted_text for u in units if u.extracted_text)
            status = "partial" if warnings and not units else "parsed"
            return ExtractedDocument(
                metadata=DocumentMetadata(
                    document_id=doc_id,
                    document_name=fpath.name,
                    source_path=str(fpath),
                    file_type=ext.lstrip("."),
                    domain=self.domain,
                    size_bytes=stat.st_size,
                    modified_at=mod_ts,
                    content_hash=content_hash,
                    is_duplicate=is_dup,
                    duplicate_of=dup_of,
                    parse_status=status,
                    warnings=warnings,
                ),
                content_units=units,
                full_text=full_text,
                email_headers=email_hdrs,
            )
        except Exception as e:
            return ExtractedDocument(
                metadata=DocumentMetadata(
                    document_id=doc_id,
                    document_name=fpath.name,
                    source_path=str(fpath),
                    file_type=ext.lstrip("."),
                    domain=self.domain,
                    size_bytes=stat.st_size,
                    modified_at=mod_ts,
                    parse_status="failed",
                    error=str(e),
                )
            )

    def _extract_by_format(
        self,
        raw_bytes: bytes,
        fpath: Path,
        ext: str,
        doc_id: str,
        content_hash: str,
    ) -> Tuple[List[ExtractedContentUnit], List[str], Optional[Dict[str, Any]]]:
        if ext == ".pdf":
            return self._extract_pdf(raw_bytes, fpath, doc_id, content_hash)
        if ext == ".docx":
            return self._extract_docx(raw_bytes, fpath, doc_id, content_hash)
        if ext in (".txt", ".md"):
            return self._extract_text_or_md(raw_bytes, fpath, ext.lstrip("."), doc_id, content_hash)
        if ext == ".eml":
            return self._extract_eml(raw_bytes, fpath, doc_id, content_hash)
        if ext == ".log":
            return self._extract_log(raw_bytes, fpath, doc_id, content_hash)
        if ext in (".png", ".jpg", ".jpeg"):
            return self._extract_image_ocr(raw_bytes, fpath, ext.lstrip("."), doc_id, content_hash)
        raise ValueError(f"Unsupported format: {ext}")

    # ------------------------------------------------------------------
    # Format-Specific Extractors
    # ------------------------------------------------------------------
    def _extract_pdf(
        self, raw_bytes: bytes, fpath: Path, doc_id: str, content_hash: str
    ) -> Tuple[List[ExtractedContentUnit], List[str], None]:
        doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
        units: List[ExtractedContentUnit] = []
        warnings: List[str] = []
        unit_idx = 0

        for page_i in range(len(doc)):
            page_num = page_i + 1
            page = doc[page_i]
            text = page.get_text("text").strip()
            method = "pymupdf"
            conf: Optional[float] = 1.0

            if len(text) < 20:
                ocr_txt, ocr_conf, ocr_warn = self._run_ocr_on_pixmap(page, page_num)
                if ocr_warn:
                    warnings.append(ocr_warn)
                if ocr_txt:
                    text = ocr_txt
                    method = "ocr"
                    conf = ocr_conf

            if text:
                unit_idx += 1
                units.append(
                    ExtractedContentUnit(
                        document_id=doc_id,
                        document_name=fpath.name,
                        source_path=str(fpath),
                        file_type="pdf",
                        content_unit_id=f"{doc_id}:u-{unit_idx}",
                        content_type="page_text",
                        extracted_text=text,
                        page_number=page_num,
                        extraction_method=method,
                        extraction_confidence=conf,
                        content_hash=content_hash,
                    )
                )

            try:
                tables = page.find_tables()
                for t_idx, tbl in enumerate(tables, start=1):
                    rows = tbl.extract() or []
                    for r_idx, row in enumerate(rows, start=1):
                        cells = [str(c or "").strip() for c in row]
                        if not any(cells):
                            continue
                        unit_idx += 1
                        units.append(
                            ExtractedContentUnit(
                                document_id=doc_id,
                                document_name=fpath.name,
                                source_path=str(fpath),
                                file_type="pdf",
                                content_unit_id=f"{doc_id}:u-{unit_idx}",
                                content_type="table_row",
                                extracted_text=" | ".join(cells),
                                page_number=page_num,
                                table_index=t_idx,
                                row_index=r_idx,
                                extraction_method="pymupdf_table",
                                extraction_confidence=1.0,
                                content_hash=content_hash,
                            )
                        )
            except Exception:
                pass

        doc.close()
        return units, warnings, None

    def _extract_docx(
        self, raw_bytes: bytes, fpath: Path, doc_id: str, content_hash: str
    ) -> Tuple[List[ExtractedContentUnit], List[str], None]:
        from docx.oxml.table import CT_Tbl
        from docx.oxml.text.paragraph import CT_P
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        doc = docx.Document(io.BytesIO(raw_bytes))
        units: List[ExtractedContentUnit] = []
        unit_idx = 0
        para_idx = 0
        tbl_idx = 0
        current_sec: Optional[str] = None

        for child in doc.element.body.iterchildren():
            if isinstance(child, CT_P):
                p = Paragraph(child, doc)
                txt = p.text.strip()
                if not txt:
                    continue
                para_idx += 1
                style = (p.style.name or "").lower() if p.style else ""
                if style.startswith("heading"):
                    current_sec = txt
                unit_idx += 1
                units.append(
                    ExtractedContentUnit(
                        document_id=doc_id,
                        document_name=fpath.name,
                        source_path=str(fpath),
                        file_type="docx",
                        content_unit_id=f"{doc_id}:u-{unit_idx}",
                        content_type="heading" if style.startswith("heading") else "paragraph",
                        extracted_text=txt,
                        section=current_sec,
                        paragraph_index=para_idx,
                        extraction_method="python_docx",
                        extraction_confidence=1.0,
                        content_hash=content_hash,
                    )
                )
            elif isinstance(child, CT_Tbl):
                tbl_idx += 1
                tbl = Table(child, doc)
                for r_idx, row in enumerate(tbl.rows, start=1):
                    for c_idx, cell in enumerate(row.cells, start=1):
                        val = re.sub(r"\s+", " ", cell.text).strip()
                        if not val:
                            continue
                        unit_idx += 1
                        units.append(
                            ExtractedContentUnit(
                                document_id=doc_id,
                                document_name=fpath.name,
                                source_path=str(fpath),
                                file_type="docx",
                                content_unit_id=f"{doc_id}:u-{unit_idx}",
                                content_type="table_cell",
                                extracted_text=val,
                                section=current_sec,
                                table_index=tbl_idx,
                                row_index=r_idx,
                                cell_index=c_idx,
                                extraction_method="python_docx",
                                extraction_confidence=1.0,
                                content_hash=content_hash,
                            )
                        )
        return units, [], None

    def _extract_text_or_md(
        self, raw_bytes: bytes, fpath: Path, file_type: str, doc_id: str, content_hash: str
    ) -> Tuple[List[ExtractedContentUnit], List[str], None]:
        text = raw_bytes.decode("utf-8", errors="replace")
        units: List[ExtractedContentUnit] = []
        current_sec: Optional[str] = None
        unit_idx = 0

        for line_no, raw_line in enumerate(text.splitlines(), start=1):
            s = raw_line.strip()
            if not s:
                continue
            is_md_hdr = file_type == "md" and s.startswith("#")
            if is_md_hdr:
                current_sec = s.lstrip("#").strip()
            unit_idx += 1
            units.append(
                ExtractedContentUnit(
                    document_id=doc_id,
                    document_name=fpath.name,
                    source_path=str(fpath),
                    file_type=file_type,
                    content_unit_id=f"{doc_id}:u-{unit_idx}",
                    content_type="heading" if is_md_hdr else "line",
                    extracted_text=s,
                    section=current_sec,
                    line_number=line_no,
                    extraction_method="text_lines",
                    extraction_confidence=1.0,
                    content_hash=content_hash,
                )
            )
        return units, [], None

    def _extract_eml(
        self, raw_bytes: bytes, fpath: Path, doc_id: str, content_hash: str
    ) -> Tuple[List[ExtractedContentUnit], List[str], Dict[str, Any]]:
        msg = email.message_from_bytes(raw_bytes, policy=email_policy.default)
        headers = {
            "from": str(msg.get("From") or ""),
            "to": str(msg.get("To") or ""),
            "cc": str(msg.get("Cc") or ""),
            "date": str(msg.get("Date") or ""),
            "subject": str(msg.get("Subject") or ""),
            "message_id": str(msg.get("Message-ID") or ""),
        }

        body_parts: List[str] = []
        if msg.is_multipart():
            for part in msg.walk():
                if part.get_content_type() == "text/plain" and part.get_content_disposition() != "attachment":
                    body_parts.append(part.get_content())
        else:
            body_parts.append(msg.get_content() if hasattr(msg, "get_content") else str(msg.get_payload()))

        full_body = "\n".join(str(b) for b in body_parts if b).strip()
        segments = EMAIL_BOUNDARY_RE.split(full_body) if full_body else []
        boundaries = EMAIL_BOUNDARY_RE.findall(full_body) if full_body else []

        units: List[ExtractedContentUnit] = []
        for idx, seg in enumerate(segments):
            txt = seg.strip()
            if not txt:
                continue
            if idx > 0 and idx - 1 < len(boundaries):
                txt = f"{boundaries[idx - 1].strip()}\n{txt}"
            units.append(
                ExtractedContentUnit(
                    document_id=doc_id,
                    document_name=fpath.name,
                    source_path=str(fpath),
                    file_type="eml",
                    content_unit_id=f"{doc_id}:u-{idx + 1}",
                    content_type="email_body" if idx == 0 else "email_reply_or_forward",
                    extracted_text=txt,
                    email_message_id=headers["message_id"] or None,
                    email_sender=headers["from"] or None,
                    email_date=headers["date"] or None,
                    extraction_method="python_email",
                    extraction_confidence=1.0,
                    content_hash=content_hash,
                )
            )
        return units, [], headers

    def _extract_log(
        self, raw_bytes: bytes, fpath: Path, doc_id: str, content_hash: str
    ) -> Tuple[List[ExtractedContentUnit], List[str], None]:
        text = raw_bytes.decode("utf-8", errors="replace")
        units: List[ExtractedContentUnit] = []
        unit_idx = 0

        for line_no, raw_line in enumerate(text.splitlines(), start=1):
            s = raw_line.strip()
            if not s:
                continue
            ts_m = LOG_TS_RE.search(s)
            kvs = dict(LOG_KV_RE.findall(s))
            unit_idx += 1
            units.append(
                ExtractedContentUnit(
                    document_id=doc_id,
                    document_name=fpath.name,
                    source_path=str(fpath),
                    file_type="log",
                    content_unit_id=f"{doc_id}:u-{unit_idx}",
                    content_type="log_entry",
                    extracted_text=s,
                    line_number=line_no,
                    extraction_method="log_line_parser",
                    extraction_confidence=1.0,
                    content_hash=content_hash,
                    metadata={
                        "timestamp": ts_m.group(1) if ts_m else None,
                        "kv_fields": kvs,
                    },
                )
            )
        return units, [], None

    def _extract_image_ocr(
        self, raw_bytes: bytes, fpath: Path, file_type: str, doc_id: str, content_hash: str
    ) -> Tuple[List[ExtractedContentUnit], List[str], None]:
        try:
            import pytesseract
            from PIL import Image

            img = Image.open(io.BytesIO(raw_bytes))
            data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
            words: List[str] = []
            confs: List[float] = []
            xs, ys, x2s, y2s = [], [], [], []
            for i, txt in enumerate(data.get("text", [])):
                w = str(txt or "").strip()
                if not w:
                    continue
                words.append(w)
                c = float(data["conf"][i])
                if c >= 0:
                    confs.append(c / 100.0)
                x, y, bw, bh = int(data["left"][i]), int(data["top"][i]), int(data["width"][i]), int(data["height"][i])
                xs.append(x)
                ys.append(y)
                x2s.append(x + bw)
                y2s.append(y + bh)

            full_ocr = " ".join(words).strip()
            mean_conf = round(sum(confs) / len(confs), 3) if confs else 0.0
            bbox = [min(xs), min(ys), max(x2s), max(y2s)] if xs else None
            units = []
            if full_ocr:
                units.append(
                    ExtractedContentUnit(
                        document_id=doc_id,
                        document_name=fpath.name,
                        source_path=str(fpath),
                        file_type=file_type,
                        content_unit_id=f"{doc_id}:u-1",
                        content_type="ocr_text",
                        extracted_text=full_ocr,
                        extraction_method="ocr",
                        extraction_confidence=mean_conf,
                        content_hash=content_hash,
                        bbox=bbox,
                    )
                )
            return units, ["OCR-derived content; verify accuracy against original image."], None
        except Exception as e:
            return [], [f"Image OCR unavailable or failed ({e})."], None

    @staticmethod
    def _run_ocr_on_pixmap(page: Any, page_num: int) -> Tuple[str, Optional[float], Optional[str]]:
        try:
            import pytesseract
            from PIL import Image

            pix = page.get_pixmap(dpi=200)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            txt = pytesseract.image_to_string(img).strip()
            return txt, 0.75, f"Page {page_num} had minimal text; OCR was applied."
        except Exception as e:
            return "", None, f"Page {page_num} appears scanned; OCR unavailable ({e})."


class FileEvidenceRegistry:
    """Manages registered unstructured evidence directories/files."""

    def __init__(self) -> None:
        self._connectors: Dict[str, FileEvidenceConnector] = {}
        self._summaries: Dict[str, FileSourceSummary] = {}
        self._documents: Dict[str, ExtractedDocument] = {}

    def register_source(
        self,
        source_id: str,
        root_path: str | Path,
        domain: Optional[str] = None,
    ) -> FileSourceSummary:
        connector = FileEvidenceConnector(source_id=source_id, root_path=root_path, domain=domain)
        self._connectors[source_id] = connector
        return self.inspect_source(source_id)

    def inspect_source(self, source_id: str) -> FileSourceSummary:
        connector = self._connectors[source_id]
        summary, docs = connector.discover_and_extract()
        self._summaries[source_id] = summary
        for d in docs:
            self._documents[d.metadata.document_id] = d
        return summary

    def refresh_all(self) -> Dict[str, FileSourceSummary]:
        self._documents.clear()
        for sid in list(self._connectors):
            self.inspect_source(sid)
        return dict(self._summaries)

    def list_sources(self) -> List[FileSourceSummary]:
        return list(self._summaries.values())

    def list_documents(
        self,
        domain: Optional[str] = None,
        file_type: Optional[str] = None,
    ) -> List[DocumentMetadata]:
        metas = [d.metadata for d in self._documents.values()]
        if domain and domain != "All":
            metas = [m for m in metas if m.domain == domain]
        if file_type and file_type != "All":
            metas = [m for m in metas if m.file_type == file_type]
        return metas

    def get_document(self, document_id: str) -> Optional[ExtractedDocument]:
        return self._documents.get(document_id)


class UnifiedEvidenceSourceRegistry:
    """Unified read-only registry combining structured SQLite DBs and unstructured file sources."""

    def __init__(self, root_dir: str | Path = ".") -> None:
        self.structured = BankDatabaseRegistry(root_dir=root_dir)
        self.unstructured = FileEvidenceRegistry()
