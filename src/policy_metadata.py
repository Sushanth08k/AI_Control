from __future__ import annotations

import uuid
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import docx
import pymupdf

from .models import DocumentStatus, PolicyDocumentMetadata

VERSION_RE = re.compile(r"\b(?:Version|Ver\.?|v)\s*[:\-|]?\s*(\d+(?:\.\d+)*)\b", re.IGNORECASE)
VERSION_STATUS_RE = re.compile(
    r"(?:^|\n|\|)\s*Version\s*/\s*Status\s*[:\-|]\s*([0-9]+(?:\.[0-9]+)*)\s*/\s*([A-Za-z]+)",
    re.IGNORECASE,
)
EFFECTIVE_DATE_RE = re.compile(
    r"(?:^|\n|\|)\s*(?:Effective\s+Date|Effective\s+From)\s*[:\-|]\s*([A-Za-z0-9,\-/ ]{4,25}?)(?=\s*(?:\n|\||$))",
    re.IGNORECASE,
)
EXPIRY_DATE_RE = re.compile(
    r"(?:^|\n|\|)\s*(?:Expiry\s+Date|Expiration\s+Date|Valid\s+Until)\s*[:\-|]\s*([A-Za-z0-9,\-/ ]{4,25}?)(?=\s*(?:\n|\||$))",
    re.IGNORECASE,
)
DEPT_RE = re.compile(
    r"(?:^|\n|\|)\s*(?:Department|(?:Policy|Document)\s+Owner|Owner|Issued\s+by)\s*[:\-|]\s*([A-Za-z0-9 &,\-]{3,80}?)(?=\s*(?:\n|\||$))",
    re.IGNORECASE,
)
DOC_TYPE_FAMILY_RE = re.compile(
    r"(?:^|\n|\|)\s*(?:Document\s+type\s*/\s*family|Document\s+type|Policy\s+type)\s*[:\-|]\s*([^\n|]{3,100}?)(?=\s*(?:\n|\||$))",
    re.IGNORECASE,
)
POLICY_ID_RE = re.compile(r"\b(?:Control\s+ID|Policy\s+ID|Standard\s+ID|Procedure\s+ID|Guideline\s+ID|Document\s+ID|Doc\s+ID)\s*[:\-|]?\s*([A-Z0-9\-_]+)", re.IGNORECASE)
# A document code in the file name ("POL-DATA-021_Retention.pdf"), used when the header has no ID.
FILENAME_ID_RE = re.compile(r"^([A-Z]{2,6}(?:-[A-Z0-9]{1,8})*-\d{1,5})(?=[_\-\s.]|$)")
# "Effective 15 January 2026" with no label colon.
EFFECTIVE_INLINE_RE = re.compile(
    r"\bEffective(?:\s+(?:Date|From))?\s*[:\-|]?\s*"
    r"(\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}|\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4})",
    re.IGNORECASE,
)
# Status only from a label ("Status: Superseded") or a header line that is just the word.
STATUS_LABEL_RE = re.compile(r"\bStatus\s*[:\-|]\s*(draft|active|approved|final|superseded|archived|retired)\b", re.IGNORECASE)
# Default titles that PDF and Word generators write when none is set. They do not name a policy.
PLACEHOLDER_TITLE_RE = re.compile(
    r"\s*\(?\s*(anonymous|untitled|untitled document|document\d*|none|null)\s*\)?\s*"
    r"|\s*microsoft word\b.*",
    re.IGNORECASE,
)


def is_placeholder_title(title: Optional[str]) -> bool:
    return bool(title) and bool(PLACEHOLDER_TITLE_RE.fullmatch(title))
STATUS_LINE_RE = re.compile(r"(?:^|\n)\s*(draft|superseded|archived)\s*(?:\n|$)", re.IGNORECASE)
SCOPE_RE = re.compile(
    r"(?:^|\n|\|)\s*(?:Applicable\s+(?:Scope|To)|Applies\s+to|Scope)\s*[:\-|]\s*([A-Za-z0-9 &,\-/]{3,120}?)(?=\s*(?:\n|\||$))",
    re.IGNORECASE,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class PolicyMetadataExtractor:
    """Pre-Stage-1 lightweight metadata extractor from file metadata and raw header text."""

    def extract_from_file(
        self,
        file_path: str | Path,
        manual_overrides: Optional[Dict[str, object]] = None,
    ) -> PolicyDocumentMetadata:
        path = Path(file_path)
        data = path.read_bytes()
        return self.extract_from_bytes(
            data=data,
            filename=path.name,
            original_reference=str(path),
            manual_overrides=manual_overrides,
        )

    def extract_from_bytes(
        self,
        data: bytes,
        filename: str,
        original_reference: Optional[str] = None,
        manual_overrides: Optional[Dict[str, object]] = None,
    ) -> PolicyDocumentMetadata:
        ext = Path(filename).suffix.lower()
        header_text = ""
        file_meta_title: Optional[str] = None

        if ext == ".pdf":
            try:
                doc = pymupdf.open(stream=data, filetype="pdf")
                meta = doc.metadata or {}
                file_meta_title = meta.get("title") or None
                if len(doc) > 0:
                    # Keep wrapped field values together within their PDF block.
                    parts = [" ".join(b[4].split()) for b in doc[0].get_text("blocks")
                             if b[6] == 0 and b[1] < doc[0].rect.height / 2]
                    parts.append(doc[0].get_text("text")[:2000])
                    try:
                        for tbl in doc[0].find_tables().tables:
                            for r in tbl.extract():
                                cleaned_r = [str(c or "").replace("\n", " ").strip() for c in r]
                                if any(cleaned_r):
                                    parts.append(" | ".join(cleaned_r))
                    except Exception:
                        pass
                    header_text = "\n".join(parts)
                doc.close()
            except Exception:
                pass
        elif ext == ".docx":
            try:
                import io

                d = docx.Document(io.BytesIO(data))
                if d.core_properties and d.core_properties.title:
                    file_meta_title = d.core_properties.title
                parts = [p.text for p in d.paragraphs[:15] if p.text.strip()]
                for tbl in d.tables[:2]:
                    for row in tbl.rows:
                        cleaned_r = [c.text.replace("\n", " ").strip() for c in row.cells]
                        if any(cleaned_r):
                            parts.append(" | ".join(cleaned_r))
                header_text = "\n".join(parts)
            except Exception:
                pass
        else:
            header_text = data.decode("utf-8", errors="replace")[:2000]

        lines = [ln.strip() for ln in header_text.splitlines() if ln.strip()]
        # A banner or watermark above the title ("SYNTHETIC SAMPLE — FOR RESEARCH AND TESTING
        # ONLY", "CONFIDENTIAL", "Page 1 of 4") is not the policy's name.
        banner = re.compile(
            r"\b(sample|for research|testing only|confidential|internal use only|restricted|"
            r"do not (distribute|copy)|draft|watermark)\b|^page\s+\d+(\s+of\s+\d+)?$",
            re.IGNORECASE,
        )
        first_line = next((ln for ln in lines if not banner.search(ln)), None)

        if is_placeholder_title(file_meta_title):
            file_meta_title = None
        policy_name = file_meta_title or (
            first_line if first_line and len(first_line) <= 100 and not first_line.endswith(".") else None
        )
        ver_status_m = VERSION_STATUS_RE.search(header_text)
        ver_m = VERSION_RE.search(header_text)
        eff_m = EFFECTIVE_DATE_RE.search(header_text) or EFFECTIVE_INLINE_RE.search(header_text)
        exp_m = EXPIRY_DATE_RE.search(header_text)
        dept_m = DEPT_RE.search(header_text)
        scope_m = SCOPE_RE.search(header_text)
        pid_m = POLICY_ID_RE.search(header_text)
        dtf_m = DOC_TYPE_FAMILY_RE.search(header_text)

        lower_hdr = header_text.lower()
        policy_type: Optional[str] = None
        policy_category: Optional[str] = None
        if dtf_m:
            raw_dtf = dtf_m.group(1).strip()
            if "/" in raw_dtf:
                left, right = [p.strip() for p in raw_dtf.split("/", 1)]
                policy_type = left or None
                policy_category = right or None
            else:
                policy_type = raw_dtf or None

        if policy_type is None:
            for ptype in ("policy", "standard", "procedure", "guideline", "regulation"):
                if ptype in lower_hdr or ptype in filename.lower():
                    policy_type = ptype.capitalize()
                    break

        if policy_category is None:
            for cat in ("access control", "backup", "recovery", "retention", "archival", "security", "privacy", "vendor"):
                if cat in lower_hdr or cat in filename.lower():
                    policy_category = cat.title()
                    break

        doc_status = DocumentStatus.ACTIVE
        # A status word in body text ("deletion of archived records") is not the
        # document's status; only a labelled status or a bare header line counts.
        status_m = STATUS_LABEL_RE.search(header_text[:1500]) or STATUS_LINE_RE.search(header_text[:400])
        explicit_status = (ver_status_m.group(2) if ver_status_m else status_m.group(1) if status_m else "").strip().lower()
        if explicit_status == "draft":
            doc_status = DocumentStatus.DRAFT
        elif explicit_status == "superseded":
            doc_status = DocumentStatus.SUPERSEDED
        elif explicit_status in ("archived", "retired"):
            doc_status = DocumentStatus.ARCHIVED

        file_id_m = FILENAME_ID_RE.match(Path(filename).name)
        doc_id = (pid_m.group(1).strip() if pid_m else file_id_m.group(1) if file_id_m
                  else f"DOC-{uuid.uuid4().hex[:8].upper()}")

        extracted = {
            "policy_name": policy_name,
            "policy_type": policy_type,
            "policy_category": policy_category,
            "department": dept_m.group(1).strip() if dept_m else None,
            "version": ver_status_m.group(1).strip() if ver_status_m else (ver_m.group(1).strip() if ver_m else None),
            "effective_date": eff_m.group(1).strip() if eff_m else None,
            "expiry_date": exp_m.group(1).strip() if exp_m else None,
            "applicable_scope": scope_m.group(1).strip() if scope_m else None,
        }

        metadata_source = "automatically_extracted"
        if manual_overrides:
            for k, v in manual_overrides.items():
                if k in extracted and v is not None:
                    extracted[k] = str(v)
            if "document_status" in manual_overrides and manual_overrides["document_status"]:
                doc_status = DocumentStatus(manual_overrides["document_status"])
            metadata_source = "manually_supplied"

        key_fields = ("policy_name", "policy_type", "department", "version", "effective_date")
        missing = [k for k in key_fields if not extracted.get(k)]
        present_count = len(key_fields) - len(missing)
        confidence = round(present_count / len(key_fields), 2)
        if metadata_source == "manually_supplied" and not missing:
            confidence = 1.0

        return PolicyDocumentMetadata(
            document_id=doc_id,
            document_name=filename,
            document_code=None if doc_id.startswith("DOC-") and not (pid_m or file_id_m) else doc_id,
            policy_name=extracted["policy_name"],
            policy_type=extracted["policy_type"],
            policy_category=extracted["policy_category"],
            department=extracted["department"],
            version=extracted["version"],
            effective_date=extracted["effective_date"],
            expiry_date=extracted["expiry_date"],
            applicable_scope=extracted["applicable_scope"],
            document_status=doc_status,
            original_document_reference=original_reference or filename,
            upload_timestamp=_utc_now(),
            metadata_extraction_confidence=confidence,
            metadata_source=metadata_source,
            missing_fields=missing,
            review_required=bool(missing),
        )


class PolicyMetadataStore:
    """Tracks document versions, status transitions, and manual corrections."""

    def __init__(self) -> None:
        self._records: Dict[str, PolicyDocumentMetadata] = {}
        self._by_policy_name: Dict[str, List[str]] = {}

    def register(self, meta: PolicyDocumentMetadata) -> PolicyDocumentMetadata:
        if meta.document_id in self._records:
            suffix = f"_v{meta.version}" if meta.version else f"_{uuid.uuid4().hex[:4]}"
            meta.document_id = f"{meta.document_id}{suffix}"
        key = (meta.policy_name or meta.document_name).strip().lower()
        prior_ids = self._by_policy_name.get(key, [])
        if prior_ids and meta.document_status == DocumentStatus.ACTIVE:
            prev_id = prior_ids[-1]
            meta.previous_version_document_id = prev_id
            if prev_id in self._records and self._records[prev_id].document_status == DocumentStatus.ACTIVE:
                self._records[prev_id].document_status = DocumentStatus.SUPERSEDED

        self._records[meta.document_id] = meta
        self._by_policy_name.setdefault(key, []).append(meta.document_id)
        return meta

    def get(self, document_id: str) -> Optional[PolicyDocumentMetadata]:
        return self._records.get(document_id)

    def update_metadata(self, document_id: str, updates: Dict[str, object]) -> PolicyDocumentMetadata:
        meta = self._records.get(document_id)
        if not meta:
            raise KeyError(f"Document '{document_id}' not found")
        data = meta.model_dump()
        for k, v in updates.items():
            if k in data:
                data[k] = v
        data["metadata_source"] = "manually_supplied"
        key_fields = ("policy_name", "policy_type", "department", "version", "effective_date")
        missing = [k for k in key_fields if not data.get(k)]
        data["missing_fields"] = missing
        data["review_required"] = bool(missing)
        data["metadata_extraction_confidence"] = round((len(key_fields) - len(missing)) / len(key_fields), 2)
        updated = PolicyDocumentMetadata(**data)
        self._records[document_id] = updated
        return updated

    def list_versions(self, policy_or_doc_name: str) -> List[PolicyDocumentMetadata]:
        key = policy_or_doc_name.strip().lower()
        return [self._records[did] for did in self._by_policy_name.get(key, []) if did in self._records]

    def list_all(self) -> List[PolicyDocumentMetadata]:
        return list(self._records.values())
