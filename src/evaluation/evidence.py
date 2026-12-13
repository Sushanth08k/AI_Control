from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class EvidenceType(str, Enum):
    OBSERVATION = "observation"
    ASSERTION = "assertion"
    ATTESTATION = "attestation"
    ACKNOWLEDGEMENT = "acknowledgement"
    ABSENCE_ASSERTION = "absence_assertion"
    CONFLICT = "conflict"


class SpeechAct(str, Enum):
    APPROVAL = "approval"
    ACKNOWLEDGEMENT = "acknowledgement"
    REQUEST = "request"
    CONDITIONAL_CONSENT = "conditional_consent"
    DENIAL = "denial"
    OBSERVATION = "observation"
    UNKNOWN = "unknown"


class EvidenceSourceRole(str, Enum):
    POLICY = "policy"
    PROCEDURE = "procedure"
    EXECUTION = "execution"
    CORRESPONDENCE = "correspondence"
    UNKNOWN = "unknown"


class EvidenceProvenance(BaseModel):
    source_id: str
    source_path: Optional[str] = None
    source_type: Optional[str] = None
    source_role: EvidenceSourceRole = EvidenceSourceRole.UNKNOWN
    actor: Optional[str] = None
    actor_role: Optional[str] = None
    authority_level: Optional[int] = None
    scope_id: Optional[str] = None
    document_id: Optional[str] = None
    fragment_id: Optional[str] = None
    table_name: Optional[str] = None
    primary_key: Optional[str] = None
    source_entity_id: Optional[str] = None
    entity_mapping: Optional[str] = None
    page_number: Optional[int] = None
    line_number: Optional[int] = None
    quote: Optional[str] = None
    sql_query: Optional[str] = None
    retrieval_score: Optional[float] = None
    extraction_method: Optional[str] = None
    validation_status: Optional[str] = None
    rejection_reason: Optional[str] = None
    semantic_interpretation: Optional[Dict[str, Any]] = None
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class EvidenceAtom(BaseModel):
    atom_id: str = Field(default_factory=lambda: f"ev-{uuid.uuid4().hex[:8]}")
    requirement_id: Optional[str] = None
    entity_id: str
    attribute: str
    value: Any
    event_time: Optional[str] = None
    source_id: str
    aspect: str = "DATA"
    evidence_type: EvidenceType = EvidenceType.OBSERVATION
    speech_act: SpeechAct = SpeechAct.OBSERVATION
    source_role: EvidenceSourceRole = EvidenceSourceRole.UNKNOWN
    provenance: EvidenceProvenance
    reliability: float = 1.0
    approved_by_critic: bool = True
    critic_notes: List[str] = Field(default_factory=list)


ENTITY_ID_RE = re.compile(r"\b(V(?:ULN)?-\d+|ARC-\d{4}-\d+|ACC-\d+|LH-\d+|TKT-\d+)\b", re.IGNORECASE)
KV_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)=(\"[^\"]*\"|'[^']*'|[^\s,;]+)")
LOG_TIMESTAMP_PATTERNS = (
    re.compile(r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?\b", re.IGNORECASE),
    re.compile(r"\b\d{4}/\d{2}/\d{2}[ T]\d{2}:\d{2}(?::\d{2})?\b"),
    re.compile(r"\b\d{1,2}/\d{1,2}/\d{4}[ T]\d{1,2}:\d{2}(?::\d{2})?\b"),
    re.compile(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2}\s+\d{4}\s+\d{1,2}:\d{2}(?::\d{2})?\b", re.IGNORECASE),
)


class LogParseResult(BaseModel):
    atoms: List[EvidenceAtom] = Field(default_factory=list)
    issues: List[str] = Field(default_factory=list)


class LogEvidenceExtractor:
    """Deterministic log-line parser producing observation and absence_assertion EvidenceAtoms."""

    def extract_from_lines(
        self,
        source_id: str,
        lines: List[str],
        document_id: Optional[str] = None,
        requirement_id: Optional[str] = None,
        source_path: Optional[str] = None,
    ) -> List[EvidenceAtom]:
        return self.parse_lines(
            source_id=source_id,
            lines=lines,
            document_id=document_id,
            requirement_id=requirement_id,
            source_path=source_path,
        ).atoms

    def parse_lines(
        self,
        source_id: str,
        lines: List[str],
        document_id: Optional[str] = None,
        requirement_id: Optional[str] = None,
        source_path: Optional[str] = None,
    ) -> LogParseResult:
        atoms: List[EvidenceAtom] = []
        issues: List[str] = []

        for line_no, raw in enumerate(lines, start=1):
            s = raw.strip()
            if not s:
                continue
            fields = KV_RE.findall(s)
            if not fields:
                issues.append(f"Line {line_no}: no structured key-value fields; ignored.")
                continue

            entity_ids = {m.group(1).upper() for m in ENTITY_ID_RE.finditer(s)}
            for key, raw_value in fields:
                if key.lower() in ("finding", "finding_id", "vuln", "vuln_id", "batch", "batch_id", "entity_id"):
                    value = raw_value.strip("\"'")
                    value_match = ENTITY_ID_RE.fullmatch(value)
                    if value_match:
                        entity_ids.add(value_match.group(1).upper())
                    else:
                        issues.append(f"Line {line_no}: {key} value {value!r} is not a recognized entity identifier.")
            if len(entity_ids) > 1:
                issues.append(f"Line {line_no}: conflicting entity identifiers {sorted(entity_ids)}; line ignored.")
                continue
            entity_id = next(iter(entity_ids), "UNKNOWN_ENTITY")
            if entity_id == "UNKNOWN_ENTITY":
                issues.append(f"Line {line_no}: entity identifier missing; atoms are unassociated.")

            ev_time = _parse_log_timestamp(s)
            if ev_time is None:
                issues.append(f"Line {line_no}: timestamp missing or unsupported.")

            for k, raw_value in fields:
                v = raw_value.strip("\"'")
                v_low = v.lower()
                is_abs = v_low in ("not_found", "missing", "none", "absent", "null")
                atoms.append(
                    EvidenceAtom(
                        requirement_id=requirement_id,
                        entity_id=entity_id,
                        attribute=k,
                        value=v,
                        event_time=ev_time,
                        source_id=source_id,
                        aspect="LOG",
                        evidence_type=EvidenceType.ABSENCE_ASSERTION if is_abs else EvidenceType.OBSERVATION,
                        speech_act=SpeechAct.OBSERVATION,
                        source_role=EvidenceSourceRole.EXECUTION,
                        provenance=EvidenceProvenance(
                            source_id=source_id,
                            source_path=source_path,
                            source_type="log",
                            source_role=EvidenceSourceRole.EXECUTION,
                            document_id=document_id,
                            source_entity_id=None if entity_id == "UNKNOWN_ENTITY" else entity_id,
                            entity_mapping="exact_identifier" if entity_id != "UNKNOWN_ENTITY" else None,
                            line_number=line_no,
                            quote=s,
                            extraction_method="deterministic_key_value_parser",
                            validation_status="parsed" if ev_time else "parsed_timestamp_missing",
                        ),
                        reliability=0.95,
                    )
                )
        return LogParseResult(atoms=atoms, issues=issues)


def _parse_log_timestamp(text: str) -> Optional[str]:
    for pattern in LOG_TIMESTAMP_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        value = match.group(0)
        for fmt in (
            "%Y-%m-%d",
            "%Y-%m-%dT%H:%M",
            "%Y-%m-%d %H:%M",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%d %H:%M:%S",
            "%Y/%m/%d %H:%M",
            "%Y/%m/%d %H:%M:%S",
            "%m/%d/%Y %H:%M",
            "%m/%d/%Y %H:%M:%S",
            "%b %d %Y %H:%M",
            "%b %d %Y %H:%M:%S",
        ):
            try:
                parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
                return parsed.isoformat()
            except ValueError:
                try:
                    return datetime.strptime(value, fmt).isoformat()
                except ValueError:
                    continue
    return None
