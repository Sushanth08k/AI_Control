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


class EvidenceProvenance(BaseModel):
    source_id: str
    document_id: Optional[str] = None
    fragment_id: Optional[str] = None
    table_name: Optional[str] = None
    primary_key: Optional[str] = None
    page_number: Optional[int] = None
    line_number: Optional[int] = None
    quote: Optional[str] = None
    sql_query: Optional[str] = None
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class EvidenceAtom(BaseModel):
    atom_id: str = Field(default_factory=lambda: f"ev-{uuid.uuid4().hex[:8]}")
    entity_id: str
    attribute: str
    value: Any
    event_time: Optional[str] = None
    source_id: str
    aspect: str = "DATA"
    evidence_type: EvidenceType = EvidenceType.OBSERVATION
    speech_act: SpeechAct = SpeechAct.OBSERVATION
    provenance: EvidenceProvenance
    reliability: float = 1.0
    approved_by_critic: bool = True
    critic_notes: List[str] = Field(default_factory=list)


ENTITY_ID_RE = re.compile(r"\b(V(?:ULN)?-\d+|ARC-\d{4}-\d+|ACC-\d+|LH-\d+|TKT-\d+)\b", re.IGNORECASE)
KV_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)=([^\s,;]+)")
TS_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}:\d{2}Z?)?)\b")


class LogEvidenceExtractor:
    """Deterministic log-line parser producing observation and absence_assertion EvidenceAtoms."""

    def extract_from_lines(
        self,
        source_id: str,
        lines: List[str],
        document_id: Optional[str] = None,
    ) -> List[EvidenceAtom]:
        atoms: List[EvidenceAtom] = []
        last_entity = "UNKNOWN_ENTITY"

        for line_no, raw in enumerate(lines, start=1):
            s = raw.strip()
            if not s:
                continue
            ent_m = ENTITY_ID_RE.search(s)
            if ent_m:
                last_entity = ent_m.group(1).upper()
            ts_m = TS_RE.search(s)
            ev_time = ts_m.group(1) if ts_m else None

            for k, v in KV_RE.findall(s):
                v_low = v.lower()
                if k.lower() in ("finding", "finding_id", "vuln", "vuln_id", "batch", "batch_id", "entity_id"):
                    last_entity = v.upper()
                is_abs = v_low in ("not_found", "missing", "none", "absent", "null")
                atoms.append(
                    EvidenceAtom(
                        entity_id=last_entity,
                        attribute=k,
                        value=v,
                        event_time=ev_time,
                        source_id=source_id,
                        aspect="LOG",
                        evidence_type=EvidenceType.ABSENCE_ASSERTION if is_abs else EvidenceType.OBSERVATION,
                        speech_act=SpeechAct.OBSERVATION,
                        provenance=EvidenceProvenance(
                            source_id=source_id,
                            document_id=document_id,
                            line_number=line_no,
                            quote=s,
                        ),
                        reliability=0.95,
                    )
                )
        return atoms
