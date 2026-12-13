from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pymupdf
from pydantic import BaseModel, Field

from bench.doc_gen.generator import GoldRequirement


class PartnerControlDoc(BaseModel):
    doc_id: str
    file_path: str
    fmt: str
    source_type: str = "partner-provided"
    gold_status: str = "provisional"
    page_count: int = 1
    provisional_requirements: List[GoldRequirement] = Field(default_factory=list)


def load_partner_control_documents() -> List[PartnerControlDoc]:
    """Load all available partner-provided control documents with page counts and provisional gold."""
    specs = [
        ("PARTNER-DOC1", Path("tests/fixtures/Doc1 Access Notes.txt"), "txt"),
        ("PARTNER-DOC2", Path("tests/fixtures/Doc2 Retention Standard.docx"), "docx"),
        ("PARTNER-DOC3", Path("tests/fixtures/Doc3_security_ops_standard.md"), "md"),
        ("PARTNER-DA01", Path("ai_controls_unstructured_sample_evidence/data_archival/DA-01_retention_and_disposition_policy.pdf"), "pdf"),
        ("PARTNER-DA03", Path("ai_controls_unstructured_sample_evidence/data_archival/DA-03_archival_operating_procedure.docx"), "docx"),
        ("PARTNER-VM01", Path("ai_controls_unstructured_sample_evidence/vulnerability_management/VM-01_vulnerability_management_policy.pdf"), "pdf"),
        ("PARTNER-VM03", Path("ai_controls_unstructured_sample_evidence/vulnerability_management/VM-03_vulnerability_review_procedure.docx"), "docx"),
    ]

    provisional_map: Dict[str, List[GoldRequirement]] = {
        "PARTNER-DOC1": [
            GoldRequirement(
                req_id="P-DOC1-R1", doc_id="PARTNER-DOC1", clause_id="5.1.2",
                actor="IT Security Team", modality="must", action="review",
                object="privileged access", scope="privileged access", frequency="every quarter",
                exact_quote="5.1.2 Privileged access must be reviewed by the IT Security Team every quarter.",
            ),
            GoldRequirement(
                req_id="P-DOC1-R2", doc_id="PARTNER-DOC1",
                actor="IT Security Team", modality="must", action="retain",
                object="privileged access review results", scope="privileged access review results",
                exact_quote="The results must be retained for seven years.",
            ),
            GoldRequirement(
                req_id="P-DOC1-R3", doc_id="PARTNER-DOC1", clause_id="5.1.3",
                actor=None, modality="must", action="approve",
                object="emergency access", scope="emergency access",
                approval_requirement="CISO", condition="before it is granted",
                exception="Break-glass accounts are exempt from this approval.",
                exact_quote="5.1.3 Emergency access must be approved by the CISO before it is granted.",
            ),
        ],
        "PARTNER-DOC2": [
            GoldRequirement(
                req_id="P-DOC2-R1", doc_id="PARTNER-DOC2",
                actor="Compliance Officer", modality="must", action="retain",
                object="Audit logs", scope="Audit logs",
                exception="Data under legal hold is excluded from deletion.",
                exact_quote="Audit logs | 12 months | 7 years",
            ),
            GoldRequirement(
                req_id="P-DOC2-R2", doc_id="PARTNER-DOC2",
                actor="Compliance Officer", modality="must", action="retain",
                object="Access requests", scope="Access requests",
                exception="Data under legal hold is excluded from deletion.",
                exact_quote="Access requests | 6 months | 3 years",
            ),
            GoldRequirement(
                req_id="P-DOC2-R3", doc_id="PARTNER-DOC2",
                actor="Database Administration Team", modality="must", action="perform",
                object="database backups", scope="database backups", frequency="daily",
                condition="production systems only",
                exact_quote="Database backups must be performed daily by the Database Administration Team.",
            ),
        ],
    }

    docs: List[PartnerControlDoc] = []
    for doc_id, path, fmt in specs:
        if not path.exists():
            continue
        pages = 1
        if fmt == "pdf":
            pdf = pymupdf.open(str(path))
            pages = len(pdf)
            pdf.close()
        docs.append(
            PartnerControlDoc(
                doc_id=doc_id,
                file_path=str(path),
                fmt=fmt,
                page_count=pages,
                provisional_requirements=provisional_map.get(doc_id, []),
            )
        )
    return docs
