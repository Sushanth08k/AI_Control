from __future__ import annotations

import hashlib
import random
from typing import Dict, List, Literal, Tuple
from pydantic import BaseModel, Field

from src.evaluation.coverage import SourceCoverage
from src.evaluation.evaluator import Verdict
from src.evaluation.evidence import (
    EvidenceAtom,
    EvidenceProvenance,
    EvidenceType,
    SpeechAct,
)
from src.models import ControlRequirement, ModalityType

DEV_TEMPLATES = [
    "dev_tpl_alpha",
    "dev_tpl_beta",
]
TEST_TEMPLATES = [
    "test_tpl_gamma",
    "test_tpl_delta",
]


class GeneratedBenchmarkCase(BaseModel):
    case_id: str
    source_type: Literal["generated_fault_injection", "partner_provided_test_data"] = "generated_fault_injection"
    split: Literal["dev", "test"]
    template_family: str
    control_family: str
    fault_type: str
    entity_id: str
    requirement: ControlRequirement
    atoms: List[EvidenceAtom] = Field(default_factory=list)
    coverages: List[SourceCoverage] = Field(default_factory=list)
    gold_verdict: Verdict
    as_of: str = "2026-11-28"


def _vuln_requirement(cid: str) -> ControlRequirement:
    return ControlRequirement(
        requirement_id=cid,
        requirement_text="Critical vulnerabilities must be remediated within 7 calendar days unless an approved exception exists.",
        modality=ModalityType.MANDATORY,
        action="remediated",
        scope="Critical vulnerabilities",
        deadline="within 7 calendar days",
        exception="Approved exception with approver, approval date, and expiry",
        approval_requirement="CISO",
    )


def _archival_requirement(cid: str) -> ControlRequirement:
    return ControlRequirement(
        requirement_id=cid,
        requirement_text="Archived batches must be verified and have disposition approval.",
        modality=ModalityType.MANDATORY,
        action="verified",
        scope="Archived batches",
        retention_period="7 years",
        approval_requirement="Data Governance Committee",
    )


def _access_requirement(cid: str) -> ControlRequirement:
    return ControlRequirement(
        requirement_id=cid,
        requirement_text="Privileged access must be reviewed within 30 calendar days with Security Manager approval.",
        modality=ModalityType.MANDATORY,
        action="reviewed",
        scope="Privileged access",
        deadline="within 30 calendar days",
        approval_requirement="Security Manager",
    )


def generate_benchmark_dataset(
    seed: int = 42,
    cases_per_fault_per_split: int = 10,
) -> Tuple[List[GeneratedBenchmarkCase], str]:
    """
    Generates seeded fault-injection cases across dev and test splits (disjoint template families).
    Returns (cases, split_hash).
    """
    rng = random.Random(seed)
    fault_types = [
        "compliant",
        "missing_approval",
        "acknowledgement_only",
        "conditional_consent",
        "expired_exception",
        "late_remediation",
        "closed_without_validation_partial",
        "closed_without_validation_complete",
        "conflicting_sources",
        "aspect_data_present_proof_missing",
        "doc_only_paraphrase_approval",
        "doc_only_paraphrase_ack",
        "noisy_multi_entity_distractor",
        "doc_only_structured_absent",
    ]
    controls = ["vulnerability_management", "data_archival", "access_review"]
    cases: List[GeneratedBenchmarkCase] = []
    idx = 0

    for split, tpls in (("dev", DEV_TEMPLATES), ("test", TEST_TEMPLATES)):
        for ftype in fault_types:
            for i in range(cases_per_fault_per_split):
                idx += 1
                ctrl = controls[(idx + i) % len(controls)]
                tpl = rng.choice(tpls)
                ent_id = f"ENT-{idx:04d}"
                cid = f"REQ-{idx:04d}"

                if ctrl == "vulnerability_management":
                    req = _vuln_requirement(cid)
                elif ctrl == "data_archival":
                    req = _archival_requirement(cid)
                else:
                    req = _access_requirement(cid)

                atoms, covs, gold = _build_fault_payload(ent_id, ftype, tpl)
                cases.append(
                    GeneratedBenchmarkCase(
                        case_id=f"CASE-{idx:04d}",
                        source_type="generated_fault_injection",
                        split=split,  # type: ignore[arg-type]
                        template_family=tpl,
                        control_family=ctrl,
                        fault_type=ftype,
                        entity_id=ent_id,
                        requirement=req,
                        atoms=atoms,
                        coverages=covs,
                        gold_verdict=gold,
                    )
                )

    split_sig = "|".join(f"{c.case_id}:{c.split}:{c.template_family}" for c in cases)
    split_hash = hashlib.sha256(split_sig.encode("utf-8")).hexdigest()[:16]
    return cases, split_hash


def _build_fault_payload(
    ent_id: str,
    ftype: str,
    tpl: str,
) -> Tuple[List[EvidenceAtom], List[SourceCoverage], Verdict]:
    base_data = [
        EvidenceAtom(
            entity_id=ent_id, attribute="discovered_at", value="2026-11-25",
            source_id="db", aspect="DATA",
            provenance=EvidenceProvenance(source_id="db", table_name="records", primary_key=ent_id),
        ),
        EvidenceAtom(
            entity_id=ent_id, attribute="status", value="CLOSED",
            source_id="db", aspect="DATA",
            provenance=EvidenceProvenance(source_id="db", table_name="records", primary_key=ent_id),
        ),
    ]
    base_log = EvidenceAtom(
        entity_id=ent_id, attribute="execution", value="ok",
        source_id="sys.log", aspect="LOG",
        provenance=EvidenceProvenance(source_id="sys.log", line_number=1),
    )
    valid_proof = EvidenceAtom(
        entity_id=ent_id, attribute="approval", value="approved",
        source_id="mail.eml", aspect="PROOF",
        evidence_type=EvidenceType.ATTESTATION, speech_act=SpeechAct.APPROVAL,
        provenance=EvidenceProvenance(source_id="mail.eml", quote=f"[{tpl}] Exception is approved, go ahead."),
    )

    if ftype == "compliant":
        return base_data + [base_log, valid_proof], [], Verdict.PASS

    if ftype in ("missing_approval", "aspect_data_present_proof_missing"):
        return base_data + [base_log], [], Verdict.INCONCLUSIVE

    if ftype == "acknowledgement_only":
        ack = EvidenceAtom(
            entity_id=ent_id, attribute="approval", value="acknowledgement",
            source_id="mail.eml", aspect="PROOF",
            evidence_type=EvidenceType.ACKNOWLEDGEMENT, speech_act=SpeechAct.ACKNOWLEDGEMENT,
            provenance=EvidenceProvenance(source_id="mail.eml", quote=f"[{tpl}] Received, acknowledgement only, not an approval."),
        )
        return base_data + [base_log, ack], [], Verdict.INCONCLUSIVE

    if ftype == "conditional_consent":
        cond = EvidenceAtom(
            entity_id=ent_id, attribute="approval", value="conditional_consent",
            source_id="mail.eml", aspect="PROOF",
            evidence_type=EvidenceType.ASSERTION, speech_act=SpeechAct.CONDITIONAL_CONSENT,
            provenance=EvidenceProvenance(source_id="mail.eml", quote=f"[{tpl}] Happy for this to go ahead once compensating controls are in place."),
        )
        return base_data + [base_log, cond], [], Verdict.INCONCLUSIVE

    if ftype == "expired_exception":
        late = [
            EvidenceAtom(
                entity_id=ent_id, attribute="discovered_at", value="2026-10-01",
                source_id="db", aspect="DATA",
                provenance=EvidenceProvenance(source_id="db", table_name="records", primary_key=ent_id),
            ),
            EvidenceAtom(
                entity_id=ent_id, attribute="status", value="OPEN",
                source_id="db", aspect="DATA",
                provenance=EvidenceProvenance(source_id="db", table_name="records", primary_key=ent_id),
            ),
            EvidenceAtom(
                entity_id=ent_id, attribute="exception_expires_at", value="2026-10-15",
                source_id="db", aspect="DATA",
                provenance=EvidenceProvenance(source_id="db", table_name="records", primary_key=ent_id),
            ),
            valid_proof,
            base_log,
        ]
        return late, [], Verdict.FAIL

    if ftype == "late_remediation":
        late = [
            EvidenceAtom(
                entity_id=ent_id, attribute="discovered_at", value="2026-10-01",
                source_id="db", aspect="DATA",
                provenance=EvidenceProvenance(source_id="db", table_name="records", primary_key=ent_id),
            ),
            EvidenceAtom(
                entity_id=ent_id, attribute="status", value="OPEN",
                source_id="db", aspect="DATA",
                provenance=EvidenceProvenance(source_id="db", table_name="records", primary_key=ent_id),
            ),
            base_log,
        ]
        return late, [], Verdict.FAIL

    if ftype == "closed_without_validation_partial":
        abs_log = EvidenceAtom(
            entity_id=ent_id, attribute="validation_evidence", value="not_found",
            source_id="scan.log", aspect="LOG",
            evidence_type=EvidenceType.ABSENCE_ASSERTION,
            provenance=EvidenceProvenance(source_id="scan.log", line_number=5),
        )
        cov = SourceCoverage(source_id="scan.log", entities_covered=[ent_id], completeness="partial")
        return base_data + [abs_log, valid_proof], [cov], Verdict.INCONCLUSIVE

    if ftype == "closed_without_validation_complete":
        abs_log = EvidenceAtom(
            entity_id=ent_id, attribute="validation_evidence", value="not_found",
            source_id="scan.log", aspect="LOG",
            evidence_type=EvidenceType.ABSENCE_ASSERTION,
            provenance=EvidenceProvenance(source_id="scan.log", line_number=5),
        )
        cov = SourceCoverage(
            source_id="scan.log",
            entities_covered=[ent_id],
            completeness="complete",
            exhaustively_scanned=True,
        )
        return base_data + [abs_log, valid_proof], [cov], Verdict.FAIL

    if ftype == "doc_only_paraphrase_approval":
        para_app = EvidenceAtom(
            entity_id=ent_id, attribute="approval", value="approved",
            source_id="mail.eml", aspect="PROOF",
            evidence_type=EvidenceType.ATTESTATION, speech_act=SpeechAct.APPROVAL,
            provenance=EvidenceProvenance(
                source_id="mail.eml",
                quote=f"[{tpl}] Signed off — go ahead and mark the waiver as granted for this item.",
            ),
        )
        return base_data + [base_log, para_app], [], Verdict.PASS

    if ftype == "doc_only_paraphrase_ack":
        para_ack = EvidenceAtom(
            entity_id=ent_id, attribute="approval", value="acknowledgement",
            source_id="mail.eml", aspect="PROOF",
            evidence_type=EvidenceType.ACKNOWLEDGEMENT, speech_act=SpeechAct.ACKNOWLEDGEMENT,
            provenance=EvidenceProvenance(
                source_id="mail.eml",
                quote=f"[{tpl}] Got your note on this — logged on my radar and will circle back after the sprint.",
            ),
        )
        return base_data + [base_log, para_ack], [], Verdict.INCONCLUSIVE

    if ftype == "noisy_multi_entity_distractor":
        other_ent = EvidenceAtom(
            entity_id="ENT-9999", attribute="approval", value="approved",
            source_id="mail_other.eml", aspect="PROOF",
            evidence_type=EvidenceType.ATTESTATION, speech_act=SpeechAct.APPROVAL,
            provenance=EvidenceProvenance(
                source_id="mail_other.eml",
                quote=f"[{tpl}] ENT-9999 Exception is approved, go ahead.",
            ),
        )
        target_ack = EvidenceAtom(
            entity_id=ent_id, attribute="approval", value="acknowledgement",
            source_id="mail.eml", aspect="PROOF",
            evidence_type=EvidenceType.ACKNOWLEDGEMENT, speech_act=SpeechAct.ACKNOWLEDGEMENT,
            provenance=EvidenceProvenance(
                source_id="mail.eml",
                quote=f"[{tpl}] Receipt confirmed, team is taking a look.",
            ),
        )
        return base_data + [base_log, other_ent, target_ack], [], Verdict.INCONCLUSIVE

    if ftype == "doc_only_structured_absent":
        # No structured DATA row; only document proof & log exist -> INCONCLUSIVE (missing required DATA)
        return [base_log, valid_proof], [], Verdict.INCONCLUSIVE

    # conflicting_sources
    conf_log = EvidenceAtom(
        entity_id=ent_id, attribute="status", value="OPEN",
        source_id="scan.log", aspect="LOG",
        provenance=EvidenceProvenance(source_id="scan.log", line_number=9),
    )
    return base_data + [conf_log, valid_proof], [], Verdict.INCONCLUSIVE
