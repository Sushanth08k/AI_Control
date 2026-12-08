from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional
from pydantic import BaseModel, Field

from .aspects import AspectCoverageEntry
from .coverage import CoverageRegistry
from .evidence import EvidenceAtom, EvidenceType, SpeechAct
from .ir import ExceptionDefeater, RequirementIR


class AtomStatus(str, Enum):
    SATISFIED = "SATISFIED"
    VIOLATED = "VIOLATED"
    UNKNOWN = "UNKNOWN"
    CONFLICT = "CONFLICT"


class Verdict(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    INCONCLUSIVE = "INCONCLUSIVE"
    NON_EVALUABLE = "NON_EVALUABLE"


class EvaluatedAtom(BaseModel):
    atom_id: str
    aspect: str
    status: AtomStatus
    evidence_atom_ids: List[str] = Field(default_factory=list)
    explanation: str = ""


class FaithfulnessReport(BaseModel):
    sufficiency_passed: bool = False
    necessity_passed: bool = False
    only_core_verdict: Verdict = Verdict.INCONCLUSIVE
    without_core_verdict: Verdict = Verdict.INCONCLUSIVE


class SensitivityReport(BaseModel):
    label: str = "robust"  # robust | extraction_sensitive
    decisive_uncertain_fields: List[str] = Field(default_factory=list)
    alternative_verdicts: List[str] = Field(default_factory=list)


class EvaluationResult(BaseModel):
    requirement_id: str
    entity_id: str
    verdict: Verdict
    as_of: str
    atom_results: List[EvaluatedAtom] = Field(default_factory=list)
    aspect_coverage: List[AspectCoverageEntry] = Field(default_factory=list)
    conflicts: List[str] = Field(default_factory=list)
    defeater_valid: bool = False
    minimal_core_atom_ids: List[str] = Field(default_factory=list)
    counterfactual_flip_set: List[str] = Field(default_factory=list)
    evidence_requests: List[str] = Field(default_factory=list)
    explanation_text: str = ""
    faithfulness: Optional[FaithfulnessReport] = None
    sensitivity: Optional[SensitivityReport] = None


def _parse_date(s: Optional[str]) -> Optional[datetime]:
    if not s:
        return None
    for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s[:19], fmt)
        except ValueError:
            continue
    return None


class ControlEvaluator:
    """Layer 6: Deterministic Strong-Kleene Adjudicator over critic-approved EvidenceAtoms."""

    def __init__(self, coverage: Optional[CoverageRegistry] = None) -> None:
        self.coverage = coverage or CoverageRegistry()

    def evaluate(
        self,
        ir: RequirementIR,
        entity_id: str,
        atoms: List[EvidenceAtom],
        as_of: str = "2026-12-01",
    ) -> EvaluationResult:
        if not ir.normalized.is_evaluable:
            return EvaluationResult(
                requirement_id=ir.requirement_id,
                entity_id=entity_id,
                verdict=Verdict.NON_EVALUABLE,
                as_of=as_of,
                explanation_text=ir.normalized.non_evaluable_reason or "Requirement is non-evaluable.",
            )

        approved = [a for a in atoms if a.approved_by_critic and (a.entity_id == entity_id or a.entity_id == "*")]

        # 1. Detect cross-aspect/cross-source conflicts on same entity+attribute
        by_attr: Dict[str, List[EvidenceAtom]] = {}
        for a in approved:
            by_attr.setdefault(a.attribute, []).append(a)

        conflicts: List[str] = []
        conflicted_attrs: set[str] = set()
        for attr, attr_atoms in by_attr.items():
            vals = {str(x.value).strip().lower() for x in attr_atoms if x.evidence_type != EvidenceType.CONFLICT}
            has_abs = any(x.evidence_type == EvidenceType.ABSENCE_ASSERTION for x in attr_atoms)
            has_pos = any(x.evidence_type == EvidenceType.OBSERVATION and str(x.value).lower() not in ("not_found", "missing", "none") for x in attr_atoms)
            if (len(vals) > 1 and attr in ("status", "remediation_verified", "legal_hold")) or (has_abs and has_pos):
                conflicted_attrs.add(attr)
                conflicts.append(
                    f"Conflict on '{attr}' for {entity_id}: "
                    + ", ".join(f"{x.source_id}={x.value}" for x in attr_atoms)
                )

        # 2. Check exception defeaters
        defeater_valid = False
        if ir.defeaters:
            defeater_valid = self._check_defeaters(ir.defeaters, approved, as_of)

        # 3. Evaluate each IRAtom / Aspect
        atom_results: List[EvaluatedAtom] = []
        aspect_statuses: Dict[str, str] = {}

        for ir_atom in ir.atoms:
            asp = ir_atom.aspect
            asp_atoms = [a for a in approved if a.aspect == asp]

            if asp in ("PROOF", "ATTESTATION"):
                ev_res = self._eval_proof_aspect(ir_atom.atom_id, asp, asp_atoms)
            elif asp == "LOG":
                ev_res = self._eval_log_aspect(ir_atom.atom_id, asp, entity_id, asp_atoms, conflicted_attrs)
            else:
                ev_res = self._eval_data_aspect(ir_atom, entity_id, asp_atoms, as_of, conflicted_attrs)

            atom_results.append(ev_res)
            # Aggregate per-aspect status (VIOLATED > CONFLICT > UNKNOWN > SATISFIED)
            prev = aspect_statuses.get(asp)
            if prev is None:
                aspect_statuses[asp] = ev_res.status.value
            elif AtomStatus.VIOLATED.value in (prev, ev_res.status.value):
                aspect_statuses[asp] = AtomStatus.VIOLATED.value
            elif AtomStatus.CONFLICT.value in (prev, ev_res.status.value):
                aspect_statuses[asp] = AtomStatus.CONFLICT.value
            elif AtomStatus.UNKNOWN.value in (prev, ev_res.status.value):
                aspect_statuses[asp] = AtomStatus.UNKNOWN.value

        # Build aspect coverage table
        aspect_cov: List[AspectCoverageEntry] = []
        for need in ir.aspect_needs:
            st = aspect_statuses.get(need.aspect, "UNKNOWN")
            rel_atoms = [r for r in atom_results if r.aspect == need.aspect]
            aspect_cov.append(
                AspectCoverageEntry(
                    aspect=need.aspect,
                    role=need.role,
                    status=st,  # type: ignore[arg-type]
                    atom_ids=[r.atom_id for r in rel_atoms],
                    details="; ".join(r.explanation for r in rel_atoms),
                )
            )

        # 4. Strong Kleene Verdict Aggregation (only required aspects block PASS when UNKNOWN;
        #    however, an explicit ABSENCE_ASSERTION in a partial/unknown source always blocks PASS,
        #    and exception defeaters only excuse DATA SLA violations, not LOG absence violations)
        req_aspects = set(ir.sufficiency_profile.required_aspects)
        has_data_violation = any(r.status == AtomStatus.VIOLATED and r.aspect == "DATA" for r in atom_results)
        has_non_data_violation = any(r.status == AtomStatus.VIOLATED and r.aspect != "DATA" for r in atom_results)
        has_conflict = bool(conflicts) or any(r.status == AtomStatus.CONFLICT for r in atom_results)
        has_absence_unknown = any(
            a.evidence_type == EvidenceType.ABSENCE_ASSERTION for a in approved
        ) and any(r.status == AtomStatus.UNKNOWN for r in atom_results)
        has_required_unknown = has_absence_unknown or any(
            r.status == AtomStatus.UNKNOWN and (not req_aspects or r.aspect in req_aspects)
            for r in atom_results
        )

        if has_non_data_violation or (has_data_violation and not defeater_valid):
            verdict = Verdict.FAIL
        elif has_conflict:
            verdict = Verdict.INCONCLUSIVE
        elif not has_required_unknown and not has_non_data_violation and not has_data_violation and ir.sufficiency_profile.is_satisfied(aspect_statuses):
            verdict = Verdict.PASS
        else:
            verdict = Verdict.INCONCLUSIVE

        return EvaluationResult(
            requirement_id=ir.requirement_id,
            entity_id=entity_id,
            verdict=verdict,
            as_of=as_of,
            atom_results=atom_results,
            aspect_coverage=aspect_cov,
            conflicts=conflicts,
            defeater_valid=defeater_valid,
        )

    def _eval_proof_aspect(self, atom_id: str, aspect: str, asp_atoms: List[EvidenceAtom]) -> EvaluatedAtom:
        if not asp_atoms:
            return EvaluatedAtom(
                atom_id=atom_id,
                aspect=aspect,
                status=AtomStatus.UNKNOWN,
                explanation=f"No {aspect} evidence found.",
            )
        approvals = [a for a in asp_atoms if a.speech_act == SpeechAct.APPROVAL]
        if approvals:
            return EvaluatedAtom(
                atom_id=atom_id,
                aspect=aspect,
                status=AtomStatus.SATISFIED,
                evidence_atom_ids=[a.atom_id for a in approvals],
                explanation=f"Explicit approval found in {approvals[0].source_id}.",
            )
        acks = [a for a in asp_atoms if a.speech_act in (SpeechAct.ACKNOWLEDGEMENT, SpeechAct.CONDITIONAL_CONSENT, SpeechAct.REQUEST)]
        if acks:
            return EvaluatedAtom(
                atom_id=atom_id,
                aspect=aspect,
                status=AtomStatus.UNKNOWN,
                evidence_atom_ids=[a.atom_id for a in acks],
                explanation=f"Found {acks[0].speech_act.value} in {acks[0].source_id}, which is NOT a valid approval.",
            )
        return EvaluatedAtom(
            atom_id=atom_id,
            aspect=aspect,
            status=AtomStatus.SATISFIED,
            evidence_atom_ids=[a.atom_id for a in asp_atoms],
            explanation=f"Supporting {aspect} evidence present.",
        )

    def _eval_log_aspect(
        self,
        atom_id: str,
        aspect: str,
        entity_id: str,
        asp_atoms: List[EvidenceAtom],
        conflicted_attrs: set[str],
    ) -> EvaluatedAtom:
        if not asp_atoms:
            return EvaluatedAtom(
                atom_id=atom_id,
                aspect=aspect,
                status=AtomStatus.UNKNOWN,
                explanation="No LOG evidence found.",
            )
        if any(a.attribute in conflicted_attrs for a in asp_atoms):
            return EvaluatedAtom(
                atom_id=atom_id,
                aspect=aspect,
                status=AtomStatus.CONFLICT,
                evidence_atom_ids=[a.atom_id for a in asp_atoms],
                explanation="LOG evidence conflicts with another source.",
            )
        abs_atoms = [a for a in asp_atoms if a.evidence_type == EvidenceType.ABSENCE_ASSERTION]
        if abs_atoms:
            src_id = abs_atoms[0].source_id
            if self.coverage.absence_means_violated(src_id, entity_id):
                return EvaluatedAtom(
                    atom_id=atom_id,
                    aspect=aspect,
                    status=AtomStatus.VIOLATED,
                    evidence_atom_ids=[a.atom_id for a in abs_atoms],
                    explanation=f"Absence assertion '{abs_atoms[0].attribute}={abs_atoms[0].value}' in complete source {src_id}.",
                )
            return EvaluatedAtom(
                atom_id=atom_id,
                aspect=aspect,
                status=AtomStatus.UNKNOWN,
                evidence_atom_ids=[a.atom_id for a in abs_atoms],
                explanation=f"Absence assertion '{abs_atoms[0].attribute}={abs_atoms[0].value}' in partial/unknown coverage source {src_id}.",
            )
        return EvaluatedAtom(
            atom_id=atom_id,
            aspect=aspect,
            status=AtomStatus.SATISFIED,
            evidence_atom_ids=[a.atom_id for a in asp_atoms],
            explanation="LOG observations satisfied.",
        )

    def _eval_data_aspect(
        self,
        ir_atom,
        entity_id: str,
        asp_atoms: List[EvidenceAtom],
        as_of: str,
        conflicted_attrs: set[str],
    ) -> EvaluatedAtom:
        if not asp_atoms:
            return EvaluatedAtom(
                atom_id=ir_atom.atom_id,
                aspect=ir_atom.aspect,
                status=AtomStatus.UNKNOWN,
                explanation="No DATA records found for entity.",
            )
        if any(a.attribute in conflicted_attrs for a in asp_atoms):
            return EvaluatedAtom(
                atom_id=ir_atom.atom_id,
                aspect=ir_atom.aspect,
                status=AtomStatus.CONFLICT,
                evidence_atom_ids=[a.atom_id for a in asp_atoms],
                explanation="DATA record conflicts with another source.",
            )

        attr_map = {a.attribute: a for a in asp_atoms}
        as_of_dt = _parse_date(as_of)
        status_val = str(attr_map["status"].value).upper() if "status" in attr_map else ""

        # Check expired exception on an open item
        if "exception_expires_at" in attr_map and attr_map["exception_expires_at"].value:
            exp_dt = _parse_date(str(attr_map["exception_expires_at"].value))
            if exp_dt and as_of_dt and exp_dt < as_of_dt and status_val in ("OPEN", "IN_PROGRESS", "IN PROGRESS", ""):
                return EvaluatedAtom(
                    atom_id=ir_atom.atom_id,
                    aspect=ir_atom.aspect,
                    status=AtomStatus.VIOLATED,
                    evidence_atom_ids=[a.atom_id for a in asp_atoms],
                    explanation=f"Exception expired on {attr_map['exception_expires_at'].value} (< {as_of}) while status={status_val or 'OPEN'}.",
                )

        # Temporal SLA / remediation check when threshold (<= N days) and discovered_at exist
        if ir_atom.threshold and ir_atom.threshold.op == "<=":
            disc = _parse_date(str(attr_map["discovered_at"].value)) if "discovered_at" in attr_map else None
            patched = _parse_date(str(attr_map["patched_at"].value)) if ("patched_at" in attr_map and attr_map["patched_at"].value) else None

            if disc and as_of_dt:
                end_dt = patched if patched else as_of_dt
                age_days = (end_dt - disc).days
                if age_days > ir_atom.threshold.value and status_val in ("OPEN", "IN_PROGRESS", "IN PROGRESS", ""):
                    return EvaluatedAtom(
                        atom_id=ir_atom.atom_id,
                        aspect=ir_atom.aspect,
                        status=AtomStatus.VIOLATED,
                        evidence_atom_ids=[a.atom_id for a in asp_atoms],
                        explanation=f"Age {age_days} days exceeds SLA threshold <= {ir_atom.threshold.value} days (status={status_val or 'OPEN'}).",
                    )
                if age_days <= ir_atom.threshold.value:
                    return EvaluatedAtom(
                        atom_id=ir_atom.atom_id,
                        aspect=ir_atom.aspect,
                        status=AtomStatus.SATISFIED,
                        evidence_atom_ids=[a.atom_id for a in asp_atoms],
                        explanation=f"Within SLA ({age_days} <= {ir_atom.threshold.value} days).",
                    )

        if status_val == "OPEN":
            return EvaluatedAtom(
                atom_id=ir_atom.atom_id,
                aspect=ir_atom.aspect,
                status=AtomStatus.VIOLATED,
                evidence_atom_ids=[a.atom_id for a in asp_atoms],
                explanation="Item remains OPEN without a valid closure or unexpired exception.",
            )

        return EvaluatedAtom(
            atom_id=ir_atom.atom_id,
            aspect=ir_atom.aspect,
            status=AtomStatus.SATISFIED,
            evidence_atom_ids=[a.atom_id for a in asp_atoms],
            explanation="DATA records satisfied.",
        )

    @staticmethod
    def _check_defeaters(
        defeaters: List[ExceptionDefeater],
        approved: List[EvidenceAtom],
        as_of: str,
    ) -> bool:
        approvals = [a for a in approved if a.speech_act == SpeechAct.APPROVAL]
        if not approvals:
            return False
        as_of_dt = _parse_date(as_of)
        attr_map = {a.attribute: str(a.value) for a in approved}
        for d in defeaters:
            if d.must_be_unexpired and "exception_expires_at" in attr_map:
                exp_dt = _parse_date(attr_map["exception_expires_at"])
                if exp_dt and as_of_dt and exp_dt < as_of_dt:
                    continue
            return True
        return False
