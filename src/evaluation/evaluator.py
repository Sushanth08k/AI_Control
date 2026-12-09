from __future__ import annotations

import calendar
import re
from datetime import datetime, timedelta, timezone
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
    temporal_trace: List[str] = Field(default_factory=list)
    explanation_text: str = ""
    faithfulness: Optional[FaithfulnessReport] = None
    sensitivity: Optional[SensitivityReport] = None


def _parse_date(s: Optional[str]) -> Optional[datetime]:
    if not s:
        return None
    try:
        parsed = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if parsed.tzinfo is not None:
            return parsed.astimezone(timezone.utc).replace(tzinfo=None)
        return parsed
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def _add_threshold_duration(start: datetime, threshold) -> Optional[datetime]:
    if threshold.calendar_type == "business":
        return None
    amount = threshold.duration_value if threshold.duration_value is not None else threshold.value
    unit = threshold.calendar_unit or "day"
    if unit == "year":
        years = int(amount)
        target_year = start.year + years
        day = min(start.day, calendar.monthrange(target_year, start.month)[1])
        return start.replace(year=target_year, day=day)
    if unit == "month":
        months = int(amount)
        month_index = start.month - 1 + months
        target_year = start.year + month_index // 12
        target_month = month_index % 12 + 1
        day = min(start.day, calendar.monthrange(target_year, target_month)[1])
        return start.replace(year=target_year, month=target_month, day=day)
    multiplier = {"hour": 1 / 24.0, "day": 1.0, "week": 7.0}.get(unit)
    if multiplier is None:
        return None
    return start + timedelta(days=amount * multiplier)


def _actor_role_matches(actor_role: Optional[str], required_role: Optional[str]) -> bool:
    if not required_role:
        return True
    if not actor_role:
        return False
    normalize = lambda value: re.sub(r"\s+", " ", value.strip().casefold())
    return normalize(actor_role) == normalize(required_role)


STATEFUL_CONFLICT_ATTRIBUTES = {
    "status",
    "remediation_verified",
    "legal_hold",
    "exception_status",
    "exception_approved_by",
    "exception_expires_at",
    "checksum_match",
    "transferred_count",
}


def _resolve_conflicting_atoms(
    atoms: List[EvidenceAtom],
    value_getter,
) -> Optional[List[EvidenceAtom]]:
    scopes = {atom.provenance.scope_id for atom in atoms if atom.provenance.scope_id}
    if len(scopes) > 1:
        return None

    if all(atom.provenance.authority_level is not None for atom in atoms):
        highest = max(atom.provenance.authority_level for atom in atoms if atom.provenance.authority_level is not None)
        strongest = [
            atom for atom in atoms
            if atom.provenance.authority_level == highest
        ]
        strongest_values = {str(value_getter(atom)).strip().lower() for atom in strongest}
        if len(strongest_values) == 1 and len(strongest) < len(atoms):
            return strongest
        if len(strongest_values) > 1 and len(strongest) < len(atoms):
            return None

    timed = [(atom, _parse_date(atom.event_time)) for atom in atoms]
    if any(timestamp is None for _, timestamp in timed):
        return None
    latest = max(timestamp for _, timestamp in timed if timestamp is not None)
    latest_atoms = [atom for atom, timestamp in timed if timestamp == latest]
    if len({str(value_getter(atom)).strip().lower() for atom in latest_atoms}) == 1:
        return latest_atoms
    return None


def _resolve_state_conflict(atoms: List[EvidenceAtom]) -> Optional[List[EvidenceAtom]]:
    return _resolve_conflicting_atoms(atoms, lambda atom: atom.value)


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

        # 1. Resolve state evidence only when declared authority or event time is decisive.
        by_attr: Dict[str, List[EvidenceAtom]] = {}
        for a in approved:
            by_attr.setdefault(a.attribute, []).append(a)

        conflicts: List[str] = []
        conflicted_attrs: set[str] = set()
        effective_atoms = list(approved)
        for attr, attr_atoms in by_attr.items():
            vals = {str(x.value).strip().lower() for x in attr_atoms if x.evidence_type != EvidenceType.CONFLICT}
            has_abs = any(x.evidence_type == EvidenceType.ABSENCE_ASSERTION for x in attr_atoms)
            has_pos = any(x.evidence_type == EvidenceType.OBSERVATION and str(x.value).lower() not in ("not_found", "missing", "none") for x in attr_atoms)
            if (len(vals) > 1 and attr in STATEFUL_CONFLICT_ATTRIBUTES) or (has_abs and has_pos):
                resolved = (
                    _resolve_state_conflict(attr_atoms)
                    if len(vals) > 1 and attr in STATEFUL_CONFLICT_ATTRIBUTES
                    else None
                )
                if resolved is not None:
                    effective_atoms = [atom for atom in effective_atoms if atom.attribute != attr] + resolved
                    continue
                conflicted_attrs.add(attr)
                conflicts.append(
                    f"Conflict on '{attr}' for {entity_id}: "
                    + ", ".join(f"{x.source_id}={x.value}" for x in attr_atoms)
                )
        approved = effective_atoms

        # 2. Check exception defeaters
        defeater_valid = False
        if ir.defeaters:
            defeater_valid = self._check_defeaters(ir.defeaters, approved, as_of)

        # 3. Evaluate each IRAtom / Aspect
        atom_results: List[EvaluatedAtom] = []
        aspect_statuses: Dict[str, str] = {}
        temporal_trace: List[str] = []

        for ir_atom in ir.atoms:
            asp = ir_atom.aspect
            asp_atoms = [a for a in approved if a.aspect == asp]

            if asp in ("PROOF", "ATTESTATION"):
                ev_res = self._eval_proof_aspect(
                    ir_atom.atom_id,
                    asp,
                    asp_atoms,
                    ir.normalized.source_requirement.approval_requirement,
                )
            elif asp == "PROCEDURE":
                ev_res = self._eval_procedure_aspect(ir_atom.atom_id, asp, asp_atoms)
            elif asp == "LOG":
                ev_res = self._eval_log_aspect(
                    ir_atom,
                    entity_id,
                    asp_atoms,
                    conflicted_attrs,
                    approved,
                    as_of,
                )
            else:
                ev_res = self._eval_data_aspect(
                    ir_atom,
                    entity_id,
                    asp_atoms,
                    as_of,
                    conflicted_attrs,
                    temporal_trace,
                )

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
            temporal_trace=temporal_trace,
        )

    def _eval_proof_aspect(
        self,
        atom_id: str,
        aspect: str,
        asp_atoms: List[EvidenceAtom],
        required_approver_role: Optional[str] = None,
    ) -> EvaluatedAtom:
        if not asp_atoms:
            return EvaluatedAtom(
                atom_id=atom_id,
                aspect=aspect,
                status=AtomStatus.UNKNOWN,
                explanation=f"No {aspect} evidence found.",
            )
        approvals = [
            atom
            for atom in asp_atoms
            if atom.speech_act == SpeechAct.APPROVAL
            and _actor_role_matches(atom.provenance.actor_role, required_approver_role)
        ]
        denials = [
            atom
            for atom in asp_atoms
            if atom.speech_act == SpeechAct.DENIAL
            and _actor_role_matches(atom.provenance.actor_role, required_approver_role)
        ]
        unverified_decisions = [
            atom
            for atom in asp_atoms
            if atom.speech_act in (SpeechAct.APPROVAL, SpeechAct.DENIAL)
            and atom not in approvals
            and atom not in denials
        ]
        if unverified_decisions and not approvals and not denials:
            return EvaluatedAtom(
                atom_id=atom_id,
                aspect=aspect,
                status=AtomStatus.UNKNOWN,
                evidence_atom_ids=[atom.atom_id for atom in unverified_decisions],
                explanation=(
                    "Approval/denial text was found, but the required approver role "
                    "is not established by the source provenance."
                ),
            )
        if approvals and denials:
            resolved = _resolve_conflicting_atoms(
                approvals + denials,
                lambda atom: atom.speech_act.value,
            )
            if resolved:
                winner = resolved[0].speech_act
                if winner == SpeechAct.APPROVAL:
                    return EvaluatedAtom(
                        atom_id=atom_id,
                        aspect=aspect,
                        status=AtomStatus.SATISFIED,
                        evidence_atom_ids=[atom.atom_id for atom in resolved],
                        explanation=(
                            "Approval evidence is later or explicitly more authoritative "
                            "than the conflicting denial."
                        ),
                    )
                if winner == SpeechAct.DENIAL:
                    return EvaluatedAtom(
                        atom_id=atom_id,
                        aspect=aspect,
                        status=AtomStatus.VIOLATED,
                        evidence_atom_ids=[atom.atom_id for atom in resolved],
                        explanation=(
                            "Denial evidence is later or explicitly more authoritative "
                            "than the conflicting approval."
                        ),
                    )
            return EvaluatedAtom(
                atom_id=atom_id,
                aspect=aspect,
                status=AtomStatus.CONFLICT,
                evidence_atom_ids=[a.atom_id for a in approvals + denials],
                explanation="Approval and denial evidence conflict; authority or chronology is not decisive.",
            )
        if denials:
            return EvaluatedAtom(
                atom_id=atom_id,
                aspect=aspect,
                status=AtomStatus.VIOLATED,
                evidence_atom_ids=[a.atom_id for a in denials],
                explanation=f"Explicit denial found in {denials[0].source_id}.",
            )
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
            status=AtomStatus.UNKNOWN,
            evidence_atom_ids=[a.atom_id for a in asp_atoms],
            explanation=f"No explicit approval found in {aspect} evidence.",
        )

    def _eval_procedure_aspect(
        self,
        atom_id: str,
        aspect: str,
        asp_atoms: List[EvidenceAtom],
    ) -> EvaluatedAtom:
        procedures = [
            atom
            for atom in asp_atoms
            if atom.source_role.value == "procedure"
        ]
        return EvaluatedAtom(
            atom_id=atom_id,
            aspect=aspect,
            status=AtomStatus.SATISFIED if procedures else AtomStatus.UNKNOWN,
            evidence_atom_ids=[atom.atom_id for atom in procedures],
            explanation=(
                "A documented procedure was found; this does not establish that it was executed."
                if procedures
                else "No procedure evidence found."
            ),
        )

    def _eval_log_aspect(
        self,
        ir_atom,
        entity_id: str,
        asp_atoms: List[EvidenceAtom],
        conflicted_attrs: set[str],
        all_atoms: List[EvidenceAtom],
        as_of: str,
    ) -> EvaluatedAtom:
        atom_id = ir_atom.atom_id
        aspect = ir_atom.aspect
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
            data_start = next(
                (
                    _parse_date(str(atom.value)).date().isoformat()
                    for atom in all_atoms
                    if atom.attribute == "discovered_at" and _parse_date(str(atom.value))
                ),
                None,
            )
            required_end = _parse_date(as_of)
            violating_atoms: List[EvidenceAtom] = []
            for atom in abs_atoms:
                atom_time = _parse_date(atom.event_time)
                required_start = data_start or (
                    atom_time.date().isoformat() if atom_time else None
                )
                required_start_dt = _parse_date(required_start)
                if (
                    not required_start
                    or not required_end
                    or not required_start_dt
                    or required_start_dt > required_end
                ):
                    continue
                if self.coverage.absence_means_violated(
                    atom.source_id,
                    entity_id,
                    required_time_start=required_start,
                    required_time_end=required_end.date().isoformat(),
                    required_scope=ir_atom.subject,
                    event_type=atom.attribute,
                ):
                    violating_atoms.append(atom)
            if violating_atoms:
                src_id = violating_atoms[0].source_id
                return EvaluatedAtom(
                    atom_id=atom_id,
                    aspect=aspect,
                    status=AtomStatus.VIOLATED,
                    evidence_atom_ids=[a.atom_id for a in violating_atoms],
                    explanation=f"Absence assertion '{violating_atoms[0].attribute}={violating_atoms[0].value}' in verified source coverage {src_id}.",
                )
            return EvaluatedAtom(
                atom_id=atom_id,
                aspect=aspect,
                status=AtomStatus.UNKNOWN,
                evidence_atom_ids=[a.atom_id for a in abs_atoms],
                explanation=(
                    f"Absence assertion '{abs_atoms[0].attribute}={abs_atoms[0].value}' "
                    f"without verified source coverage for {abs_atoms[0].source_id}."
                ),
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
        temporal_trace: List[str],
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

        absence_atoms = [
            atom
            for atom in asp_atoms
            if atom.evidence_type == EvidenceType.ABSENCE_ASSERTION
        ]
        if absence_atoms:
            required_end = as_of if ir_atom.threshold or ir_atom.thresholds or ir_atom.temporal_window else None
            verified_absence = [
                atom
                for atom in absence_atoms
                if self.coverage.absence_means_violated(
                    atom.source_id,
                    entity_id,
                    required_time_start=required_end,
                    required_time_end=required_end,
                    required_scope=ir_atom.subject,
                    event_type=atom.attribute,
                )
            ]
            if verified_absence:
                return EvaluatedAtom(
                    atom_id=ir_atom.atom_id,
                    aspect=ir_atom.aspect,
                    status=AtomStatus.VIOLATED,
                    evidence_atom_ids=[atom.atom_id for atom in verified_absence],
                    explanation=(
                        f"No matching record exists in verified source coverage "
                        f"{verified_absence[0].source_id}."
                    ),
                )
            return EvaluatedAtom(
                atom_id=ir_atom.atom_id,
                aspect=ir_atom.aspect,
                status=AtomStatus.UNKNOWN,
                evidence_atom_ids=[atom.atom_id for atom in absence_atoms],
                explanation=(
                    f"No matching record was returned, but source/entity/scope/time coverage "
                    f"is not verified for {absence_atoms[0].source_id}."
                ),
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

        thresholds = ir_atom.thresholds or ([ir_atom.threshold] if ir_atom.threshold else [])
        temporal_statuses: List[AtomStatus] = []
        for threshold in thresholds:
            if threshold.op == "<=":
                disc = _parse_date(str(attr_map["discovered_at"].value)) if "discovered_at" in attr_map else None
                patched_value = attr_map.get("patched_at")
                patched = _parse_date(str(patched_value.value)) if patched_value and patched_value.value else None
                if not disc or not as_of_dt:
                    temporal_trace.append(
                        f"{ir_atom.atom_id}: cannot evaluate {threshold.source_text!r}; "
                        "discovered_at or as_of is missing/invalid."
                    )
                    return EvaluatedAtom(
                        atom_id=ir_atom.atom_id,
                        aspect=ir_atom.aspect,
                        status=AtomStatus.UNKNOWN,
                        evidence_atom_ids=[a.atom_id for a in asp_atoms],
                        explanation="Missing valid discovery date or evaluation date for the SLA.",
                    )
                if status_val in ("CLOSED", "RESOLVED", "PATCHED") and not patched:
                    temporal_trace.append(
                        f"{ir_atom.atom_id}: closed status has no valid patched_at date."
                    )
                    return EvaluatedAtom(
                        atom_id=ir_atom.atom_id,
                        aspect=ir_atom.aspect,
                        status=AtomStatus.UNKNOWN,
                        evidence_atom_ids=[a.atom_id for a in asp_atoms],
                        explanation="Closed status lacks a valid remediation date.",
                    )
                end_dt = patched if patched else as_of_dt
                due_dt = _add_threshold_duration(disc, threshold)
                if due_dt is None:
                    temporal_trace.append(
                        f"{ir_atom.atom_id}: unsupported {threshold.calendar_type} duration "
                        f"{threshold.source_text!r}; no calendar was applied."
                    )
                    return EvaluatedAtom(
                        atom_id=ir_atom.atom_id,
                        aspect=ir_atom.aspect,
                        status=AtomStatus.UNKNOWN,
                        evidence_atom_ids=[a.atom_id for a in asp_atoms],
                        explanation=f"Cannot evaluate unsupported {threshold.calendar_type} duration.",
                    )
                if end_dt < disc:
                    temporal_trace.append(
                        f"{ir_atom.atom_id}: observation date {end_dt.date()} precedes discovery {disc.date()}."
                    )
                    return EvaluatedAtom(
                        atom_id=ir_atom.atom_id,
                        aspect=ir_atom.aspect,
                        status=AtomStatus.UNKNOWN,
                        evidence_atom_ids=[a.atom_id for a in asp_atoms],
                        explanation="Remediation or evaluation date precedes discovery date.",
                    )
                temporal_trace.append(
                    f"{ir_atom.atom_id}: SLA starts {disc.date()}, due {due_dt.date()}, "
                    f"evaluated through {end_dt.date()} (calendar {threshold.calendar_unit or 'days'})."
                )
                temporal_statuses.append(
                    AtomStatus.VIOLATED if end_dt > due_dt else AtomStatus.SATISFIED
                )

            elif threshold.op == ">=":
                tier_value = attr_map.get("storage_tier") or attr_map.get("tier")
                if threshold.tier and (
                    not tier_value
                    or str(tier_value.value).strip().lower() != threshold.tier.lower()
                ):
                    temporal_trace.append(
                        f"{ir_atom.atom_id}: cannot apply {threshold.tier} retention threshold; "
                        "matching storage-tier evidence is missing."
                    )
                    return EvaluatedAtom(
                        atom_id=ir_atom.atom_id,
                        aspect=ir_atom.aspect,
                        status=AtomStatus.UNKNOWN,
                        evidence_atom_ids=[a.atom_id for a in asp_atoms],
                        explanation=f"Missing storage-tier evidence for {threshold.tier} retention.",
                    )

                start_names = [
                    ir_atom.temporal_window.strip().lower()
                    if ir_atom.temporal_window
                    else "",
                    "retention_start_date",
                    "txn_date",
                    "created_at",
                    "record_date",
                ]
                start_atom = next(
                    (attr_map[name] for name in start_names if name in attr_map),
                    None,
                )
                start_dt = _parse_date(str(start_atom.value)) if start_atom else None
                if not start_dt or not as_of_dt:
                    temporal_trace.append(
                        f"{ir_atom.atom_id}: cannot evaluate retention {threshold.source_text!r}; "
                        "retention start or as_of is missing/invalid."
                    )
                    return EvaluatedAtom(
                        atom_id=ir_atom.atom_id,
                        aspect=ir_atom.aspect,
                        status=AtomStatus.UNKNOWN,
                        evidence_atom_ids=[a.atom_id for a in asp_atoms],
                        explanation="Missing valid retention start date or evaluation date.",
                    )
                due_dt = _add_threshold_duration(start_dt, threshold)
                if due_dt is None:
                    temporal_trace.append(
                        f"{ir_atom.atom_id}: unsupported {threshold.calendar_type} retention "
                        f"duration {threshold.source_text!r}."
                    )
                    return EvaluatedAtom(
                        atom_id=ir_atom.atom_id,
                        aspect=ir_atom.aspect,
                        status=AtomStatus.UNKNOWN,
                        evidence_atom_ids=[a.atom_id for a in asp_atoms],
                        explanation=f"Cannot evaluate unsupported {threshold.calendar_type} retention duration.",
                    )
                temporal_trace.append(
                    f"{ir_atom.atom_id}: retention starts {start_dt.date()}, minimum date "
                    f"{due_dt.date()}, evaluated as of {as_of_dt.date()}."
                )
                if as_of_dt < start_dt:
                    return EvaluatedAtom(
                        atom_id=ir_atom.atom_id,
                        aspect=ir_atom.aspect,
                        status=AtomStatus.UNKNOWN,
                        evidence_atom_ids=[a.atom_id for a in asp_atoms],
                        explanation="Evaluation date precedes the retention start date.",
                    )
                if as_of_dt < due_dt:
                    return EvaluatedAtom(
                        atom_id=ir_atom.atom_id,
                        aspect=ir_atom.aspect,
                        status=AtomStatus.UNKNOWN,
                        evidence_atom_ids=[a.atom_id for a in asp_atoms],
                        explanation=(
                            f"Record is present but has not yet reached the minimum retention date "
                            f"{due_dt.date()}."
                        ),
                    )
                temporal_statuses.append(AtomStatus.SATISFIED)

        if AtomStatus.VIOLATED in temporal_statuses:
            return EvaluatedAtom(
                atom_id=ir_atom.atom_id,
                aspect=ir_atom.aspect,
                status=AtomStatus.VIOLATED,
                evidence_atom_ids=[a.atom_id for a in asp_atoms],
                explanation="One or more temporal requirements were not met.",
            )
        if temporal_statuses:
            return EvaluatedAtom(
                atom_id=ir_atom.atom_id,
                aspect=ir_atom.aspect,
                status=AtomStatus.SATISFIED,
                evidence_atom_ids=[a.atom_id for a in asp_atoms],
                explanation="All evaluated temporal requirements were met.",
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
        as_of_dt = _parse_date(as_of)
        attr_map = {a.attribute: str(a.value) for a in approved}
        for d in defeaters:
            approvals = [
                atom
                for atom in approved
                if atom.speech_act == SpeechAct.APPROVAL
                and _actor_role_matches(atom.provenance.actor_role, d.required_approver_role)
            ]
            if not approvals:
                continue
            required_fields = set(d.required_fields)
            if "approver" in required_fields and not any(
                atom.provenance.actor or atom.provenance.actor_role or "exception_approved_by" in attr_map
                for atom in approvals
            ):
                continue
            if "approval_date" in required_fields and not any(
                atom.event_time
                or "approval_date" in attr_map
                or "approved_at" in attr_map
                for atom in approvals
            ):
                continue
            expiry_value = attr_map.get("exception_expires_at") or attr_map.get("expiry")
            expiry_dt = _parse_date(expiry_value) if expiry_value else None
            if "expiry" in required_fields and not expiry_dt:
                continue
            if d.must_be_unexpired:
                if not expiry_dt or not as_of_dt or expiry_dt < as_of_dt:
                    continue
            if "finding" in required_fields and not any(
                atom.attribute in ("finding_id", "vulnerability_id")
                or atom.provenance.source_entity_id
                or atom.provenance.primary_key
                for atom in approved
            ):
                continue
            if "justification" in required_fields and not any(
                atom.attribute in ("justification", "exception_reason") and str(atom.value).strip()
                for atom in approved
            ):
                continue
            if "compensating" in required_fields and not any(
                atom.attribute in ("compensating_controls", "compensating_control")
                for atom in approved
            ):
                continue
            return True
        return False
