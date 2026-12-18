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


_PERIOD_UNITS = ("day", "week", "month", "quarter", "year")


def _add_months(start: datetime, months: int) -> datetime:
    index = start.month - 1 + months
    year, month = start.year + index // 12, index % 12 + 1
    return start.replace(year=year, month=month, day=min(start.day, calendar.monthrange(year, month)[1]))


def _add_interval(start: datetime, value: int, unit: str) -> Optional[datetime]:
    if unit == "hour":
        return start + timedelta(hours=value)
    if unit == "day":
        return start + timedelta(days=value)
    if unit == "week":
        return start + timedelta(weeks=value)
    if unit == "month":
        return _add_months(start, value)
    if unit == "quarter":
        return _add_months(start, 3 * value)
    if unit == "year":
        return _add_months(start, 12 * value)
    return None


def _period_start(moment: datetime, unit: str) -> datetime:
    day = moment.replace(hour=0, minute=0, second=0, microsecond=0)
    if unit == "day":
        return day
    if unit == "week":
        return day - timedelta(days=day.weekday())  # ISO week, Monday first
    if unit == "month":
        return day.replace(day=1)
    if unit == "quarter":
        return day.replace(month=3 * ((day.month - 1) // 3) + 1, day=1)
    return day.replace(month=1, day=1)


def _period_label(start: datetime, unit: str) -> str:
    if unit == "day":
        return start.date().isoformat()
    if unit == "week":
        year, week, _ = start.isocalendar()
        return f"{year}-W{week:02d}"
    if unit == "month":
        return start.strftime("%Y-%m")
    if unit == "quarter":
        return f"{start.year}-Q{(start.month - 1) // 3 + 1}"
    return str(start.year)


def _actor_role_matches(actor_role: Optional[str], required_role: Optional[str]) -> bool:
    if not required_role:
        return True
    if not actor_role:
        return False
    normalize = lambda value: re.sub(r"\s+", " ", value.strip().casefold())
    return normalize(actor_role) == normalize(required_role)


# Words that carry no action meaning when matching a requirement's action to log text.
_ACTION_STOPWORDS = {
    "must", "shall", "should", "will", "with", "within", "without", "have", "having", "been",
    "being", "such", "that", "this", "from", "into", "each", "every", "only", "also", "under",
    "than", "when", "where", "which", "their", "there",
}
_STEM_SUFFIXES = ("ations", "ation", "ions", "ion", "ments", "ment", "ing", "ed", "es", "s")


# Irregular noun forms whose suffix stripping would not meet the verb's stem.
_IRREGULAR_FORMS = {
    "retention": "retain", "destruction": "destroy", "deletion": "delete", "disposal": "dispose",
    "approval": "approve", "verification": "verify", "validation": "validate", "remediation": "remediate",
}
# Log vocabulary that records an action under another name. Kept deliberately small: each
# entry must name the same act, not merely a related one.
_ACTION_EQUIVALENTS = {
    "verify": {"checks", "hash"},  # checksum / hash verification of transferred records
}


def _stem(word: str) -> str:
    word = _IRREGULAR_FORMS.get(word, word)
    if len(word) > 5 and word.endswith(("ied", "ies")):
        return (word[:-3] + "y")[:6]
    for suffix in _STEM_SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            word = word[: -len(suffix)]
            break
    return word[:6]


def _action_stems(text: Optional[str]) -> set[str]:
    words = re.findall(r"[a-z]+", (text or "").lower())
    stems = {_stem(w) for w in words if len(w) >= 4 and w not in _ACTION_STOPWORDS}
    for stem in list(stems):
        stems |= _ACTION_EQUIVALENTS.get(stem, set())
    return stems


# Fix 3 correction: a finding's OPEN / IN_PROGRESS status or a lapsed exception is evidence
# only against a mandatory obligation to remediate, close or resolve the finding. The obligation
# is read from the requirement's extracted action and the atom predicate, never from the whole
# text, so "remediation plan", "exception request" or "report open findings" do not count.
_REMEDIATION_OBLIGATION = re.compile(
    r"\b(remediate[ds]?|remedied|remedy|resolved?|close[ds]?|patch(?:ed)?|fix(?:ed)?|address(?:ed)?)\b",
    re.IGNORECASE,
)


def _imposes_remediation_obligation(requirement, ir_atom) -> bool:
    modality = getattr(getattr(requirement, "modality", None), "value", getattr(requirement, "modality", None))
    if modality != "must":
        return False  # "may be closed only after ...", "should", prohibitions: not a duty to close
    obligation = " ".join(
        t for t in (getattr(requirement, "action", None), getattr(ir_atom, "predicate", None)) if t
    )
    return bool(_REMEDIATION_OBLIGATION.search(obligation))


def _has_deadline(requirement, ir_atom) -> bool:
    thresholds = ir_atom.thresholds or ([ir_atom.threshold] if ir_atom.threshold else [])
    return bool(getattr(requirement, "deadline", None)) or any(t.op == "<=" for t in thresholds)


# Requirements that cap how long an exception may last ("No exception may exceed 90 calendar
# days"). Their clock is the exception's own start and end, never the finding's discovery date.
_EXCEPTION_DURATION_LIMIT = re.compile(
    r"\bexceptions?\b[^.;]{0,40}?\b(exceed|last(?:s)?\s+(?:more|longer)|remain\s+in\s+(?:force|place)\s+(?:for\s+)?(?:more|longer))\b",
    re.IGNORECASE,
)
_EXCEPTION_START_ATTRIBUTES = ("exception_start_date", "exception_started_at", "exception_approved_at",
                               "exception_granted_at")


def _limits_exception_duration(requirement) -> bool:
    return bool(_EXCEPTION_DURATION_LIMIT.search(getattr(requirement, "requirement_text", "") or ""))


_SEVERITY_TIERS = ("critical", "high", "medium", "low")
_TIER = r"(?:critical|high|medium|low)"
_TIER_LIST = rf"{_TIER}(?:\s*(?:,|/|\bor\b|\band\b)\s*{_TIER})*"
_FINDING_WORDS = re.compile(r"\b(findings?|vulnerabilit\w*|severity|issues?|cves?)\b", re.IGNORECASE)
# "Critical findings", "Critical or High findings": tiers directly qualifying a finding noun.
_TIER_QUALIFIED = re.compile(rf"\b({_TIER_LIST})\s+(?:severity\s+)?(?:findings?|vulnerabilit\w*|issues?|cves?)\b",
                             re.IGNORECASE)
_TIER_ONLY = re.compile(rf"^\s*({_TIER_LIST})\s*$", re.IGNORECASE)


def _required_severity_tiers(ir: RequirementIR) -> set[str]:
    """Severity tiers a requirement is scoped to, e.g. {'critical'} for 'Critical findings ...'.

    A tier counts only when it qualifies a finding noun in the requirement's subject or scope,
    or when the extracted scope is nothing but tier names in a requirement about findings
    (table rows such as scope 'Critical'). 'Critical business services' does not count.
    """
    req = ir.normalized.source_requirement
    texts = [a.subject for a in ir.atoms if a.subject] + [req.scope or ""]
    matched: List[str] = []
    for text in texts:
        matched += [m.group(1) for m in _TIER_QUALIFIED.finditer(text)]
        only = _TIER_ONLY.match(text)
        if only and _FINDING_WORDS.search(req.requirement_text or ""):
            matched.append(only.group(1))
    return {t for m in matched for t in _SEVERITY_TIERS if re.search(rf"\b{t}\b", m, re.IGNORECASE)}


# Phrases that demand validation evidence. A passing mention ("the clock starts when a
# finding is validated") is not a demand.
_VALIDATION_RE = re.compile(
    r"\b(validation|verification)\s+(evidence|scans?|tests?)\b"
    r"|\b(must|shall|should)\s+(be\s+)?(independently\s+)?(validated|verified)\b"
    r"|\b(validated|verified)\s+by\b"
    r"|\bvalidation\s+is\s+required\b"
    r"|\bwithout\s+(validation|verification)\b",
    re.IGNORECASE,
)
_CLOSED_STATES = ("CLOSED", "RESOLVED", "PATCHED", "REMEDIATED")


def _is_false(value) -> bool:
    return str(value).strip().lower() in ("0", "false", "no", "n")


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

        approved = [
            a for a in atoms if a.approved_by_critic
            and a.entity_id in (entity_id, "*")
            and a.requirement_id in (None, ir.requirement_id)
        ]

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

        # Phase 6 fix 4: a severity-scoped requirement applies only to findings of that
        # severity. For any other finding no aspect is adjudicated (neither PASS nor FAIL).
        out_of_scope: Optional[str] = None
        out_of_scope_ids: List[str] = []
        tiers = _required_severity_tiers(ir)
        severity_atoms = [a for a in approved if a.attribute == "severity" and a.value]
        severities = {str(a.value).strip().lower() for a in severity_atoms}
        if tiers and len(severities) == 1 and not severities <= tiers:
            out_of_scope = (
                f"Not applicable: requirement covers {'/'.join(sorted(tiers))} findings; "
                f"{entity_id} has severity {severity_atoms[0].value}."
            )
            out_of_scope_ids = [a.atom_id for a in severity_atoms]
            temporal_trace.append(out_of_scope)

        for ir_atom in ir.atoms:
            asp = ir_atom.aspect
            asp_atoms = [a for a in approved if a.aspect == asp]

            if out_of_scope:
                ev_res = EvaluatedAtom(
                    atom_id=ir_atom.atom_id,
                    aspect=asp,
                    status=AtomStatus.UNKNOWN,
                    evidence_atom_ids=out_of_scope_ids,
                    explanation=out_of_scope,
                )
            elif asp in ("PROOF", "ATTESTATION"):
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
                    requirement=ir.normalized.source_requirement,
                )
            else:
                ev_res = self._eval_data_aspect(
                    ir_atom,
                    entity_id,
                    asp_atoms,
                    as_of,
                    conflicted_attrs,
                    temporal_trace,
                    requirement=ir.normalized.source_requirement,
                    frequency=ir.normalized.frequency,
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
        elif (
            (req_aspects or ir.sufficiency_profile.any_of_groups)
            and not has_required_unknown
            and not has_data_violation
            and ir.sufficiency_profile.is_satisfied(aspect_statuses)
        ):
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
        requirement=None,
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
        # A verification duty is decided by a checksum count against the transferred total,
        # never by a log line that merely mentions the action.
        if ir_atom.predicate.lower() in {"verify", "verified", "validate", "validated"}:
            matches = [a for a in asp_atoms if a.attribute == "checksum_match"]
            totals = [a for a in all_atoms if a.aspect == "DATA" and a.attribute == "transferred_count"]
            if len(matches) == len(totals) == 1:
                cited = matches + totals
                status = AtomStatus.UNKNOWN
                reason = "No supported execution check: checksum count and transferred total are not comparable."
                if all(a.evidence_type == EvidenceType.OBSERVATION and a.entity_id in (entity_id, "*")
                       and type(a.value) is int and a.value >= 0 for a in cited) and totals[0].value:
                    count, total = matches[0].value, totals[0].value
                    if count <= total:
                        status = AtomStatus.SATISFIED if count == total else AtomStatus.VIOLATED
                        reason = f"Checksum matches for {count} of {total} transferred records."
                    else:
                        reason = (f"No supported execution check: {count} checksum matches exceed "
                                  f"{total} transferred records.")
                return EvaluatedAtom(atom_id=atom_id, aspect=aspect, status=status,
                                     evidence_atom_ids=[a.atom_id for a in cited], explanation=reason)
        # Phase 6 fix 2: a log line that only names the entity is not evidence of the
        # required action. Keep only lines whose own text records that action.
        action_text = " ".join(dict.fromkeys(
            w for t in (ir_atom.predicate, getattr(requirement, "action", None)) if t for w in t.split()
        ))
        wanted = _action_stems(action_text)
        entity_re = re.compile(re.escape(entity_id), re.IGNORECASE)
        relevant: List[EvidenceAtom] = []
        for atom in asp_atoms:
            line = entity_re.sub(" ", atom.provenance.quote or f"{atom.attribute}={atom.value}")
            line_stems = {_stem(w) for w in re.findall(r"[a-z]+", line.lower()) if len(w) >= 4}
            if wanted & line_stems:
                relevant.append(atom)
        lines = sorted({
            f"{a.provenance.source_path or a.source_id}:{a.provenance.line_number}"
            for a in (relevant or asp_atoms)
        })
        if not wanted or not relevant:
            return EvaluatedAtom(
                atom_id=atom_id,
                aspect=aspect,
                status=AtomStatus.UNKNOWN,
                evidence_atom_ids=[a.atom_id for a in asp_atoms],
                explanation=(
                    f"{len(lines)} log line(s) mention {entity_id}, but none records the required "
                    f"action '{action_text or ir_atom.predicate}'."
                ),
            )
        modality = getattr(getattr(requirement, "modality", None), "value", None)
        if modality == "must_not":
            return EvaluatedAtom(
                atom_id=atom_id,
                aspect=aspect,
                status=AtomStatus.UNKNOWN,
                evidence_atom_ids=[a.atom_id for a in relevant],
                explanation=(
                    f"Log line(s) {', '.join(lines)} record the prohibited action "
                    f"'{action_text}'; human review is needed to decide whether this is a breach."
                ),
            )
        return EvaluatedAtom(
            atom_id=atom_id,
            aspect=aspect,
            status=AtomStatus.SATISFIED,
            evidence_atom_ids=[a.atom_id for a in relevant],
            explanation=f"Log line(s) {', '.join(lines)} record the required action '{action_text}'.",
        )

    def _eval_data_aspect(
        self,
        ir_atom,
        entity_id: str,
        asp_atoms: List[EvidenceAtom],
        as_of: str,
        conflicted_attrs: set[str],
        temporal_trace: List[str],
        requirement=None,
        frequency=None,
    ) -> EvaluatedAtom:
        if ir_atom.boolean_field is not None:
            return self._check_boolean(ir_atom, asp_atoms)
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

        # Phase 6 fix 5: a requirement demanding validation is decided by remediation_verified
        # and verification_evidence, never by CLOSED status alone.
        validation_result: Optional[EvaluatedAtom] = None
        requirement_text = getattr(requirement, "requirement_text", "") or ""
        if _VALIDATION_RE.search(requirement_text) and (
            "status" in attr_map or "remediation_verified" in attr_map
        ):
            verified = attr_map.get("remediation_verified")
            evidence = attr_map.get("verification_evidence")
            cited = [a.atom_id for a in (attr_map.get("status"), verified, evidence) if a is not None]
            if status_val not in _CLOSED_STATES:
                v_status, v_text = AtomStatus.UNKNOWN, (
                    f"Status is {status_val or 'unknown'}; validation applies once the finding is "
                    "reported remediated or closed."
                )
            elif verified is not None and _is_false(verified.value):
                v_status, v_text = AtomStatus.VIOLATED, (
                    f"Status {status_val} but remediation_verified={verified.value} and no verification "
                    "evidence: closure is not validated."
                )
            elif verified is not None and evidence is not None and str(evidence.value).strip():
                v_status, v_text = AtomStatus.SATISFIED, (
                    f"Status {status_val}, remediation_verified={verified.value}, verification evidence: "
                    f"{evidence.value}."
                )
            else:
                v_status, v_text = AtomStatus.UNKNOWN, (
                    f"Status {status_val} but no verification evidence reference was found "
                    f"(remediation_verified={verified.value if verified is not None else 'missing'}); "
                    "closure alone does not establish validation."
                )
            validation_result = EvaluatedAtom(
                atom_id=ir_atom.atom_id, aspect=ir_atom.aspect, status=v_status,
                evidence_atom_ids=cited, explanation=v_text,
            )
            has_thresholds = bool(ir_atom.thresholds or ir_atom.threshold)
            if v_status == AtomStatus.VIOLATED or not has_thresholds:
                return validation_result

        # Phase 6 fix 3: open/closed state and exception expiry decide only requirements about
        # remediation, closure or exceptions. Without a requirement (direct calls), keep the
        # previous behaviour.
        status_applies = requirement is None or _imposes_remediation_obligation(requirement, ir_atom)

        # Exception-duration limits are measured on the exception itself.
        if requirement is not None and _limits_exception_duration(requirement):
            return self._eval_exception_duration(ir_atom, attr_map, asp_atoms, as_of_dt, temporal_trace)

        # Check expired exception on an open item. A lapsed exception only removes the extension
        # it granted, so it is evidence against a remediation duty that has a deadline; not
        # against exception contents, reassessment, reporting or retention requirements.
        expiry_applies = requirement is None or (status_applies and _has_deadline(requirement, ir_atom))
        if expiry_applies and "exception_expires_at" in attr_map and attr_map["exception_expires_at"].value:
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

        # A recurring requirement is met only if it was performed in every period it applies to.
        cadence: Optional[EvaluatedAtom] = None
        if frequency is not None:
            cadence = self._eval_frequency(ir_atom, entity_id, frequency, asp_atoms, as_of_dt,
                                           temporal_trace, requirement)

        if AtomStatus.VIOLATED in temporal_statuses:
            return EvaluatedAtom(
                atom_id=ir_atom.atom_id,
                aspect=ir_atom.aspect,
                status=AtomStatus.VIOLATED,
                evidence_atom_ids=[a.atom_id for a in asp_atoms],
                explanation="One or more temporal requirements were not met.",
            )
        if cadence is not None and cadence.status != AtomStatus.SATISFIED:
            return cadence
        if temporal_statuses and validation_result is not None and validation_result.status != AtomStatus.SATISFIED:
            return validation_result
        if temporal_statuses:
            return EvaluatedAtom(
                atom_id=ir_atom.atom_id,
                aspect=ir_atom.aspect,
                status=AtomStatus.SATISFIED,
                evidence_atom_ids=[a.atom_id for a in asp_atoms],
                explanation="All evaluated temporal requirements were met."
                + (f" {cadence.explanation}" if cadence is not None else ""),
            )
        if cadence is not None:
            return cadence

        if status_val in ("OPEN", "IN_PROGRESS", "IN PROGRESS") and requirement is not None and status_applies:
            # No deadline was evaluated (none stated, or none compiled), so an unfinished item
            # is not shown to be late; alternatives such as assignment or an exception request
            # may also satisfy the duty without closure.
            return EvaluatedAtom(
                atom_id=ir_atom.atom_id,
                aspect=ir_atom.aspect,
                status=AtomStatus.UNKNOWN,
                evidence_atom_ids=[a.atom_id for a in asp_atoms],
                explanation=(
                    f"Status is {status_val}, but no remediation deadline could be evaluated for this "
                    "requirement, so the status alone does not show a breach."
                ),
            )

        if status_val in ("OPEN", "IN_PROGRESS", "IN PROGRESS") and not status_applies:
            return EvaluatedAtom(
                atom_id=ir_atom.atom_id,
                aspect=ir_atom.aspect,
                status=AtomStatus.UNKNOWN,
                evidence_atom_ids=[a.atom_id for a in asp_atoms],
                explanation=(
                    f"Status is {status_val}, but this requirement does not impose a remediation, "
                    "closure or resolution obligation, so the status alone neither meets nor breaches it."
                ),
            )

        if status_val == "OPEN" and status_applies:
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
            # Phase 6 fix 1: a record existing is not evidence that the obligation is met.
            # Reached only when no threshold, expiry or status rule applied to this record.
            status=AtomStatus.UNKNOWN,
            evidence_atom_ids=[a.atom_id for a in asp_atoms],
            explanation=(
                "No supported DATA check: a record exists, but none of its evaluated attributes "
                "establishes what the requirement demands; record presence alone is not compliance evidence."
            ),
        )

    def _eval_frequency(
        self,
        ir_atom,
        entity_id: str,
        frequency,
        asp_atoms: List[EvidenceAtom],
        as_of_dt: Optional[datetime],
        temporal_trace: List[str],
        requirement=None,
    ) -> EvaluatedAtom:
        """Check that a recurring action was performed often enough, up to the evaluation date.

        A frequency of one period ("monthly", "each quarter") needs an occurrence in every
        completed calendar period; the period in progress is not judged. A longer interval
        ("every 90 days", "every other week") needs no gap longer than the interval, including
        the time since the last occurrence. History before the first recorded occurrence is not
        judged. A missed period is absence of evidence, so it is a violation only when the
        source's coverage of the window is verified; otherwise the result is UNKNOWN.
        """
        label = frequency.source_text or frequency.label
        action = getattr(requirement, "action", None) or ir_atom.predicate
        occurrences = [
            a for a in asp_atoms
            if a.attribute == "occurrence" and a.evidence_type == EvidenceType.OBSERVATION
        ]
        dated = sorted(
            ((moment, atom) for atom in occurrences if (moment := _parse_date(atom.event_time)) is not None),
            key=lambda pair: pair[0],
        )
        cited = [atom.atom_id for _, atom in dated]

        def result(status: AtomStatus, text: str) -> EvaluatedAtom:
            temporal_trace.append(f"{ir_atom.atom_id}: {text}")
            return EvaluatedAtom(atom_id=ir_atom.atom_id, aspect=ir_atom.aspect, status=status,
                                 evidence_atom_ids=cited, explanation=text)

        unit, value = frequency.interval_unit, frequency.interval_value
        if not unit or not value or (unit not in _PERIOD_UNITS and unit != "hour"):
            return result(AtomStatus.UNKNOWN,
                          f"Frequency {label!r} names no definite interval, so its cadence cannot be checked.")
        if frequency.calendar_type == "business":
            return result(AtomStatus.UNKNOWN,
                          f"Frequency {label!r} is in business days; no business calendar is applied.")
        if not as_of_dt:
            return result(AtomStatus.UNKNOWN, "Missing valid evaluation date for the cadence check.")
        if not dated:
            return result(AtomStatus.UNKNOWN, (
                f"The requirement recurs {label!r}, but the bound data holds no dated record of each "
                f"time '{action}' was performed, so its cadence cannot be checked."
            ))
        future = [m for m, _ in dated if m > as_of_dt]
        dated = [(m, a) for m, a in dated if m <= as_of_dt]
        if not dated:
            return result(AtomStatus.UNKNOWN, f"Every recorded occurrence is later than {as_of_dt.date()}.")
        cited = [atom.atom_id for _, atom in dated]
        moments = [m for m, _ in dated]
        mapping = dated[0][1].provenance.entity_mapping or ""
        event = mapping.split(":", 1)[1] if mapping.startswith("occurrence_of:") else "occurrence"
        source_id = dated[0][1].source_id
        note = f" {len(future)} occurrence(s) after {as_of_dt.date()} were not counted." if future else ""
        since = f"History is judged from the first recorded {event}, {moments[0].date()}."

        if value == 1 and unit in _PERIOD_UNITS:
            current = _period_start(as_of_dt, unit)
            performed = {_period_start(m, unit) for m in moments}
            completed: List[datetime] = []
            period = _period_start(moments[0], unit)
            while period < current:
                completed.append(period)
                period = _add_interval(period, 1, unit)
            if not completed:
                return result(AtomStatus.UNKNOWN, (
                    f"The only recorded {event} history is in the current {unit} "
                    f"({_period_label(current, unit)}), which is still in progress.{note}"
                ))
            missed = [p for p in completed if p not in performed]
            window_start = completed[0]
            if not missed:
                return result(AtomStatus.SATISFIED, (
                    f"{len(moments)} {event}(s) cover every one of the {len(completed)} completed "
                    f"{unit}(s) {_period_label(completed[0], unit)} to {_period_label(completed[-1], unit)}, "
                    f"as required {label!r}; {_period_label(current, unit)} is in progress. {since}{note}"
                ))
            labels = [_period_label(p, unit) for p in missed]
            gap = (f"No {event} is recorded in {len(missed)} of {len(completed)} completed {unit}(s): "
                   + ", ".join(labels[:6]) + (" ..." if len(labels) > 6 else "") + ".")
        else:
            lapses: List[str] = []
            for previous, following in zip(moments, moments[1:]):
                due = _add_interval(previous, value, unit)
                if due is not None and following > due:
                    lapses.append(f"{previous.date()} to {following.date()} (due by {due.date()})")
            next_due = _add_interval(moments[-1], value, unit)
            if next_due is not None and as_of_dt > next_due:
                lapses.append(f"none since {moments[-1].date()} (due by {next_due.date()})")
            window_start = moments[0]
            if not lapses:
                return result(AtomStatus.SATISFIED, (
                    f"{len(moments)} {event}(s) with no gap longer than {label!r}; the next is due by "
                    f"{next_due.date() if next_due else 'an unknown date'}. {since}{note}"
                ))
            gap = f"{len(lapses)} gap(s) longer than {label!r}: " + "; ".join(lapses[:6]) + "."

        if self.coverage.absence_means_violated(
            source_id,
            entity_id,
            required_time_start=window_start.isoformat(),
            required_time_end=as_of_dt.isoformat(),
            required_scope=ir_atom.subject,
            event_type="occurrence",
        ):
            return result(AtomStatus.VIOLATED, f"{gap} Coverage of {source_id} is verified for this window.{note}")
        return result(AtomStatus.UNKNOWN, (
            f"{gap} Coverage of {source_id} is not verified for this window, so a missing record "
            f"is not proof the {event} was skipped.{note}"
        ))

    @staticmethod
    def _check_boolean(ir_atom, atoms: List[EvidenceAtom]) -> EvaluatedAtom:
        """Compare an explicitly bound field with its expected boolean. Only a real bool counts."""
        field = ir_atom.boolean_field
        expected = ir_atom.expected_boolean
        relevant = [a for a in atoms if a.attribute == field]
        status = AtomStatus.UNKNOWN
        reason = "Missing or invalid boolean observation"
        if any(a.evidence_type == EvidenceType.CONFLICT for a in relevant):
            status, reason = AtomStatus.CONFLICT, "Conflicting evidence"
        elif relevant and expected is not None and all(
            a.evidence_type == EvidenceType.OBSERVATION and type(a.value) is bool for a in relevant
        ):
            values = {a.value for a in relevant}
            if len(values) > 1:
                status, reason = AtomStatus.CONFLICT, "Conflicting boolean observations"
            else:
                actual = values.pop()
                status = AtomStatus.SATISFIED if actual == expected else AtomStatus.VIOLATED
                reason = f"Observed {actual}"
        return EvaluatedAtom(
            atom_id=ir_atom.atom_id, aspect=ir_atom.aspect, status=status,
            evidence_atom_ids=[a.atom_id for a in relevant],
            explanation=f"{reason} for {field}, expected {expected}.",
        )

    @staticmethod
    def _eval_exception_duration(ir_atom, attr_map, asp_atoms, as_of_dt, temporal_trace) -> EvaluatedAtom:
        cited = [a.atom_id for a in asp_atoms]
        exc_status = str(attr_map["exception_status"].value).strip().upper() if "exception_status" in attr_map else ""
        has_exception = bool(attr_map.get("exception_id") and attr_map["exception_id"].value) or exc_status not in ("", "NONE")
        if not has_exception:
            return EvaluatedAtom(
                atom_id=ir_atom.atom_id, aspect=ir_atom.aspect, status=AtomStatus.UNKNOWN,
                evidence_atom_ids=cited,
                explanation="Not applicable: the record shows no exception whose duration could be limited.",
            )
        start_atom = next((attr_map[n] for n in _EXCEPTION_START_ATTRIBUTES if n in attr_map and attr_map[n].value), None)
        start_dt = _parse_date(str(start_atom.value)) if start_atom else None
        expires = attr_map.get("exception_expires_at")
        end_dt = _parse_date(str(expires.value)) if expires and expires.value else None
        thresholds = [t for t in (ir_atom.thresholds or ([ir_atom.threshold] if ir_atom.threshold else [])) if t.op == "<="]
        if not start_dt or not end_dt or not thresholds:
            return EvaluatedAtom(
                atom_id=ir_atom.atom_id, aspect=ir_atom.aspect, status=AtomStatus.UNKNOWN,
                evidence_atom_ids=cited,
                explanation=(
                    "An exception exists, but its duration cannot be measured: "
                    + ("no exception start or approval date" if not start_dt else "no expiry date or limit")
                    + " is recorded. The finding's discovery date is not the exception's start."
                ),
            )
        limit_dt = _add_threshold_duration(start_dt, thresholds[0])
        if limit_dt is None:
            return EvaluatedAtom(
                atom_id=ir_atom.atom_id, aspect=ir_atom.aspect, status=AtomStatus.UNKNOWN,
                evidence_atom_ids=cited, explanation="Cannot evaluate an unsupported exception duration.",
            )
        temporal_trace.append(
            f"{ir_atom.atom_id}: exception runs {start_dt.date()} to {end_dt.date()}, limit {limit_dt.date()}."
        )
        status = AtomStatus.VIOLATED if end_dt > limit_dt else AtomStatus.SATISFIED
        return EvaluatedAtom(
            atom_id=ir_atom.atom_id, aspect=ir_atom.aspect, status=status, evidence_atom_ids=cited,
            explanation=f"Exception runs {start_dt.date()} to {end_dt.date()} against a limit of {limit_dt.date()}.",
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
