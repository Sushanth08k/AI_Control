"""Roll evaluation records up to one verdict per requirement and one for the whole policy.

The engine judges each (requirement, entity) pair. This module adds no evaluation logic; it
combines those verdicts with fixed, stated rules and records why each combined verdict was
reached, so every roll-up can be traced back to the pair verdicts that decided it.

Requirement rule (over the entities the requirement applies to):
  FAIL if any entity fails; otherwise INCONCLUSIVE if any entity is undecided; otherwise PASS.
  A requirement the engine cannot evaluate, or with no applicable entity, is NON_EVALUABLE.
Policy rule (over requirements):
  FAIL if any requirement fails; otherwise INCONCLUSIVE if any is undecided; otherwise PASS if
  at least one passed. NON_EVALUABLE requirements are listed but do not decide the verdict.
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, Iterable, List, Optional

from pydantic import BaseModel, Field

from .runner import EvaluationRecord

PASS, FAIL, INCONCLUSIVE, NON_EVALUABLE = "PASS", "FAIL", "INCONCLUSIVE", "NON_EVALUABLE"
NOT_APPLICABLE_PREFIX = "Not applicable:"

REQUIREMENT_RULE = (
    "FAIL if any entity fails; otherwise INCONCLUSIVE if any entity could not be decided; "
    "otherwise PASS. Entities outside the requirement's scope (e.g. another severity) are not counted."
)
POLICY_RULE = (
    "FAIL if any requirement fails; otherwise INCONCLUSIVE if any requirement could not be decided; "
    "otherwise PASS if at least one requirement passed. NON_EVALUABLE requirements are reported "
    "but do not decide the verdict."
)


class EntityOutcome(BaseModel):
    entity_id: str
    verdict: str
    applicable: bool = True
    explanation: str = ""


class RequirementVerdict(BaseModel):
    requirement_id: str
    requirement_text: str = ""
    domain: str = ""
    verdict: str
    reason: str
    counts: Dict[str, int] = Field(default_factory=dict)
    deciding_entities: List[str] = Field(default_factory=list)
    open_aspects: Dict[str, int] = Field(default_factory=dict)
    entities: List[EntityOutcome] = Field(default_factory=list)


class PolicyVerdict(BaseModel):
    verdict: str
    reason: str
    counts: Dict[str, int] = Field(default_factory=dict)
    deciding_requirements: List[str] = Field(default_factory=list)
    requirements: List[RequirementVerdict] = Field(default_factory=list)


def _ids(values: Iterable[str], limit: int = 5) -> str:
    values = list(values)
    shown = ", ".join(values[:limit])
    return shown + (f" and {len(values) - limit} more" if len(values) > limit else "")


def _is_applicable(record: EvaluationRecord) -> bool:
    return not any(
        a.explanation.startswith(NOT_APPLICABLE_PREFIX) for a in record.report.result.atom_results
    )


def _open_aspects(records: List[EvaluationRecord]) -> Dict[str, int]:
    """Per aspect, how many undecided entities had that evidence UNKNOWN or in CONFLICT."""
    counter: Counter = Counter()
    for record in records:
        aspects = {
            a.aspect for a in record.report.result.atom_results
            if a.status.value in ("UNKNOWN", "CONFLICT")
        }
        if record.report.result.conflicts:
            aspects.add("CONFLICT")
        counter.update(aspects)
    return dict(counter.most_common())


def requirement_verdict(
    requirement_id: str,
    records: List[EvaluationRecord],
    requirement_text: str = "",
    domain: str = "",
) -> RequirementVerdict:
    outcomes = [
        EntityOutcome(
            entity_id=r.entity_id,
            verdict=r.report.result.verdict.value,
            applicable=_is_applicable(r),
            explanation=r.report.result.explanation_text or "",
        )
        for r in records
    ]
    base = dict(requirement_id=requirement_id, requirement_text=requirement_text,
                domain=domain or (records[0].domain if records else ""), entities=outcomes)
    if not records:
        return RequirementVerdict(
            **base, verdict=NON_EVALUABLE,
            reason="Not evaluated: no entity was found in this requirement's domain.",
        )
    applicable = [r for r, o in zip(records, outcomes) if o.applicable]
    excluded = len(records) - len(applicable)
    counts = Counter(r.report.result.verdict.value for r in applicable)
    base["counts"] = {v: counts.get(v, 0) for v in (PASS, FAIL, INCONCLUSIVE, NON_EVALUABLE)}
    note = f" {excluded} entity(ies) were outside its scope and not counted." if excluded else ""

    if not applicable:
        return RequirementVerdict(
            **base, verdict=NON_EVALUABLE,
            reason=f"Not applicable to any of the {len(records)} evaluated entity(ies).",
        )
    if counts.get(NON_EVALUABLE, 0) == len(applicable):
        return RequirementVerdict(
            **base, verdict=NON_EVALUABLE,
            reason="The engine cannot evaluate this requirement: "
                   + (applicable[0].report.result.explanation_text or "no reason recorded."),
        )
    n = len(applicable)
    failed = [r for r in applicable if r.report.result.verdict.value == FAIL]
    if failed:
        first = failed[0].report.result.explanation_text or ""
        return RequirementVerdict(
            **base, verdict=FAIL, deciding_entities=[r.entity_id for r in failed],
            reason=(f"Failed for {len(failed)} of {n} entity(ies): {_ids(r.entity_id for r in failed)}. "
                    f"First failure ({failed[0].entity_id}): {first}{note}").strip(),
        )
    undecided = [r for r in applicable if r.report.result.verdict.value == INCONCLUSIVE]
    if undecided:
        open_aspects = _open_aspects(undecided)
        gaps = ", ".join(f"{a} ({c})" for a, c in open_aspects.items()) or "no specific aspect recorded"
        return RequirementVerdict(
            **base, verdict=INCONCLUSIVE, deciding_entities=[r.entity_id for r in undecided],
            open_aspects=open_aspects,
            reason=(f"No failures, but {len(undecided)} of {n} entity(ies) could not be decided "
                    f"({_ids(r.entity_id for r in undecided)}); {counts.get(PASS, 0)} passed. "
                    f"Evidence still open, by aspect (entities): {gaps}.{note}"),
        )
    passed = [r.entity_id for r in applicable if r.report.result.verdict.value == PASS]
    return RequirementVerdict(
        **base, verdict=PASS, deciding_entities=passed,
        reason=f"Passed for all {len(passed)} applicable entity(ies): {_ids(passed)}.{note}",
    )


def policy_verdict(
    records: List[EvaluationRecord],
    requirement_ids: Optional[List[str]] = None,
    requirement_texts: Optional[Dict[str, str]] = None,
    requirement_domains: Optional[Dict[str, str]] = None,
) -> PolicyVerdict:
    """One verdict per requirement (in ``requirement_ids`` order), then one for the policy."""
    texts = requirement_texts or {}
    domains = requirement_domains or {}
    by_req: Dict[str, List[EvaluationRecord]] = {}
    for record in records:
        by_req.setdefault(record.requirement_id, []).append(record)
    order = list(requirement_ids or []) + [rid for rid in by_req if rid not in (requirement_ids or [])]
    reqs = [
        requirement_verdict(rid, by_req.get(rid, []), texts.get(rid, ""), domains.get(rid, ""))
        for rid in order
    ]
    counts = Counter(r.verdict for r in reqs)
    counts_out = {v: counts.get(v, 0) for v in (PASS, FAIL, INCONCLUSIVE, NON_EVALUABLE)}
    skipped = counts.get(NON_EVALUABLE, 0)
    skipped_note = f" {skipped} non-evaluable requirement(s) are not counted." if skipped else ""

    failed = [r.requirement_id for r in reqs if r.verdict == FAIL]
    if failed:
        return PolicyVerdict(
            verdict=FAIL, counts=counts_out, deciding_requirements=failed, requirements=reqs,
            reason=f"{len(failed)} of {len(reqs)} requirement(s) failed: {_ids(failed, 8)}.{skipped_note}",
        )
    undecided = [r.requirement_id for r in reqs if r.verdict == INCONCLUSIVE]
    if undecided:
        return PolicyVerdict(
            verdict=INCONCLUSIVE, counts=counts_out, deciding_requirements=undecided, requirements=reqs,
            reason=(f"No requirement failed, but {len(undecided)} could not be decided: "
                    f"{_ids(undecided, 8)}. {counts.get(PASS, 0)} passed.{skipped_note}"),
        )
    passed = [r.requirement_id for r in reqs if r.verdict == PASS]
    if passed:
        return PolicyVerdict(
            verdict=PASS, counts=counts_out, deciding_requirements=passed, requirements=reqs,
            reason=f"All {len(passed)} evaluable requirement(s) passed.{skipped_note}",
        )
    return PolicyVerdict(
        verdict=NON_EVALUABLE, counts=counts_out, requirements=reqs,
        reason="No requirement in this policy could be evaluated against the connected evidence.",
    )
