from __future__ import annotations

import re
from typing import Dict, List, Optional

from ..models import ControlRequirement, DependencyRelationType, RequirementDependency
from .aspects import AspectPlanner, EvidenceNeed
from .ir import BindingGap, ExceptionDefeater, IRAtom, RequirementIR
from .normalize import RequirementNormalizer

EXCEPTION_FIELD_CUES: Dict[str, str] = {
    "finding": r"\bfinding\b",
    "justification": r"\bjustification\b",
    "compensating": r"\bcompensating\s+controls?\b",
    "approver": r"\bapprov(?:er|ed\s+by)\b",
    "approval_date": r"\bapproval\s+date\b",
    "expiry": r"\bexpir(?:y|ation)\b",
}


class RequirementIRCompiler:
    """Layer 2: Compiles NormalizedRequirements and Stage 1 Dependencies into RequirementIR."""

    def __init__(
        self,
        normalizer: Optional[RequirementNormalizer] = None,
        aspect_planner: Optional[AspectPlanner] = None,
        boolean_checks: Optional[Dict[str, Dict[str, bool]]] = None,
    ) -> None:
        self.normalizer = normalizer or RequirementNormalizer()
        self.aspect_planner = aspect_planner or AspectPlanner()
        self.boolean_checks = boolean_checks or {}

    def compile_all(
        self,
        requirements: List[ControlRequirement],
        dependencies: Optional[List[RequirementDependency]] = None,
    ) -> List[RequirementIR]:
        deps = dependencies or []
        req_map = {r.requirement_id: r for r in requirements}
        compiled: List[RequirementIR] = []

        for req in requirements:
            norm = self.normalizer.normalize(req)
            needs, profile = self.aspect_planner.derive_needs(norm)

            atoms: List[IRAtom] = []
            gaps: List[BindingGap] = []
            subj = req.scope or req.object or "control_target"
            pred = req.action or "comply"

            if not norm.is_evaluable:
                gaps.append(
                    BindingGap(
                        gap_id=f"{req.requirement_id}:gap-modality",
                        requirement_id=req.requirement_id,
                        slot="modality",
                        reason=norm.non_evaluable_reason or "Non-evaluable requirement.",
                    )
                )

            for idx, need in enumerate(needs, start=1):
                thr = norm.thresholds[0] if (norm.thresholds and need.aspect == "DATA") else None
                atoms.append(
                    IRAtom(
                        atom_id=need.atom_id,
                        requirement_id=req.requirement_id,
                        subject=subj,
                        predicate=pred,
                        comparator=thr.op if thr else None,
                        threshold=thr,
                        thresholds=norm.thresholds if need.aspect == "DATA" else [],
                        temporal_window=req.dependency or req.retention_start_point,
                        evidence_kind_required="attestation" if need.aspect in ("PROOF", "ATTESTATION") else "observation",
                        aspect=need.aspect,
                    )
                )

            checks = self.boolean_checks.get(req.requirement_id, {})
            if checks:
                # Replace only generic DATA placeholders. Keep separate time and proof checks.
                if not norm.thresholds and not norm.frequency and not norm.per_tier_retention:
                    atoms = [a for a in atoms if a.aspect != "DATA"]
                    needs = [n for n in needs if n.aspect != "DATA"]
                if "DATA" not in profile.required_aspects:
                    profile.required_aspects.append("DATA")
                for index, (field, expected) in enumerate(checks.items()):
                    if not field.strip() or type(expected) is not bool:
                        raise ValueError("Boolean checks require a field name and a boolean value")
                    atom_id = f"{req.requirement_id}:boolean-{index}"
                    needs.append(EvidenceNeed(requirement_id=req.requirement_id, atom_id=atom_id,
                                              aspect="DATA", description=f"{field} == {expected}"))
                    atoms.append(IRAtom(atom_id=atom_id, requirement_id=req.requirement_id,
                                        subject=subj, predicate=pred, boolean_field=field,
                                        expected_boolean=expected))

            # Compile defeaters from inline exception or EXCEPTION_TO dependencies
            defeaters: List[ExceptionDefeater] = []
            prereq_ids: List[str] = []
            constr_ids: List[str] = []

            if req.exception:
                defeaters.append(self._compile_defeater(req.requirement_id, req.exception, req.approval_requirement))

            for d in deps:
                if d.review_only:
                    continue
                if d.target_requirement_id == req.requirement_id and d.relationship_type == DependencyRelationType.EXCEPTION_TO:
                    src_req = req_map.get(d.source_requirement_id)
                    txt = src_req.requirement_text if src_req else d.evidence
                    approver = src_req.approval_requirement if src_req else None
                    defeaters.append(self._compile_defeater(d.source_requirement_id, txt, approver))
                elif d.target_requirement_id == req.requirement_id and d.relationship_type == DependencyRelationType.PREREQUISITE_OF:
                    prereq_ids.append(d.source_requirement_id)
                elif d.target_requirement_id == req.requirement_id and d.relationship_type == DependencyRelationType.CONSTRAINS:
                    constr_ids.append(d.source_requirement_id)

            compiled.append(
                RequirementIR(
                    requirement_id=req.requirement_id,
                    normalized=norm,
                    atoms=atoms,
                    combinator="AND",
                    defeaters=defeaters,
                    prerequisite_ids=prereq_ids,
                    constrained_by_ids=constr_ids,
                    binding_gaps=gaps,
                    aspect_needs=needs,
                    sufficiency_profile=profile,
                )
            )

        return compiled

    @staticmethod
    def _compile_defeater(
        source_req_id: str,
        policy_text: str,
        approver_role: Optional[str],
    ) -> ExceptionDefeater:
        low = policy_text.lower()
        req_fields = [
            fname for fname, pat in EXCEPTION_FIELD_CUES.items() if re.search(pat, low)
        ]
        if not req_fields:
            req_fields = ["approver", "approval_date", "expiry"]
        return ExceptionDefeater(
            defeater_id=f"def-{source_req_id}",
            source_requirement_id=source_req_id,
            required_fields=req_fields,
            required_approver_role=approver_role,
            must_be_unexpired=True,
        )
