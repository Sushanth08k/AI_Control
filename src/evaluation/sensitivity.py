from __future__ import annotations

from typing import List

from .evaluator import ControlEvaluator, EvaluationResult, SensitivityReport
from .evidence import EvidenceAtom
from .ir import RequirementIR


class ExtractionSensitivityAnalyzer:
    """Layer 7d: Tests whether Stage 1 extraction uncertainty can flip the evaluation verdict."""

    def __init__(self, evaluator: ControlEvaluator) -> None:
        self.evaluator = evaluator

    def analyze(
        self,
        ir: RequirementIR,
        entity_id: str,
        atoms: List[EvidenceAtom],
        base_result: EvaluationResult,
    ) -> SensitivityReport:
        req = ir.normalized.source_requirement
        decisive: List[str] = []
        alt_verdicts: List[str] = []

        if req.review_required:
            decisive.extend(req.review_reasons or ["review_required"])
        if req.confidence_breakdown.actor_identification < 0.6:
            decisive.append("actor_identification")
        if req.confidence_breakdown.scope_identification < 0.6:
            decisive.append("scope_identification")
        if req.contradictions:
            decisive.append("stage1_contradictions")

        # Test alternative retroactive-exception interpretation if a defeater exists
        if ir.defeaters:
            alt_ir = ir.model_copy(deep=True)
            for d in alt_ir.defeaters:
                d.must_be_unexpired = not d.must_be_unexpired
            alt_res = self.evaluator.evaluate(alt_ir, entity_id, atoms, as_of=base_result.as_of)
            if alt_res.verdict != base_result.verdict:
                decisive.append("retroactive_exception_interpretation")
                alt_verdicts.append(alt_res.verdict.value)

        label = "extraction_sensitive" if decisive else "robust"
        return SensitivityReport(
            label=label,
            decisive_uncertain_fields=list(dict.fromkeys(decisive)),
            alternative_verdicts=alt_verdicts,
        )
