from __future__ import annotations

from typing import List

from .evaluator import AtomStatus, ControlEvaluator, EvaluationResult, FaithfulnessReport, Verdict
from .evidence import EvidenceAtom
from .ir import RequirementIR


class ProofExplainer:
    """Layer 7: Generates faithful proof traces, counterfactual flip sets, and verifies sufficiency/necessity."""

    def __init__(self, evaluator: ControlEvaluator) -> None:
        self.evaluator = evaluator

    def explain_and_verify(
        self,
        ir: RequirementIR,
        entity_id: str,
        atoms: List[EvidenceAtom],
        result: EvaluationResult,
    ) -> EvaluationResult:
        if result.verdict == Verdict.NON_EVALUABLE:
            return result

        # 1. Compute minimal core (for FAIL/PASS) or counterfactual flip set (for INCONCLUSIVE)
        if result.verdict == Verdict.FAIL:
            core_atom_ids = [r.atom_id for r in result.atom_results if r.status == AtomStatus.VIOLATED]
            result.minimal_core_atom_ids = core_atom_ids
            core_ev_ids = {eid for r in result.atom_results if r.status == AtomStatus.VIOLATED for eid in r.evidence_atom_ids}
        elif result.verdict == Verdict.PASS:
            core_atom_ids = [r.atom_id for r in result.atom_results if r.status == AtomStatus.SATISFIED]
            result.minimal_core_atom_ids = core_atom_ids
            core_ev_ids = {eid for r in result.atom_results if r.status == AtomStatus.SATISFIED for eid in r.evidence_atom_ids}
        else:
            # INCONCLUSIVE: counterfactual flip set = unknown/conflict atoms + missing aspects
            flip_ids = [
                r.atom_id
                for r in result.atom_results
                if r.status in (AtomStatus.UNKNOWN, AtomStatus.CONFLICT)
            ]
            result.counterfactual_flip_set = flip_ids
            result.evidence_requests = [
                f"Provide {r.aspect} evidence for {r.atom_id}: {r.explanation}"
                for r in result.atom_results
                if r.status in (AtomStatus.UNKNOWN, AtomStatus.CONFLICT)
            ]
            core_ev_ids = {eid for r in result.atom_results for eid in r.evidence_atom_ids}

        # 2. Build readable proof trace explanation
        lines = [f"Verdict for {ir.requirement_id} ({entity_id}) as of {result.as_of}: {result.verdict.value}."]
        for r in result.atom_results:
            lines.append(f"  - [{r.aspect}] {r.atom_id}: {r.status.value} — {r.explanation}")
        if result.conflicts:
            lines.append("  - Conflicts: " + "; ".join(result.conflicts))
        if result.evidence_requests:
            lines.append("  - Counterfactual Evidence Requests: " + "; ".join(result.evidence_requests))
        result.explanation_text = "\n".join(lines)

        # 3. Verified faithfulness (sufficiency & necessity)
        if core_ev_ids:
            only_core = [a for a in atoms if a.atom_id in core_ev_ids]
            without_core = [a for a in atoms if a.atom_id not in core_ev_ids]
            res_only = self.evaluator.evaluate(ir, entity_id, only_core, as_of=result.as_of)
            res_without = self.evaluator.evaluate(ir, entity_id, without_core, as_of=result.as_of)
            result.faithfulness = FaithfulnessReport(
                sufficiency_passed=(res_only.verdict == result.verdict),
                necessity_passed=(res_without.verdict != result.verdict),
                only_core_verdict=res_only.verdict,
                without_core_verdict=res_without.verdict,
            )
        return result
