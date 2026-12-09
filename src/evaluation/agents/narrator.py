from __future__ import annotations

from ..evaluator import EvaluationResult
from .governance import GovernanceController

class ProofNarrator:
    """Returns the evaluator's deterministic explanation without model-generated claims."""

    def __init__(self, governance: GovernanceController) -> None:
        self.governance = governance

    def narrate(self, result: EvaluationResult) -> str:
        self.governance.check_permission("narrator", "narrate_proof")
        template_text = result.explanation_text or (
            f"Requirement {result.requirement_id} ({result.entity_id}) evaluated to {result.verdict.value}."
        )
        self.governance.record_step(
            "narrator",
            "narrate_proof",
            "deterministic_template",
            result.requirement_id,
            template_text,
            decision="deterministic",
        )
        return template_text
