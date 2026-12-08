from __future__ import annotations

import re
from typing import Optional

from ..evaluator import EvaluationResult
from .governance import GovernanceController
from .llm_client import CachedLLMClient

NUM_OR_DATE_RE = re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|\d+(?:\.\d+)?)\b")


class ProofNarrator:
    """Narrates proof trees into plain language and verifies all numbers/dates exist in the proof tree."""

    def __init__(
        self,
        governance: GovernanceController,
        llm_client: Optional[CachedLLMClient] = None,
    ) -> None:
        self.governance = governance
        self.llm_client = llm_client

    def narrate(self, result: EvaluationResult) -> str:
        self.governance.check_permission("narrator", "narrate_proof")
        template_text = result.explanation_text or (
            f"Requirement {result.requirement_id} ({result.entity_id}) evaluated to {result.verdict.value}."
        )
        if self.llm_client is None:
            self.governance.record_step("narrator", "narrate_proof", "template", result.requirement_id, template_text)
            return template_text

        prompt = f"Summarize this proof tree faithfully without adding numbers or dates:\n{template_text}"
        try:
            generated, from_cache, _ = self.llm_client.complete(prompt)
        except Exception:
            return template_text

        # Fact check: every number/date in generated text must exist in the proof tree
        allowed_tokens = set(NUM_OR_DATE_RE.findall(template_text)) | set(NUM_OR_DATE_RE.findall(result.entity_id))
        gen_tokens = set(NUM_OR_DATE_RE.findall(generated))
        if not gen_tokens.issubset(allowed_tokens):
            self.governance.record_step(
                "narrator", "narrate_proof", prompt, result.requirement_id, "fallback_hallucinated_number",
                decision="fallback_to_template",
            )
            return template_text

        self.governance.record_step("narrator", "narrate_proof", prompt, result.requirement_id, generated)
        return generated
