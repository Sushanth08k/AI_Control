"""Optional LLM judgement for cross-section links (opt-in, off by default).

Word overlap misses links that use different words for the same idea ("logs" and
"evidence inventory"). This step shows a language model every numbered unit of one
policy (requirements, evidence items, non-modal rules, role duties) and asks, for
each requirement, which other units a control tester needs to judge it.

The model can only return unit ids from the list it was given. The linked text,
section and page are copied from the extracted unit, never from model output, so
provenance stays grounded in the source document. Responses are validated
against a schema and cached by prompt hash (GeminiLLMClient). Any failure leaves
the deterministic links unchanged and is recorded on the assembler.
"""
from __future__ import annotations

from typing import Dict, List, Literal, Optional, Sequence

from pydantic import BaseModel, Field

ROLES = ("exception", "approval", "constraint", "condition", "closure", "escalation", "evidence", "related")


class LinkChoice(BaseModel):
    unit_id: str
    role: Literal["exception", "approval", "constraint", "condition", "closure", "escalation", "evidence", "related"]


class RequirementLinks(BaseModel):
    requirement_id: str
    actor_unit_id: Optional[str] = Field(default=None, description="Role duty unit naming who performs it, if any")
    links: List[LinkChoice] = Field(default_factory=list)


class DocumentLinks(BaseModel):
    requirements: List[RequirementLinks] = Field(default_factory=list)


PROMPT = """You are reconstructing bank control requirements from a policy whose rules are split across sections.

Below is every extracted unit of ONE policy, numbered. Kinds: REQ = an obligation, EVID = an evidence-list item,
STMT = a binding sentence without a modal verb, ROLE = a duty from the Roles and Responsibilities section.

For each REQ listed under "Requirements to complete", choose the other units a control tester must read
together with it to decide PASS or FAIL for that requirement:
- exception: an exception, exemption, override or legal hold that can excuse or suspend it
- approval: who must approve it, or an approval it depends on
- constraint: a limit or prohibition that applies to it (e.g. maximum duration, must not ...)
- condition: a trigger or calculation rule that changes when or how it applies
- closure: the test that must pass before the item can be closed or marked done
- escalation: what must be reported or escalated when it is not met
- evidence: the evidence item that proves it was performed
- related: another obligation that is a direct prerequisite or follow-on step of the same activity
Also give actor_unit_id: the ROLE unit whose duty is performing this requirement, only if the REQ names no actor.

Policies spread one control over many sections, so most requirements have several such units elsewhere:
an exceptions section, an evidence list, a closure or verification rule, an escalation rule, a roles line.
Include every unit a tester would want beside the requirement; leave out units that only share the general
topic. Typically 2-6 links per requirement. Use only unit ids from the list. Do not link a requirement to
itself. Example: for "Critical findings must be remediated within 7 days" link the exception-request rule,
the exception approval rule, the maximum exception duration, the closure-verification rule, the overdue
reporting rule and the remediation evidence item.

Units:
{units}

Requirements to complete: {targets}
"""


class LLMLinker:
    def __init__(self, client=None, batch_size: int = 40) -> None:
        if client is None:
            from .evaluation.agents.llm_client import GeminiLLMClient
            client = GeminiLLMClient(timeout_seconds=180.0, max_attempts=6, backoff_initial_seconds=2.0, backoff_max_seconds=30.0)
        self.client = client
        self.batch_size = batch_size
        self.errors: List[str] = []

    def link(self, units: Sequence, anchor_ids: Sequence[str]) -> Dict[str, RequirementLinks]:
        kinds = {"requirement": "REQ", "evidence": "EVID", "statement": "STMT", "role": "ROLE"}
        lines = []
        for u in units:
            sec = f"s{u.section}" if u.section else "s?"
            who = f" [{u.role_name}]" if getattr(u, "role_name", None) else ""
            lines.append(f"{u.uid} | {kinds.get(u.kind, u.kind)} | {sec} {u.section_title or ''}{who} | {u.text}")
        listing = "\n".join(lines)
        valid = {u.uid for u in units}
        out: Dict[str, RequirementLinks] = {}
        for i in range(0, len(anchor_ids), self.batch_size):
            batch = list(anchor_ids[i: i + self.batch_size])
            try:
                res = self.client.generate_structured(PROMPT.format(units=listing, targets=", ".join(batch)), DocumentLinks)
            except Exception as exc:  # the deterministic links stand
                self.errors.append(f"{type(exc).__name__}: {exc}")
                continue
            for item in res.data.requirements:
                if item.requirement_id not in batch:
                    continue
                item.links = [l for l in item.links if l.unit_id in valid and l.unit_id != item.requirement_id]
                if item.actor_unit_id not in valid:
                    item.actor_unit_id = None
                out[item.requirement_id] = item
        return out
