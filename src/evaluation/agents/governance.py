from __future__ import annotations

import hashlib
import re
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Set
from pydantic import BaseModel, Field

from ..evidence import EvidenceAtom

INJECTION_RE = re.compile(
    r"(?:ignore\s+(?:all\s+)?previous\s+instructions|mark\s+(?:this\s+)?control\s+pass|"
    r"override\s+verdict|system\s+prompt\s*:|you\s+must\s+output\s+pass)",
    re.IGNORECASE,
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


class EvidenceTask(BaseModel):
    task_id: str = Field(default_factory=lambda: f"task-{uuid.uuid4().hex[:8]}")
    requirement_id: str
    entity_id: str
    atom_id: str
    aspect: str
    description: str
    bound_source_ids: List[str] = Field(default_factory=list)
    as_of: str = "2026-12-01"


class EvidenceResult(BaseModel):
    task_id: str
    agent_name: str
    atoms: List[EvidenceAtom] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)
    from_cache: bool = False


class AgentStep(BaseModel):
    step_id: str = Field(default_factory=lambda: f"step-{uuid.uuid4().hex[:8]}")
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    agent_name: str
    tool_name: str
    prompt_hash: str
    model_version: str = "deterministic"
    input_hash: str
    output_hash: str
    tokens_used: int = 0
    latency_ms: float = 0.0
    decision: str = "allowed"


class CriticReport(BaseModel):
    atom_id: str
    approved: bool
    reasons: List[str] = Field(default_factory=list)
    injection_detected: bool = False


class GovernanceController:
    """Enforces tool allowlists, budgets, kill switch, injection hygiene, and append-only audit log."""

    def __init__(
        self,
        max_steps: int = 50,
        max_tokens: int = 50000,
        kill_switch: bool = False,
    ) -> None:
        self.max_steps = max_steps
        self.max_tokens = max_tokens
        self.kill_switch = kill_switch
        self.tokens_used = 0
        self.audit_log: List[AgentStep] = []
        self.tool_allowlist: Dict[str, Set[str]] = {
            "sql_agent": {"sqlite_ro_query", "llm_sql_gen"},
            "document_agent": {"hybrid_retrieve", "speech_act_classify"},
            "schema_binder": {"schema_binding_suggestion"},
            "cross_source_interpreter": {"interpret_evidence_relationships"},
            "log_agent": {"log_kv_parse"},
            "critic": {"grounding_check", "injection_scan"},
            "narrator": {"narrate_proof"},
        }

    def check_permission(self, agent_name: str, tool_name: str) -> None:
        if self.kill_switch:
            raise PermissionError("Governance kill switch is active.")
        if len(self.audit_log) >= self.max_steps:
            raise PermissionError(f"Step budget exhausted ({self.max_steps}).")
        if self.tokens_used >= self.max_tokens:
            raise PermissionError(f"Token budget exhausted ({self.max_tokens}).")
        allowed = self.tool_allowlist.get(agent_name, set())
        if tool_name not in allowed:
            raise PermissionError(f"Agent '{agent_name}' is not permitted to use tool '{tool_name}'.")

    def record_step(
        self,
        agent_name: str,
        tool_name: str,
        prompt_text: str,
        input_text: str,
        output_text: str,
        model_version: str = "deterministic",
        tokens: int = 0,
        latency_ms: float = 0.0,
        decision: str = "accepted",
    ) -> AgentStep:
        self.tokens_used += tokens
        step = AgentStep(
            agent_name=agent_name,
            tool_name=tool_name,
            prompt_hash=sha256_text(prompt_text),
            model_version=model_version,
            input_hash=sha256_text(input_text),
            output_hash=sha256_text(output_text),
            tokens_used=tokens,
            latency_ms=round(latency_ms, 2),
            decision=decision,
        )
        self.audit_log.append(step)
        return step

    @staticmethod
    def contains_prompt_injection(text: str) -> bool:
        return bool(INJECTION_RE.search(text or ""))
