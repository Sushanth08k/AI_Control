from __future__ import annotations

from typing import Dict, List, Literal, Optional, Set
from pydantic import BaseModel, Field

from .normalize import NormalizedRequirement


class AspectRegistry:
    """Extensible registry of evidence aspects (DATA, LOG, PROOF, PROCEDURE, ATTESTATION, etc.)."""

    def __init__(self) -> None:
        self._aspects: Dict[str, str] = {
            "DATA": "Operational database tables and structured records.",
            "LOG": "Activity, scanner, or system execution logs.",
            "PROOF": "Documentary evidence such as reports, emails, approvals, or screenshots.",
            "PROCEDURE": "Standard operating procedures describing how the control is executed.",
            "ATTESTATION": "Explicit human sign-off with identity and date.",
        }

    def register_aspect(self, name: str, description: str) -> None:
        self._aspects[name.upper()] = description

    def is_registered(self, name: str) -> bool:
        return name.upper() in self._aspects

    def list_aspects(self) -> Dict[str, str]:
        return dict(self._aspects)


class EvidenceNeed(BaseModel):
    requirement_id: str
    atom_id: str
    aspect: str
    description: str
    role: Literal["required", "corroborating"] = "required"


class SufficiencyProfile(BaseModel):
    required_aspects: List[str] = Field(default_factory=list)
    any_of_groups: List[List[str]] = Field(default_factory=list)
    corroborating_aspects: List[str] = Field(default_factory=list)

    def is_satisfied(self, aspect_statuses: Dict[str, str]) -> bool:
        for asp in self.required_aspects:
            if aspect_statuses.get(asp, "UNKNOWN") != "SATISFIED":
                return False
        for grp in self.any_of_groups:
            if not any(aspect_statuses.get(a, "UNKNOWN") == "SATISFIED" for a in grp):
                return False
        return True


class AspectCoverageEntry(BaseModel):
    aspect: str
    role: Literal["required", "corroborating"]
    status: Literal["SATISFIED", "VIOLATED", "UNKNOWN", "CONFLICT"] = "UNKNOWN"
    atom_ids: List[str] = Field(default_factory=list)
    details: str = ""


class AspectPlanner:
    """Derives EvidenceNeeds and SufficiencyProfile from a NormalizedRequirement."""

    def __init__(self, registry: Optional[AspectRegistry] = None) -> None:
        self.registry = registry or AspectRegistry()

    def derive_needs(self, norm: NormalizedRequirement) -> tuple[List[EvidenceNeed], SufficiencyProfile]:
        req = norm.source_requirement
        needs: List[EvidenceNeed] = []
        required: Set[str] = set()
        corroborating: Set[str] = set()
        idx = 0

        def add_need(aspect: str, desc: str, role: Literal["required", "corroborating"]) -> None:
            nonlocal idx
            idx += 1
            needs.append(
                EvidenceNeed(
                    requirement_id=req.requirement_id,
                    atom_id=f"{req.requirement_id}:atom-{idx}",
                    aspect=aspect,
                    description=desc,
                    role=role,
                )
            )
            if role == "required":
                required.add(aspect)
            else:
                corroborating.add(aspect)

        if req.approval_requirement:
            add_need("PROOF", f"Approval record/email from {req.approval_requirement}", "required")
            add_need("ATTESTATION", f"Signed/dated attestation by {req.approval_requirement}", "corroborating")

        if norm.thresholds or norm.frequency or norm.per_tier_retention:
            add_need("DATA", f"Operational records for {req.scope or req.object or 'control'}", "required")
            add_need("LOG", f"Activity/execution logs for {req.action or 'control'}", "corroborating")

        if req.retention_period or req.retention_periods:
            add_need("DATA", f"Retention/archive records for {req.scope or 'records'}", "required")
            add_need("LOG", "Archival/checksum/disposition execution log", "required")

        if req.evidence_requirement:
            # The policy's "evidence" line names what would demonstrate compliance. When a
            # database or log check already decides the requirement, that document supports
            # the verdict but cannot block PASS; otherwise it is the only evidence and is required.
            decided_elsewhere = bool(required & {"DATA", "LOG"})
            add_need("PROOF", f"Documented evidence: {req.evidence_requirement}",
                     "corroborating" if decided_elsewhere else "required")

        if req.exception:
            add_need("PROOF", f"Exception authorization/justification for: {req.exception}", "corroborating")

        if not needs:
            add_need("DATA", f"Operational evidence for {req.requirement_text}", "required")

        profile = SufficiencyProfile(
            required_aspects=sorted(required),
            corroborating_aspects=sorted(corroborating - required),
        )
        return needs, profile
