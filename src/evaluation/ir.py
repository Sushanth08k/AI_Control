from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, Field

from .aspects import EvidenceNeed, SufficiencyProfile
from .normalize import NormalizedRequirement, Threshold


class IRAtom(BaseModel):
    atom_id: str
    requirement_id: str
    subject: str
    predicate: str
    # Explicitly bound observation, never inferred from an arbitrary column name.
    boolean_field: Optional[str] = None
    expected_boolean: Optional[bool] = None
    comparator: Optional[str] = None
    threshold: Optional[Threshold] = None
    thresholds: List[Threshold] = Field(default_factory=list)
    temporal_window: Optional[str] = None
    evidence_kind_required: str = "observation"
    aspect: str = "DATA"


class BindingGap(BaseModel):
    gap_id: str
    requirement_id: str
    slot: str
    reason: str


class ExceptionDefeater(BaseModel):
    defeater_id: str
    source_requirement_id: str
    required_fields: List[str] = Field(default_factory=list)
    required_approver_role: Optional[str] = None
    must_be_unexpired: bool = True


class RequirementIR(BaseModel):
    requirement_id: str
    normalized: NormalizedRequirement
    atoms: List[IRAtom] = Field(default_factory=list)
    combinator: Literal["AND", "OR"] = "AND"
    defeaters: List[ExceptionDefeater] = Field(default_factory=list)
    prerequisite_ids: List[str] = Field(default_factory=list)
    constrained_by_ids: List[str] = Field(default_factory=list)
    binding_gaps: List[BindingGap] = Field(default_factory=list)
    aspect_needs: List[EvidenceNeed] = Field(default_factory=list)
    sufficiency_profile: SufficiencyProfile = Field(default_factory=SufficiencyProfile)
