"""A policy's "evidence" line supports a verdict that a database or log check decides; it is
required only when nothing else can decide the requirement."""
from src.evaluation.compiler import RequirementIRCompiler
from src.models import ControlRequirement, ModalityType


def _profile(**fields):
    req = ControlRequirement(requirement_id="REQ-1", modality=ModalityType.MANDATORY, **fields)
    return RequirementIRCompiler().compile_all([req])[0].sufficiency_profile


def test_evidence_line_is_corroborating_when_data_decides():
    profile = _profile(
        requirement_text="Customer transaction records must be retained for seven years.",
        retention_period="seven years",
        evidence_requirement="Record dates and retention schedule",
    )
    assert "PROOF" not in profile.required_aspects
    assert "PROOF" in profile.corroborating_aspects
    assert {"DATA", "LOG"} <= set(profile.required_aspects)


def test_evidence_line_is_required_when_it_is_the_only_evidence():
    profile = _profile(
        requirement_text="Records reaching the threshold must be transferred to the archive.",
        evidence_requirement="Batch manifest and archive inventory",
    )
    assert profile.required_aspects == ["PROOF"]


def test_approval_proof_stays_required():
    profile = _profile(
        requirement_text="Deletion requires approval by the Records Owner within 30 days.",
        approval_requirement="the Records Owner",
        retention_period="seven years",
        evidence_requirement="Approval trail",
    )
    assert "PROOF" in profile.required_aspects
