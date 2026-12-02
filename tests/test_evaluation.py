from __future__ import annotations

from pathlib import Path

import pytest

from src.models import ExtractionStatus, ModalityType
from src.pipeline import ControlExtractionPipeline


@pytest.fixture(scope="module")
def pipeline() -> ControlExtractionPipeline:
    return ControlExtractionPipeline()


def test_modality_distinctions_must_should_may_must_not(
    pipeline: ControlExtractionPipeline, tmp_path: Path
):
    p = tmp_path / "modalities.txt"
    p.write_text(
        "1. Access Rules\n"
        "Administrators must enable MFA for all accounts.\n"
        "Users should rotate passwords every 90 days.\n"
        "Contractors may request temporary VPN access.\n"
        "Employees must not share credentials with anyone.\n",
        encoding="utf-8",
    )
    res = pipeline.run_file(p)
    assert res.metadata.num_requirements == 4
    modalities = [r.modality for r in res.requirements]
    assert ModalityType.MANDATORY in modalities
    assert ModalityType.RECOMMENDED in modalities
    assert ModalityType.OPTIONAL in modalities
    assert ModalityType.PROHIBITION in modalities


def test_retention_approval_and_evidence_extraction(
    pipeline: ControlExtractionPipeline, tmp_path: Path
):
    p = tmp_path / "retention_approval.txt"
    p.write_text(
        "1. Audit & Retention\n"
        "The Compliance Officer must retain audit logs for at least 7 years from the date of creation.\n"
        "Production deployments must be approved by the Change Advisory Board.\n"
        "System Owners must maintain documented evidence of annual access reviews.\n",
        encoding="utf-8",
    )
    res = pipeline.run_file(p)
    assert res.metadata.num_requirements == 3

    ret_req = res.requirements[0]
    assert ret_req.retention_period is not None
    assert "7 years" in ret_req.retention_period.lower()
    assert ret_req.retention_start_point is not None

    appr_req = res.requirements[1]
    assert appr_req.approval_requirement is not None

    evid_req = res.requirements[2]
    assert evid_req.evidence_requirement is not None


def test_completeness_report_and_status(
    pipeline: ControlExtractionPipeline, tmp_path: Path
):
    p = tmp_path / "complete.md"
    p.write_text(
        "# 1. Policy\n"
        "The IT Security Team must encrypt all backups.\n"
        "- Daily backups must be verified.\n",
        encoding="utf-8",
    )
    res = pipeline.run_file(p)
    comp = res.metadata.completeness
    assert comp.sections_identified >= 1
    assert comp.paragraphs_extracted >= 1
    assert comp.lists_extracted >= 1
    assert comp.extraction_status in (
        ExtractionStatus.SUCCESSFULLY_EXTRACTED,
        ExtractionStatus.REVIEW_REQUIRED,
    )


def test_structured_table_persistence(pipeline: ControlExtractionPipeline, tmp_path: Path):
    p = tmp_path / "retention_table.md"
    p.write_text(
        "# 1. Retention Schedule\n"
        "| Record Category | Retention Period | Start Point |\n"
        "| --- | --- | --- |\n"
        "| Audit Logs | 7 years | Date of creation |\n"
        "| Access Requests | 3 years | Date of approval |\n",
        encoding="utf-8",
    )
    res = pipeline.run_file(p)
    assert len(res.tables) == 1
    assert res.tables[0].headers == ["Record Category", "Retention Period", "Start Point"]
    assert len(res.tables[0].rows) == 2
    assert res.tables[0].rows[0]["Record Category"] == "Audit Logs"


def test_role_heading_inheritance_and_action_quality(
    pipeline: ControlExtractionPipeline, tmp_path: Path
):
    p = tmp_path / "roles_bullets.md"
    p.write_text(
        "# 1. Responsibilities\n"
        "Data Protection Officer:\n"
        "- Must ensure personal data is encrypted.\n"
        "- Is responsible for identifying privacy risks.\n"
        "Database Administrator:\n"
        "- Audit logs must not be deleted.\n",
        encoding="utf-8",
    )
    res = pipeline.run_file(p)
    assert res.metadata.num_requirements == 3
    assert res.requirements[0].actor == "Data Protection Officer"
    assert res.requirements[1].actor == "Data Protection Officer"
    assert "identifying" in (res.requirements[1].action or "").lower()
    assert res.requirements[2].actor == "Database Administrator"
    assert res.requirements[2].modality == ModalityType.PROHIBITION


def test_confidence_calibration_when_actor_missing(
    pipeline: ControlExtractionPipeline, tmp_path: Path
):
    p = tmp_path / "no_actor.txt"
    p.write_text(
        "1. General\n"
        "All backups must be encrypted.\n",
        encoding="utf-8",
    )
    res = pipeline.run_file(p)
    req = res.requirements[0]
    assert req.actor is None
    assert req.confidence < 1.0
    assert req.confidence_breakdown.actor_identification < 0.5


def test_generic_actors_word_retention_and_periodically(
    pipeline: ControlExtractionPipeline, tmp_path: Path
):
    p = tmp_path / "generic_fixes.txt"
    p.write_text(
        "1. Governance\n"
        "Individual System Owners must review access periodically.\n"
        "The Database Administration Team is responsible for executing backups.\n"
        "Financial transaction records must be retained for seven years.\n",
        encoding="utf-8",
    )
    res = pipeline.run_file(p)
    assert res.metadata.num_requirements == 3
    assert res.requirements[0].actor == "Individual System Owners"
    assert res.requirements[0].frequency == "periodically"
    assert res.requirements[1].actor == "Database Administration Team"
    assert "executing" in (res.requirements[1].action or "").lower()
    assert res.requirements[2].retention_period is not None
    assert "seven years" in res.requirements[2].retention_period.lower()


def test_missing_actor_with_action_and_scope_no_review(
    pipeline: ControlExtractionPipeline, tmp_path: Path
):
    p = tmp_path / "missing_actor_ok.txt"
    p.write_text(
        "1. Encryption\n"
        "All customer databases must be encrypted at rest.\n",
        encoding="utf-8",
    )
    res = pipeline.run_file(p)
    req = res.requirements[0]
    assert req.actor is None
    assert req.action is not None
    assert req.scope is not None
    assert req.review_required is False


def test_duplicate_vs_distinct_scope_frequency_exception(
    pipeline: ControlExtractionPipeline, tmp_path: Path
):
    p = tmp_path / "dup_and_distinct.txt"
    p.write_text(
        "1. Backups\n"
        "Critical databases must be backed up every 24 hours.\n"
        "Critical databases must be backed up every 7 days.\n"
        "Standard databases must be backed up every 24 hours.\n"
        "Critical databases must be backed up every 24 hours.\n",
        encoding="utf-8",
    )
    res = pipeline.run_file(p)
    assert res.metadata.num_requirements == 4
    # First 3 are distinct (different frequency or scope); 4th is duplicate of 1st
    assert res.requirements[0].review_required is False
    assert res.requirements[1].review_required is False
    assert res.requirements[2].review_required is False
    assert res.requirements[3].review_required is True
    assert any("duplicate" in r.lower() for r in res.requirements[3].review_reasons)


def test_nearby_unrelated_vs_distant_semantically_related(
    pipeline: ControlExtractionPipeline, tmp_path: Path
):
    p = tmp_path / "assoc_distance.md"
    filler = "\n".join(f"Section note {i}: general informational text." for i in range(30))
    p.write_text(
        "# 1. Access Reviews\n"
        "Privileged database accounts must undergo access reviews.\n"
        "Quarterly metrics are reported for unrelated network bandwidth.\n"
        f"{filler}\n"
        "# 9. Review Schedule\n"
        "These reviews must be performed every 90 days.\n",
        encoding="utf-8",
    )
    res = pipeline.run_file(p)
    priv = [r for r in res.requirements if "privileged" in r.requirement_text.lower()][0]
    assert priv.frequency == "every 90 days"
    assert "quarterly" not in (priv.frequency or "").lower()
