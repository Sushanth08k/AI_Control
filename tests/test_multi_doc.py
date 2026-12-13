from __future__ import annotations

from pathlib import Path

from src.models import DependencyRelationType
from src.pipeline import ControlExtractionPipeline


def test_multi_document_batch_and_cross_doc_traceability(tmp_path: Path):
    p1 = tmp_path / "access_policy.md"
    p1.write_text(
        "Enterprise Access Policy\n"
        "Policy ID: POL-DOC-1 | Version 1.0\n"
        "# 1. Privileged Access\n"
        "Privileged database accounts must undergo access reviews.\n",
        encoding="utf-8",
    )

    p2 = tmp_path / "review_standard.md"
    p2.write_text(
        "Access Review Standard\n"
        "Policy ID: STD-DOC-2 | Version 1.0\n"
        "# 1. Schedule\n"
        "These reviews must be performed every 90 days.\n"
        "# 2. Exception\n"
        "Any exception to privileged database accounts access reviews must be approved in writing.\n",
        encoding="utf-8",
    )

    res = ControlExtractionPipeline().run_files([p1, p2])

    # Both documents' metadata are preserved
    assert len(res.policy_metadata_list) == 2
    doc_ids = {m.document_id for m in res.policy_metadata_list}
    assert doc_ids == {"POL-DOC-1", "STD-DOC-2"}

    policy, = [r for r in res.requirements if r.document_ids == ["POL-DOC-1"]]
    assert not policy.frequency
    assert all(len(r.document_ids) == 1 for r in res.requirements)
    assert all(edge.source_document_id == edge.target_document_id for edge in res.dependencies)
    assert all(edge.source_document_id == edge.target_document_id for edge in res.fragment_relationships)


def test_access_control_and_exception_policy_cross_document_dependencies(tmp_path: Path):
    p1 = tmp_path / "access_policy.md"
    p1.write_text(
        "# Access Control Policy\n\n"
        "POL-001: All employees must undergo MFA authentication when accessing banking applications.\n\n"
        "POL-002: Access permissions must be reviewed every 30 days.\n\n"
        "POL-003: All access control activities must be logged and retained for 90 days.\n",
        encoding="utf-8",
    )

    p2 = tmp_path / "exception_policy.md"
    p2.write_text(
        "# Access Control Exception Policy\n\n"
        "EXC-001: Employees with approved emergency access exceptions may temporarily bypass MFA authentication.\n\n"
        "EXC-002: All emergency access exceptions must be approved by the Security Manager.\n\n"
        "EXC-003: Emergency access exceptions must be reviewed every 30 days.\n",
        encoding="utf-8",
    )

    res = ControlExtractionPipeline().run_files([p1, p2])
    assert res.metadata.num_requirements == 6

    snapshot = res.model_dump_json()
    comparisons = ControlExtractionPipeline().compare_documents(res)
    assert snapshot == res.model_dump_json()
    assert all(d.source_document_id == d.target_document_id for d in res.dependencies)
    exc_deps = [
        d for d in comparisons if d.relationship_type == DependencyRelationType.EXCEPTION_TO
    ]
    # 1. Exactly EXC-001 (REQ-004) -> EXCEPTION_TO -> POL-001 (REQ-001); no false EXCEPTION_TO to EXC-002/EXC-003
    assert len(exc_deps) == 1
    assert exc_deps[0].source_requirement_id == "REQ-004"
    assert exc_deps[0].target_requirement_id == "REQ-001"
    assert exc_deps[0].source_document_name == "exception_policy.md"
    assert exc_deps[0].target_document_name == "access_policy.md"
    assert exc_deps[0].source_fragment_id is not None

    # 2. One canonical PREREQUISITE_OF edge: EXC-002 (REQ-005) -> PREREQUISITE_OF -> EXC-001 (REQ-004), no duplicate DEPENDS_ON
    prereq_deps = [
        d for d in res.dependencies if d.relationship_type == DependencyRelationType.PREREQUISITE_OF
    ]
    assert len(prereq_deps) == 1
    assert prereq_deps[0].source_requirement_id == "REQ-005"
    assert prereq_deps[0].target_requirement_id == "REQ-004"
    assert not any(d.relationship_type == DependencyRelationType.DEPENDS_ON for d in res.dependencies)
    assert res.dependency_graph_stats["total_dependency_edges"] == len(res.dependencies)

    # 3. Actor and condition extraction for EXC-001 (REQ-004)
    exc_001 = [r for r in res.requirements if r.requirement_id == "REQ-004"][0]
    assert exc_001.actor == "Employees"
    assert (exc_001.action or "").lower() == "bypass"
    assert exc_001.scope == "MFA authentication"
    assert exc_001.condition is not None
    assert "approved emergency access exception" in exc_001.condition.lower()

    # 3. POL-002 and EXC-003 must remain distinct (not duplicated or falsely conflicted)
    assert not any(
        d.relationship_type in (DependencyRelationType.DUPLICATES, DependencyRelationType.CONFLICTS_WITH)
        for d in res.dependencies
    )


def test_unstructured_policy_diagnostic_refinements(tmp_path: Path):
    p1 = tmp_path / "unstructured_access.txt"
    p1.write_text(
        "Access Governance Policy\n"
        "This policy applies to all system owners, including temporary staff and contractors who have access.\n\n"
        "Employees working with the organization's banking applications are expected to use multi-factor authentication "
        "whenever they access systems containing customer or financial information.\n\n"
        "Activities performed through employee accounts must be recorded. "
        "These records must be retained for 90 days.\n",
        encoding="utf-8",
    )

    p2 = tmp_path / "unstructured_exception.txt"
    p2.write_text(
        "Emergency Access Exception Policy\n\n"
        "Employees with approved emergency access exceptions may temporarily bypass multi-factor authentication.\n\n"
        "Employees must return to standard authentication once normal operations are restored.\n",
        encoding="utf-8",
    )

    res = ControlExtractionPipeline().run_files([p1, p2])

    # 1. Malformed prose department must NOT be captured
    assert res.policy_metadata_list[0].department is None

    # 2. "are expected to use..." is a complete anchor obligation
    mfa_reqs = [r for r in res.requirements if "expected to use multi-factor authentication" in r.requirement_text.lower()]
    assert len(mfa_reqs) == 1
    mfa_req = mfa_reqs[0]
    assert mfa_req.actor == "Employees"
    assert (mfa_req.action or "").lower() == "use"
    assert (mfa_req.scope or "").lower() == "multi-factor authentication"
    assert mfa_req.condition is not None
    assert "whenever they access" in mfa_req.condition.lower()

    # 3. "Activities performed..." must NOT set actor="Activities", and "These records..." resolves to it
    act_reqs = [r for r in res.requirements if "activities performed through employee accounts" in r.requirement_text.lower()]
    assert len(act_reqs) == 1
    assert act_reqs[0].actor is None
    assert act_reqs[0].retention_period is not None
    assert "90 days" in act_reqs[0].retention_period.lower()

    # 4. Restoration sentence must NOT be classified as EXCEPTION_TO
    exc_deps = [d for d in res.dependencies if d.relationship_type == DependencyRelationType.EXCEPTION_TO]
    assert not any("return to standard authentication" in d.evidence.lower() for d in exc_deps)
