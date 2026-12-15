"""Regression tests for the demo evaluation runner and K1 evidence reporting.

The runner must not change what the engine decides: every verdict and atom it reports
equals a direct EvidenceOrchestrator call made with a fresh governance controller.
"""
from pathlib import Path

import pytest

from src.db_connector import BankDatabaseRegistry
from src.evaluation.agents.governance import GovernanceController
from src.evaluation.agents.orchestrator import EvidenceOrchestrator
from src.evaluation.compiler import RequirementIRCompiler
from src.evaluation.coverage import CoverageRegistry
from src.evaluation.runner import (
    DATA_ARCHIVAL,
    VULNERABILITY_MANAGEMENT,
    assign_domains,
    enumerate_entities,
    evaluate_controls,
    evaluate_requirement_m1,
)
from src.file_connector import FileEvidenceRegistry
from src.pipeline import ControlExtractionPipeline

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "ai_controls_unstructured_sample_evidence"
VM_POLICY = BUNDLE / "vulnerability_management" / "VM-01_vulnerability_management_policy.pdf"
TECH_POLICY = ROOT / "control_documents" / "POL-TECH-024_Vulnerability_and_Patch_Management_Control_Policy.pdf"

pytestmark = pytest.mark.skipif(
    not (BUNDLE.exists() and (ROOT / "bank_core.db").exists()),
    reason="Sample evidence bundle or bank databases not present.",
)


@pytest.fixture(scope="module")
def db():
    return BankDatabaseRegistry(ROOT)


@pytest.fixture(scope="module")
def files():
    registry = FileEvidenceRegistry()
    registry.register_source("data_archival", BUNDLE / "data_archival", domain=DATA_ARCHIVAL)
    registry.register_source(
        "vulnerability_management", BUNDLE / "vulnerability_management", domain=VULNERABILITY_MANAGEMENT
    )
    return registry


@pytest.fixture(scope="module")
def vm_result():
    return ControlExtractionPipeline(use_embeddings=False).run_file(VM_POLICY)


def test_report_carries_approved_and_rejected_atoms_with_provenance(vm_result, db, files):
    irs = RequirementIRCompiler().compile_all(vm_result.requirements, vm_result.dependencies)
    chunks, logs, manifest = files.select_evidence(["vulnerability_management"])
    reports = [
        evaluate_requirement_m1(ir, "VULN-001", db, chunks, logs, manifest, as_of="2026-11-28") for ir in irs
    ]
    atoms = [a for r in reports for a in r.evidence_atoms]
    sql_atoms = [a for a in atoms if a.provenance.sql_query]
    assert sql_atoms, "database evidence must be reported"
    assert all(a.provenance.table_name == "db_vulnerabilities" for a in sql_atoms)
    assert all(a.provenance.primary_key for a in sql_atoms)
    assert any(not a.approved_by_critic and a.critic_notes for a in atoms), "rejected atoms are kept with notes"
    for report in reports:
        reported = {a.atom_id for a in report.evidence_atoms}
        cited = {eid for check in report.result.atom_results for eid in check.evidence_atom_ids}
        assert cited <= reported, "every atom a check cites is in the report"


@pytest.mark.skipif(not TECH_POLICY.exists(), reason="POL-TECH-024 is not in the repository (control_documents/ is git-ignored).")
def test_shared_governance_exhausts_but_runner_does_not(db, files):
    result = ControlExtractionPipeline(use_embeddings=False).run_file(TECH_POLICY)
    irs = RequirementIRCompiler().compile_all(result.requirements, result.dependencies)
    chunks, logs, manifest = files.select_evidence(["vulnerability_management"])

    shared = EvidenceOrchestrator(db_registry=db, coverage=CoverageRegistry(),
                                  governance=GovernanceController(), mode="M1")
    with pytest.raises(PermissionError, match="Step budget exhausted"):
        for ir in irs:
            shared.evaluate_requirement(ir, entity_id="VULN-001", doc_chunks=chunks,
                                        log_lines_by_source=logs, source_manifest=manifest, as_of="2026-11-28")

    reports = [evaluate_requirement_m1(ir, "VULN-001", db, chunks, logs, manifest, "2026-11-28") for ir in irs]
    assert len(reports) == len(irs)


def test_runner_verdicts_equal_direct_engine_calls(vm_result, db, files):
    run = evaluate_controls(vm_result, files, db, as_of="2026-11-28", entity_override=["VULN-007", "V-1001"])
    irs = {ir.requirement_id: ir for ir in RequirementIRCompiler().compile_all(vm_result.requirements, vm_result.dependencies)}
    assert run.mode == "M1" and run.records
    entity_domain = {e.entity_id: e.domain for e in run.entities}
    for record in run.records:
        chunks, logs, manifest = files.select_evidence([entity_domain[record.entity_id]])
        direct = EvidenceOrchestrator(db_registry=db, coverage=CoverageRegistry(),
                                      governance=GovernanceController(), mode="M1").evaluate_requirement(
            irs[record.requirement_id], entity_id=record.entity_id, doc_chunks=chunks,
            log_lines_by_source=logs, source_manifest=manifest, as_of="2026-11-28")
        assert record.report.result.verdict == direct.result.verdict
        assert [(a.aspect, a.status) for a in record.report.result.atom_results] == \
            [(a.aspect, a.status) for a in direct.result.atom_results]


def test_domains_come_from_binder_tables(vm_result, db):
    irs = RequirementIRCompiler().compile_all(vm_result.requirements, vm_result.dependencies)
    assignments = assign_domains(irs, db)
    assert len(assignments) == len(irs)
    for a in assignments:
        if a.table == "bank_core.db_vulnerabilities":
            assert a.domain == VULNERABILITY_MANAGEMENT
        if a.binding_status != "resolved":
            assert a.table is None
    assert any(a.domain == VULNERABILITY_MANAGEMENT for a in assignments)


def test_entities_are_read_from_database_and_evidence(db, files):
    sources = {"vulnerability_management": ["vulnerability_management"], "data_archival": ["data_archival"]}
    vm, _ = enumerate_entities([VULNERABILITY_MANAGEMENT], db, files, sources)
    ids = {e.entity_id for e in vm}
    assert "VULN-001" in ids
    assert "V-1001" in ids  # seen in VM-02, not in the database
    assert all(e.origin for e in vm)
    da, skipped = enumerate_entities([DATA_ARCHIVAL], db, files, sources)
    assert "ARC-2026-041" in {e.entity_id for e in da}
    # The archive run id has a format the binder cannot type; it is reported, not guessed at.
    assert any(s.domain == DATA_ARCHIVAL for s in skipped)


DEMO = ROOT / "datasets" / "demo"


@pytest.mark.skipif(not (DEMO / "manifest.json").exists(), reason="Demo datasets not built.")
def test_demo_copies_leave_originals_untouched():
    import json
    from bench.build_demo_datasets import sha256

    manifest = json.loads((DEMO / "manifest.json").read_text(encoding="utf-8"))
    for name, info in manifest["originals"].items():
        assert sha256(ROOT / name) == info["sha256"], f"{name} changed since the demo copies were built"
    archival = manifest["domains"]["data_archival"]["files"]
    assert all(f["identical_to_original"] for f in archival.values()), "Data Archival copies must be exact"


@pytest.mark.skipif(not (DEMO / "manifest.json").exists(), reason="Demo datasets not built.")
@pytest.mark.parametrize("domain,policy,entity", [
    (DATA_ARCHIVAL, BUNDLE / "data_archival" / "DA-01_retention_and_disposition_policy.pdf", "ACC-001004"),
    (VULNERABILITY_MANAGEMENT, VM_POLICY, "VULN-007"),
])
def test_each_domain_dataset_initialises_and_evaluates(domain, policy, entity):
    registry = BankDatabaseRegistry(DEMO / domain / "db")
    statuses = registry.inspect_all()
    assert all(s.connected for s in statuses.values())
    files = FileEvidenceRegistry()
    files.register_source(domain, BUNDLE / domain, domain=domain)
    result = ControlExtractionPipeline(use_embeddings=False).run_file(policy)
    run = evaluate_controls(result, files, registry, as_of="2026-11-28",
                            db_registry_by_domain={domain: registry})
    assert run.records
    assert any(e.entity_id == entity for e in run.entities)
    assert {r.report.result.verdict.value for r in run.records} <= {"PASS", "FAIL", "INCONCLUSIVE", "NON_EVALUABLE"}


def test_no_cross_domain_evidence_and_entities_are_flagged(db, files):
    result = ControlExtractionPipeline(use_embeddings=False).run_file(VM_POLICY)
    run = evaluate_controls(result, files, db, as_of="2026-11-28")
    domain_of = {e.entity_id: e.domain for e in run.entities}
    prefix = {DATA_ARCHIVAL: "DA-", VULNERABILITY_MANAGEMENT: "VM-"}
    for record in run.records:
        consulted = [m.document_name for m in record.report.source_manifest if not m.document_name.endswith(".db")]
        assert consulted, "evidence folder of the entity's domain is registered automatically"
        assert all(name.startswith(prefix[domain_of[record.entity_id]]) for name in consulted), consulted
    flags = {e.entity_id: e.in_database for e in run.entities}
    assert flags["VULN-001"] is True
    assert flags["V-1001"] is False  # seen only in documents
    ids = [(e.entity_id.upper(), e.domain) for e in run.entities]
    assert len(ids) == len(set(ids)), "entities are deduplicated"


def test_manual_entities_join_only_matching_domain(vm_result, db, files):
    run = evaluate_controls(vm_result, files, db, as_of="2026-11-28",
                            entity_override=["VULN-001", "VULN-001", "ARC-2026-041", "run-x"])
    assert [(e.entity_id, e.domain, e.in_database) for e in run.entities if e.entity_id == "VULN-001"] == \
        [("VULN-001", VULNERABILITY_MANAGEMENT, True)]
    assert any(s.value == "run-x" for s in run.skipped_entities)
