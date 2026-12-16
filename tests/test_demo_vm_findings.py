"""V-1001..V-1003 in the isolated Vulnerability Management demo database.

Checks that the inserted rows hold exactly the documented values (and NULL elsewhere), and
that M1 separates finding status from validation evidence for each of them.
"""
import json
import sqlite3
from pathlib import Path

import pytest

from src.db_connector import BankDatabaseRegistry
from src.evaluation.compiler import RequirementIRCompiler
from src.evaluation.runner import evaluate_requirement_m1
from src.file_connector import FileEvidenceRegistry
from src.pipeline import ControlExtractionPipeline

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "datasets" / "demo"
VM_DB = DEMO / "vulnerability_management" / "db"
BUNDLE = ROOT / "ai_controls_unstructured_sample_evidence" / "vulnerability_management"


def _rows():
    if not (VM_DB / "bank_core.db").exists():
        return {}
    con = sqlite3.connect(f"file:{(VM_DB / 'bank_core.db').as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        return {r["vulnerability_id"]: dict(r) for r in
                con.execute("SELECT * FROM db_vulnerabilities WHERE vulnerability_id LIKE 'V-%'")}
    finally:
        con.close()


pytestmark = pytest.mark.skipif(len(_rows()) != 3, reason="Option B demo rows not built.")


def test_rows_hold_only_documented_values_and_sources_verify():
    from bench.build_demo_datasets import DOCUMENTED_FINDINGS, verify_quotes

    verify_quotes()  # every quoted source line still contains its quote
    rows = _rows()
    manifest = json.loads((DEMO / "manifest.json").read_text(encoding="utf-8"))
    inserted = {c["vulnerability_id"]: c for c in manifest["domains"]["vulnerability_management"]["changes"]
                if c["type"] == "row_inserted"}
    for entity, fields in DOCUMENTED_FINDINGS.items():
        row = rows[entity]
        for column, value in row.items():
            if column == "vulnerability_id":
                continue
            if column in fields:
                assert value == fields[column][0], (entity, column)
                assert inserted[entity]["fields"][column]["sources"], (entity, column)
            else:
                assert value is None, f"{entity}.{column} must stay NULL (no default applied)"
        assert row["cve_id"] is None and row["cvss_score"] is None


def test_original_database_is_untouched_and_schema_change_is_isolated():
    manifest = json.loads((DEMO / "manifest.json").read_text(encoding="utf-8"))
    from bench.build_demo_datasets import sha256

    assert sha256(ROOT / "bank_core.db") == manifest["originals"]["bank_core.db"]["sha256"]
    con = sqlite3.connect(f"file:{(ROOT / 'bank_core.db').as_posix()}?mode=ro", uri=True)
    notnull = {r[1]: r[3] for r in con.execute("PRAGMA table_info(db_vulnerabilities)")}
    source_rows = con.execute("SELECT COUNT(*) FROM db_vulnerabilities WHERE vulnerability_id LIKE 'VULN-%'").fetchone()[0]
    con.close()
    assert notnull["cve_id"] == 1 and notnull["cvss_score"] == 1  # original keeps NOT NULL
    demo = sqlite3.connect(f"file:{(VM_DB / 'bank_core.db').as_posix()}?mode=ro", uri=True)
    demo_info = {r[1]: r for r in demo.execute("PRAGMA table_info(db_vulnerabilities)")}
    original_rows = demo.execute("SELECT COUNT(*) FROM db_vulnerabilities WHERE vulnerability_id LIKE 'VULN-%'").fetchone()[0]
    demo.close()
    assert demo_info["cve_id"][3] == 0 and demo_info["cvss_score"][3] == 0
    assert demo_info["database_name"][3] == 1 and demo_info["severity"][3] == 1  # nothing else relaxed
    assert original_rows == source_rows  # every original row is copied; only V-* rows are added


@pytest.fixture(scope="module")
def vm_setup():
    result = ControlExtractionPipeline(use_embeddings=False).run_file(BUNDLE / "VM-01_vulnerability_management_policy.pdf")
    irs = RequirementIRCompiler().compile_all(result.requirements, result.dependencies)
    files = FileEvidenceRegistry()
    files.register_source("vulnerability_management", BUNDLE, domain="vulnerability_management")
    chunks, logs, manifest = files.select_evidence(["vulnerability_management"])
    db = BankDatabaseRegistry(VM_DB)

    def run(text_start: str, entity: str):
        ir = next(i for i in irs if i.normalized.source_requirement.requirement_text.startswith(text_start))
        return evaluate_requirement_m1(ir, entity, db, chunks, logs, manifest, as_of="2026-11-28").result

    return run


def _data(result):
    return next(a for a in result.atom_results if a.aspect == "DATA")


def test_v1001_open_critical_overdue_and_validation_not_yet_applicable(vm_setup):
    sla = vm_setup("Critical findings must be remediated", "V-1001")
    assert _data(sla).status.value == "VIOLATED" and sla.verdict.value == "FAIL"  # 18 days > 7
    val = vm_setup("A finding cannot be marked remediated", "V-1001")
    assert _data(val).status.value == "UNKNOWN" and val.verdict.value == "INCONCLUSIVE"


def test_v1002_in_progress_high_within_target_is_not_passed_on_status(vm_setup):
    sla = vm_setup("High findings must be addressed", "V-1002")
    assert _data(sla).status.value == "SATISFIED"  # 27 days <= 30 as of 2026-11-28
    val = vm_setup("A finding cannot be marked remediated", "V-1002")
    assert val.verdict.value == "INCONCLUSIVE"


def test_v1003_closed_without_validation_fails_validation_but_status_alone_proves_nothing(vm_setup):
    val = vm_setup("A finding cannot be marked remediated", "V-1003")
    assert _data(val).status.value == "VIOLATED" and val.verdict.value == "FAIL"
    assert "remediation_verified=0" in _data(val).explanation
    sla = vm_setup("Medium findings must be addressed", "V-1003")
    assert _data(sla).status.value == "UNKNOWN"  # CLOSED with no remediation date
    assert sla.verdict.value != "PASS"
