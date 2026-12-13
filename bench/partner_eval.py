from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from src.db_connector import BankDatabaseRegistry
from src.evaluation.agents.governance import GovernanceController
from src.evaluation.agents.orchestrator import EvidenceOrchestrator
from src.evaluation.compiler import RequirementIRCompiler
from src.evaluation.coverage import CoverageRegistry, SourceCoverage
from src.evaluation.evaluator import Verdict
from src.file_connector import ExtractedContentUnit, FileEvidenceConnector
from src.models import ControlRequirement, ModalityType


def _load_partner_chunks() -> tuple[List[ExtractedContentUnit], Dict[str, List[str]]]:
    conn = FileEvidenceConnector("partner_bundle", "ai_controls_unstructured_sample_evidence")
    _, docs = conn.discover_and_extract()
    chunks: List[ExtractedContentUnit] = []
    log_lines: Dict[str, List[str]] = {}
    for doc in docs:
        if doc.metadata.file_type == ".log":
            lines = [u.extracted_text for u in doc.content_units if u.extracted_text.strip()]
            log_lines[doc.metadata.document_name] = lines
        else:
            chunks.extend(doc.content_units)
    return chunks, log_lines


def run_partner_scenarios(output_path: Path | None = None) -> Dict[str, Any]:
    db_reg = BankDatabaseRegistry(".")
    chunks, log_lines = _load_partner_chunks()
    comp = RequirementIRCompiler()

    vm_req = ControlRequirement(
        requirement_id="REQ-PARTNER-VM",
        requirement_text="Critical vulnerabilities must be remediated within 7 calendar days unless CISO approves an exception.",
        modality=ModalityType.MANDATORY,
        action="remediated",
        scope="Critical vulnerabilities",
        deadline="within 7 calendar days",
        exception="Approved exception with approver, approval date, and expiry",
        approval_requirement="CISO",
    )
    da_req = ControlRequirement(
        requirement_id="REQ-PARTNER-DA",
        requirement_text="Archived batches must be retained for 7 years with checksum verification and Data Governance disposition approval.",
        modality=ModalityType.MANDATORY,
        action="verified",
        scope="Archived batches",
        retention_period="7 years",
        approval_requirement="Data Governance Committee",
    )

    irs = comp.compile_all([vm_req, da_req])
    vm_ir, da_ir = irs[0], irs[1]

    cov = CoverageRegistry()
    cov.register(
        SourceCoverage(
            source_id="VM-04_patch_remediation.log",
            entities_covered=["VULN-001", "VULN-002", "VULN-003"],
            completeness="partial",
        )
    )

    scenarios = [
        {
            "scenario": "Vulnerability Management",
            "requirement_id": vm_ir.requirement_id,
            "entity_id": "VULN-001",
            "readme_gold": "FAIL",
            "readme_note": "Critical finding open beyond 7-day target without approved exception",
            "ir": vm_ir,
        },
        {
            "scenario": "Vulnerability Management",
            "requirement_id": vm_ir.requirement_id,
            "entity_id": "VULN-002",
            "readme_gold": "INCONCLUSIVE",
            "readme_note": "Closed finding lacks validation evidence in partial log",
            "ir": vm_ir,
        },
        {
            "scenario": "Vulnerability Management",
            "requirement_id": vm_ir.requirement_id,
            "entity_id": "VULN-003",
            "readme_gold": "INCONCLUSIVE",
            "readme_note": "Exception email is acknowledgement only, not approval",
            "ir": vm_ir,
        },
        {
            "scenario": "Data Archival",
            "requirement_id": da_ir.requirement_id,
            "entity_id": "ARC-2026-041",
            "readme_gold": "INCONCLUSIVE",
            "readme_note": "Transfer and checksum evidence exists, but disposition approval is not established",
            "ir": da_ir,
        },
    ]

    results: List[Dict[str, Any]] = []
    for sc in scenarios:
        row: Dict[str, Any] = {
            "source_type": "partner_provided_test_data",
            "scenario": sc["scenario"],
            "requirement_id": sc["requirement_id"],
            "entity_id": sc["entity_id"],
            "readme_gold": sc["readme_gold"],
            "readme_note": sc["readme_note"],
        }
        for mode in ("M1", "M4"):
            orch = EvidenceOrchestrator(
                db_registry=db_reg,
                coverage=cov,
                governance=GovernanceController(),
                mode=mode,
                max_seeking_passes=2 if mode == "M4" else 1,
            )
            rep = orch.evaluate_requirement(
                sc["ir"],
                sc["entity_id"],
                doc_chunks=chunks,
                log_lines_by_source=log_lines,
                as_of="2026-12-01",
            )
            row[f"{mode}_verdict"] = rep.result.verdict.value
            row[f"{mode}_matches_gold"] = rep.result.verdict.value == sc["readme_gold"]
            row[f"{mode}_llm_calls"] = rep.llm_agent_calls_made
            row[f"{mode}_sql_queries"] = rep.sql_queries_executed
            row[f"{mode}_doc_retrievals"] = rep.doc_chunks_retrieved
        results.append(row)

    payload = {
        "source_type": "partner_provided_test_data",
        "num_cases": len(results),
        "M1_matches": sum(1 for r in results if r["M1_matches_gold"]),
        "M4_matches": sum(1 for r in results if r["M4_matches_gold"]),
        "cases": results,
    }
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    print(json.dumps(run_partner_scenarios(Path("bench/results/partner_results.json")), indent=2))
