"""Offline evaluation readiness and synthetic evidence pilot."""
import json
import sqlite3
from src.db_connector import BankDatabaseRegistry
from collections import Counter
from bench.first20_sources import batches, out, base
from src.models import ExtractionResult
from src.evaluation.compiler import RequirementIRCompiler
from src.evaluation.evaluator import ControlEvaluator
from src.evaluation.ir import RequirementIR
from src.evaluation.agents.orchestrator import EvidenceOrchestrator
from src.evaluation.agents.governance import GovernanceController
from src.evaluation.coverage import CoverageRegistry
from src.file_connector import FileEvidenceRegistry


def run():
    out.mkdir(exist_ok=True)
    summary, pilot = {}, []
    db = BankDatabaseRegistry(base.parent)
    with sqlite3.connect((base.parent/"bank_core.db").as_uri()+"?mode=ro", uri=True) as con:
        entities = con.execute("SELECT vulnerability_id, upper(severity) FROM db_vulnerabilities WHERE discovered_at <= '2026-12-13'").fetchall()
    database = []
    registry = FileEvidenceRegistry()
    for prefix in ["VM-02", "VM-04", "VM-05", "VM-06"]:
        file = next((base.parent / "ai_controls_unstructured_sample_evidence").rglob(prefix+"*"))
        registry.register_source(prefix, file)
    chunks, logs, manifest = registry.select_evidence()
    for i, (folder, _) in enumerate(batches, 1):
        data = folder if i == 1 else folder/"updated"
        result = ExtractionResult.model_validate_json((data/"extraction.json").read_bytes())
        rules = RequirementIRCompiler().compile_all(result.requirements, result.dependencies)
        checks = []
        for rule in rules:
            RequirementIR.model_validate_json(rule.model_dump_json())
            empty = ControlEvaluator().evaluate(rule, "NO_EVIDENCE", [], as_of="2026-12-13")
            checks.append(dict(id=rule.requirement_id, status=empty.verdict.value,
                               gaps=len(rule.binding_gaps), atoms=len(rule.atoms)))
            tiers = {"REQ-216":"CRITICAL", "REQ-217":"HIGH", "REQ-218":"MEDIUM", "REQ-219":"LOW"}
            if i == 1 and rule.requirement_id in tiers:
                tier = tiers[rule.requirement_id]
                source = rule.normalized.source_requirement
                assert source.requirement_text.upper().startswith(tier+" VULNERABILITIES")
                for entity, severity in entities:
                    if severity != tier:
                        continue
                    evaluator = EvidenceOrchestrator(db_registry=db, coverage=CoverageRegistry(),
                        governance=GovernanceController(), mode="M1")
                    rep = evaluator.evaluate_requirement(rule, entity_id=entity, as_of="2026-12-13")
                    database.append(rep.model_dump(mode="json"))
            if i == 1 and rule.requirement_id in ("REQ-216", "REQ-217", "REQ-218"):
                entity = {"REQ-216":"V-1001","REQ-217":"V-1002","REQ-218":"V-1003"}[rule.requirement_id]
                engine = EvidenceOrchestrator(db_registry=None, coverage=CoverageRegistry(),
                                              governance=GovernanceController(), mode="M1")
                report = engine.evaluate_requirement(rule, entity_id=entity, doc_chunks=chunks,
                    log_lines_by_source=logs, source_manifest=manifest, as_of="2026-11-28")
                pilot.append(report.model_dump(mode="json"))
        summary[i] = checks
        print(i, len(rules), Counter(c["status"] for c in checks))
    (out/"readiness.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    (out/"pilot.json").write_text(json.dumps(pilot, indent=2), encoding="utf8")
    (out/"database.json").write_text(json.dumps(database, indent=2), encoding="utf8")
    print("Database", len(entities), Counter(x["result"]["verdict"] for x in database))
    for report in pilot:
        print(report["result"]["verdict"],report["binding_status"],report["binding_reason"][:120])


if __name__ == "__main__":
    run()
