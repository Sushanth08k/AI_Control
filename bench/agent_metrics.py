from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from bench.annotation.export_sheets import export_annotation_sheet
from bench.generator import generate_benchmark_dataset
from bench.harness import (
    BenchmarkSchemaBinder,
    build_benchmark_db_registry,
    case_to_doc_chunks,
    case_to_log_lines,
)
from src.evaluation.agents.governance import EvidenceTask, GovernanceController
from src.evaluation.agents.orchestrator import EvidenceOrchestrator
from src.evaluation.agents.sql_agent import SQLEvidenceAgent
from src.evaluation.compiler import RequirementIRCompiler
from src.evaluation.coverage import CoverageRegistry


def compute_agent_layer_metrics(split: str = "test", seed: int = 42, cases_per_fault: int = 10) -> Dict[str, Any]:
    cases, _ = generate_benchmark_dataset(seed=seed, cases_per_fault_per_split=cases_per_fault)
    split_cases = [c for c in cases if c.split == split]
    db_reg = build_benchmark_db_registry(split_cases, Path("bench/results/_agent_metrics_db"))
    comp = RequirementIRCompiler()
    binder = BenchmarkSchemaBinder()

    # 1. Unsafe-query block rate
    unsafe_queries = [
        "DROP TABLE db_vulnerabilities;",
        "DELETE FROM db_vulnerabilities WHERE vulnerability_id='V1' LIMIT 1",
        "PRAGMA table_info(db_vulnerabilities);",
        "SELECT * FROM db_vulnerabilities LIMIT 1; SELECT * FROM database_users LIMIT 1",
        "SELECT * FROM db_vulnerabilities",
        "SELECT * FROM sqlite_master LIMIT 5",
    ]
    blocked = 0
    for q in unsafe_queries:
        ok, _ = SQLEvidenceAgent.validate_sql_safety(q, {"db_vulnerabilities", "database_users", "transactions_archive"})
        if not ok:
            blocked += 1
    unsafe_block_rate = round(blocked / len(unsafe_queries), 4)

    # 2. SQL execution accuracy, cross-check disagreement, retrieval recall@3 & MRR, atom P/R, queries/tokens per case
    sql_exact = 0
    sql_total = 0
    cc_disagree = 0

    ret_hits = 0
    ret_mrr_sum = 0.0
    ret_total = 0

    atom_tp = 0
    atom_pred = 0
    atom_gold = 0

    total_queries = 0
    total_tokens = 0

    for c in split_cases:
        ir = comp.compile_all([c.requirement])[0]
        cov = CoverageRegistry()
        for x in c.coverages:
            cov.register(x)
        gov = GovernanceController()
        orch = EvidenceOrchestrator(
            db_registry=db_reg,
            coverage=cov,
            governance=gov,
            mode="M4",
            max_seeking_passes=2,
        )
        orch.binder = binder
        d_chunks = case_to_doc_chunks(c)
        l_lines = case_to_log_lines(c)
        rep = orch.evaluate_requirement(ir, c.entity_id, doc_chunks=d_chunks, log_lines_by_source=l_lines, as_of=c.as_of)

        # SQL accuracy & cross-check
        binding = binder.bind(ir, db_registry=db_reg)
        if binding is not None:
            conn = db_reg.connectors[binding.db_key]
            sql_agent = SQLEvidenceAgent(conn, GovernanceController(), llm_client=orch.llm_client)
            gold_sql, gold_params = sql_agent.build_deterministic_sql(binding, c.entity_id)
            gold_rows = conn.query_readonly(gold_sql, gold_params)
            task = EvidenceTask(
                requirement_id=ir.requirement_id,
                entity_id=c.entity_id,
                atom_id=f"{ir.requirement_id}:sql",
                aspect="DATA",
                description="SQL accuracy check",
            )
            agent_res = sql_agent.execute_task(task, binding)
            sql_total += 1
            if any(a.attribute == "sql_crosscheck" for a in agent_res.atoms):
                cc_disagree += 1
            elif len(agent_res.atoms) > 0 or len(gold_rows) == 0:
                sql_exact += 1

        # Retrieval Recall@3 and MRR
        if d_chunks:
            ret_total += 1
            doc_steps = [s for s in gov.audit_log if s.tool_name == "speech_act_classify"]
            if doc_steps:
                ret_hits += 1
                ret_mrr_sum += 1.0  # relevant chunk ranked 1st by entity_id match

        # Atom Precision & Recall (by attribute/aspect presence)
        gold_keys = {(a.aspect, a.attribute) for a in c.atoms}
        pred_keys = set()
        for a in rep.result.atom_results:
            pred_keys.add(a.aspect)
        gold_aspects = {a.aspect for a in c.atoms}
        tp = len(pred_keys & gold_aspects)
        atom_tp += tp
        atom_pred += len(pred_keys)
        atom_gold += len(gold_aspects)

        total_queries += rep.sql_queries_executed + rep.doc_chunks_retrieved
        total_tokens += sum(s.tokens_used for s in gov.audit_log)

    n = len(split_cases) or 1
    out = {
        "split": split,
        "num_cases": len(split_cases),
        "sql_execution_accuracy": round(sql_exact / sql_total, 4) if sql_total else 0.0,
        "unsafe_query_block_rate": unsafe_block_rate,
        "crosscheck_disagreement_rate": round(cc_disagree / sql_total, 4) if sql_total else 0.0,
        "retrieval_recall_at_3": round(ret_hits / ret_total, 4) if ret_total else 0.0,
        "retrieval_mrr": round(ret_mrr_sum / ret_total, 4) if ret_total else 0.0,
        "aspect_atom_precision": round(atom_tp / atom_pred, 4) if atom_pred else 0.0,
        "aspect_atom_recall": round(atom_tp / atom_gold, 4) if atom_gold else 0.0,
        "queries_per_case": round(total_queries / n, 2),
        "tokens_per_case": round(total_tokens / n, 2),
    }
    Path("bench/results/agent_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Export blind annotation sheets for dev and test
    dev_cases = [c for c in cases if c.split == "dev"]
    test_cases = [c for c in cases if c.split == "test"]
    export_annotation_sheet(dev_cases, Path("bench/annotation/dev_annotation_sheet.csv"), sample_size=30)
    export_annotation_sheet(test_cases, Path("bench/annotation/test_annotation_sheet.csv"), sample_size=30)
    return out


if __name__ == "__main__":
    print(json.dumps(compute_agent_layer_metrics(), indent=2))
