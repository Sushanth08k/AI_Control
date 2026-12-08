from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from bench.generator import generate_benchmark_dataset
from bench.harness import BenchmarkSchemaBinder, build_benchmark_db_registry, case_to_doc_chunks, case_to_log_lines
from src.evaluation.agents.governance import GovernanceController
from src.evaluation.agents.orchestrator import EvidenceOrchestrator
from src.evaluation.compiler import RequirementIRCompiler
from src.evaluation.coverage import CoverageRegistry


def main() -> None:
    cases, _ = generate_benchmark_dataset(seed=42, cases_per_fault_per_split=10)
    dev = [c for c in cases if c.split == "dev"]
    db = build_benchmark_db_registry(dev, Path("bench/results/_err_db"))
    comp = RequirementIRCompiler()

    cm = defaultdict(int)
    by_ft = defaultdict(int)
    false_passes = []
    other_errors = []

    for c in dev:
        ir = comp.compile_all([c.requirement])[0]
        cov = CoverageRegistry()
        for x in c.coverages:
            cov.register(x)
        orch = EvidenceOrchestrator(
            db_registry=db,
            coverage=cov,
            governance=GovernanceController(),
            mode="M4",
            max_seeking_passes=2,
        )
        orch.binder = BenchmarkSchemaBinder()
        rep = orch.evaluate_requirement(
            ir,
            c.entity_id,
            doc_chunks=case_to_doc_chunks(c),
            log_lines_by_source=case_to_log_lines(c),
            as_of=c.as_of,
        )
        gold = c.gold_verdict.value
        pred = rep.result.verdict.value
        cm[f"{gold}->{pred}"] += 1
        if gold != pred:
            by_ft[c.fault_type] += 1
            info = {
                "case_id": c.case_id,
                "control_family": c.control_family,
                "fault_type": c.fault_type,
                "gold": gold,
                "pred": pred,
                "aspects": [(str(ac.aspect), str(ac.status)) for ac in rep.result.aspect_coverage],
                "atoms": [(a.atom_id, a.status.value, a.explanation) for a in rep.result.atom_results],
            }
            if pred == "PASS":
                false_passes.append(info)
            else:
                other_errors.append(info)

    print("CONFUSION MATRIX:", dict(cm))
    print("ERRORS BY FAULT_TYPE:", dict(by_ft))
    print(f"FALSE PASS COUNT: {len(false_passes)}")
    for fp in false_passes[:10]:
        print("FP:", json.dumps(fp))
    print(f"OTHER ERRORS COUNT: {len(other_errors)}")
    for oe in other_errors[:10]:
        print("OE:", json.dumps(oe))


if __name__ == "__main__":
    main()
