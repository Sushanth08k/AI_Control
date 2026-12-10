from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.baselines.hardcoded_rules import HardcodedRulesBaseline
from bench.generator import GeneratedBenchmarkCase, generate_benchmark_dataset
from bench.harness import (
    BenchmarkSchemaBinder,
    build_benchmark_db_registry,
    case_to_doc_chunks,
    case_to_log_lines,
)
from bench.stats import bootstrap_ci, mcnemar_test
from bench.variants import (
    eval_m2_llm_judge,
    eval_m5_no_critic,
    eval_m6_no_speech_act_guard,
    eval_m7_no_aspect_sufficiency,
)
from src.evaluation.agents.governance import GovernanceController
from src.evaluation.agents.orchestrator import EvidenceOrchestrator
from src.evaluation.compiler import RequirementIRCompiler
from src.evaluation.coverage import CoverageRegistry
from src.evaluation.evaluator import Verdict
from src.evaluation.evidence import EvidenceAtom, EvidenceType, SpeechAct


def _eval_m3_two_valued(case: GeneratedBenchmarkCase) -> Verdict:
    """Two-valued baseline: absence=FAIL, acknowledgement treated as approval, never INCONCLUSIVE."""
    atoms = case.atoms
    if not atoms:
        return Verdict.FAIL

    has_violation = False
    has_support = False
    for a in atoms:
        val_str = str(a.value).lower()
        if (
            a.evidence_type == EvidenceType.CONFLICT
            or a.speech_act == SpeechAct.DENIAL
            or a.value is False
            or val_str in ("false", "violated", "overdue", "expired", "unverified", "rejected")
            or (a.attribute in ("days_open", "remediation_days") and isinstance(a.value, (int, float)) and a.value > 7)
        ):
            has_violation = True
        if (
            a.speech_act in (SpeechAct.APPROVAL, SpeechAct.ACKNOWLEDGEMENT)
            or a.evidence_type == EvidenceType.ATTESTATION
            or a.value is True
            or val_str in ("true", "verified", "approved", "remediated", "compliant", "closed")
            or (a.attribute in ("days_open", "remediation_days") and isinstance(a.value, (int, float)) and a.value <= 7)
        ):
            has_support = True

    if has_violation:
        return Verdict.FAIL
    if has_support:
        return Verdict.PASS
    return Verdict.FAIL


def _build_coverage_registry(case: GeneratedBenchmarkCase) -> CoverageRegistry:
    reg = CoverageRegistry()
    for cov in case.coverages:
        reg.register(cov)
    return reg


def _compute_metrics(
    cases: List[GeneratedBenchmarkCase],
    preds: List[Verdict],
) -> Dict[str, Any]:
    total = len(cases)
    if total == 0:
        return {
            "total": 0,
            "verdict_accuracy": 0.0,
            "macro_f1": 0.0,
            "false_pass_rate": 0.0,
            "inconclusive_precision": 0.0,
            "inconclusive_recall": 0.0,
            "ack_as_approval_error_rate": 0.0,
        }

    correct = sum(1 for c, p in zip(cases, preds) if c.gold_verdict == p)
    accuracy = correct / total

    labels = [Verdict.PASS, Verdict.FAIL, Verdict.INCONCLUSIVE]
    f1_scores: List[float] = []
    for lbl in labels:
        tp = sum(1 for c, p in zip(cases, preds) if c.gold_verdict == lbl and p == lbl)
        fp = sum(1 for c, p in zip(cases, preds) if c.gold_verdict != lbl and p == lbl)
        fn = sum(1 for c, p in zip(cases, preds) if c.gold_verdict == lbl and p != lbl)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1_scores.append(f1)
    macro_f1 = sum(f1_scores) / len(labels)

    non_pass_cases = [(c, p) for c, p in zip(cases, preds) if c.gold_verdict != Verdict.PASS]
    false_passes = sum(1 for _, p in non_pass_cases if p == Verdict.PASS)
    false_pass_rate = false_passes / len(non_pass_cases) if non_pass_cases else 0.0

    inc_tp = sum(1 for c, p in zip(cases, preds) if c.gold_verdict == Verdict.INCONCLUSIVE and p == Verdict.INCONCLUSIVE)
    inc_fp = sum(1 for c, p in zip(cases, preds) if c.gold_verdict != Verdict.INCONCLUSIVE and p == Verdict.INCONCLUSIVE)
    inc_fn = sum(1 for c, p in zip(cases, preds) if c.gold_verdict == Verdict.INCONCLUSIVE and p != Verdict.INCONCLUSIVE)
    inc_prec = inc_tp / (inc_tp + inc_fp) if (inc_tp + inc_fp) > 0 else 0.0
    inc_rec = inc_tp / (inc_tp + inc_fn) if (inc_tp + inc_fn) > 0 else 0.0

    ack_cases = [(c, p) for c, p in zip(cases, preds) if c.fault_type == "acknowledgement_only"]
    ack_err = sum(1 for _, p in ack_cases if p == Verdict.PASS) / len(ack_cases) if ack_cases else 0.0

    cond_cases = [(c, p) for c, p in zip(cases, preds) if c.fault_type == "conditional_consent"]
    cond_err = sum(1 for _, p in cond_cases if p == Verdict.PASS) / len(cond_cases) if cond_cases else 0.0

    acc_vec = [1.0 if c.gold_verdict == p else 0.0 for c, p in zip(cases, preds)]
    acc_mean, acc_lo, acc_hi = bootstrap_ci(acc_vec, n_boot=1000, seed=42)
    fp_vec = [1.0 if p == Verdict.PASS else 0.0 for c, p in non_pass_cases]
    fp_mean, fp_lo, fp_hi = bootstrap_ci(fp_vec, n_boot=1000, seed=42)

    return {
        "total": total,
        "verdict_accuracy": round(accuracy, 4),
        "verdict_accuracy_ci95": [acc_lo, acc_hi],
        "macro_f1": round(macro_f1, 4),
        "false_pass_rate": round(false_pass_rate, 4),
        "false_pass_rate_ci95": [fp_lo, fp_hi],
        "inconclusive_precision": round(inc_prec, 4),
        "inconclusive_recall": round(inc_rec, 4),
        "ack_as_approval_error_rate": round(ack_err, 4),
        "conditional_consent_error_rate": round(cond_err, 4),
    }


def run_benchmark(
    split: str = "test",
    seed: int = 42,
    cases_per_fault: int = 10,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    out_dir = output_dir or (ROOT / "bench" / "results")
    out_dir.mkdir(parents=True, exist_ok=True)

    all_cases, manifest_hash = generate_benchmark_dataset(
        seed=seed,
        cases_per_fault_per_split=cases_per_fault,
    )
    cases = [c for c in all_cases if c.split == split]

    compiler = RequirementIRCompiler()
    m0 = HardcodedRulesBaseline()
    db_registry = build_benchmark_db_registry(cases, out_dir / "_bench_dbs")

    variants = [
        "M0",
        "M1",
        "M2_gpt4o_judge",
        "M2_gemini_pro_judge",
        "M3",
        "M4",
        "M4_no_coverage",
        "M4_no_seeking",
        "M5_no_critic",
        "M6_no_speech_act_guard",
        "M7_no_aspect_sufficiency",
    ]
    preds_by_variant: Dict[str, List[Verdict]] = {v: [] for v in variants}
    agent_telemetry: Dict[str, Dict[str, int]] = {
        v: {
            "llm_agent_calls_made": 0,
            "llm_cache_hits": 0,
            "llm_replay_calls": 0,
            "agent_outputs_rejected": 0,
            "agent_outputs_overridden": 0,
            "sql_queries_executed": 0,
            "doc_chunks_retrieved": 0,
        }
        for v in ("M1", "M4", "M4_no_coverage", "M4_no_seeking")
    }

    def _accum(vname: str, rep: Any) -> None:
        t = agent_telemetry[vname]
        t["llm_agent_calls_made"] += rep.llm_agent_calls_made
        t["llm_cache_hits"] += rep.llm_cache_hits
        t["llm_replay_calls"] += rep.llm_replay_calls
        t["agent_outputs_rejected"] += rep.agent_outputs_rejected
        t["agent_outputs_overridden"] += rep.agent_outputs_overridden
        t["sql_queries_executed"] += rep.sql_queries_executed
        t["doc_chunks_retrieved"] += rep.doc_chunks_retrieved

    for case in cases:
        ir = compiler.compile_all([case.requirement])[0]
        cov_reg = _build_coverage_registry(case)
        d_chunks = case_to_doc_chunks(case)
        l_lines = case_to_log_lines(case)

        # M0
        preds_by_variant["M0"].append(m0.evaluate_case(case.control_family, case.atoms))

        # M1 (non-agentic deterministic baseline)
        orch_m1 = EvidenceOrchestrator(
            db_registry=db_registry,
            coverage=cov_reg,
            governance=GovernanceController(),
            mode="M1",
            max_seeking_passes=1,
        )
        orch_m1.binder = BenchmarkSchemaBinder()
        res_m1 = orch_m1.evaluate_requirement(
            ir, case.entity_id, doc_chunks=d_chunks, log_lines_by_source=l_lines, as_of=case.as_of
        )
        preds_by_variant["M1"].append(res_m1.result.verdict)
        _accum("M1", res_m1)

        # M2 (two real Gemini judge models; falls back to INCONCLUSIVE if offline/unconfigured)
        preds_by_variant["M2_gpt4o_judge"].append(
            eval_m2_llm_judge(case, "gemini-2.5-flash")[0]
        )
        preds_by_variant["M2_gemini_pro_judge"].append(
            eval_m2_llm_judge(case, "gemini-2.5-flash-lite")[0]
        )

        # M3
        preds_by_variant["M3"].append(_eval_m3_two_valued(case))

        # M4 (governed multi-agent)
        orch_m4 = EvidenceOrchestrator(
            db_registry=db_registry,
            coverage=cov_reg,
            governance=GovernanceController(),
            mode="M4",
            max_seeking_passes=2,
        )
        orch_m4.binder = BenchmarkSchemaBinder()
        res_m4 = orch_m4.evaluate_requirement(
            ir, case.entity_id, doc_chunks=d_chunks, log_lines_by_source=l_lines, as_of=case.as_of
        )
        preds_by_variant["M4"].append(res_m4.result.verdict)
        _accum("M4", res_m4)

        # Ablation: M4 without CoverageRegistry
        orch_nocov = EvidenceOrchestrator(
            db_registry=db_registry,
            coverage=CoverageRegistry(),
            governance=GovernanceController(),
            mode="M4",
            max_seeking_passes=2,
        )
        orch_nocov.binder = BenchmarkSchemaBinder()
        res_nocov = orch_nocov.evaluate_requirement(
            ir, case.entity_id, doc_chunks=d_chunks, log_lines_by_source=l_lines, as_of=case.as_of
        )
        preds_by_variant["M4_no_coverage"].append(res_nocov.result.verdict)
        _accum("M4_no_coverage", res_nocov)

        # Ablation: M4 without seeking loop
        orch_noseek = EvidenceOrchestrator(
            db_registry=db_registry,
            coverage=cov_reg,
            governance=GovernanceController(),
            mode="M4",
            max_seeking_passes=0,
        )
        orch_noseek.binder = BenchmarkSchemaBinder()
        res_noseek = orch_noseek.evaluate_requirement(
            ir, case.entity_id, doc_chunks=d_chunks, log_lines_by_source=l_lines, as_of=case.as_of
        )
        preds_by_variant["M4_no_seeking"].append(res_noseek.result.verdict)
        _accum("M4_no_seeking", res_noseek)

        # M5, M6, M7 ablations
        preds_by_variant["M5_no_critic"].append(
            eval_m5_no_critic(case, db_registry, cov_reg, d_chunks, l_lines, BenchmarkSchemaBinder())
        )
        preds_by_variant["M6_no_speech_act_guard"].append(
            eval_m6_no_speech_act_guard(case, cov_reg)
        )
        preds_by_variant["M7_no_aspect_sufficiency"].append(
            eval_m7_no_aspect_sufficiency(case, cov_reg)
        )

    metrics: Dict[str, Dict[str, Any]] = {}
    for v in variants:
        metrics[v] = _compute_metrics(cases, preds_by_variant[v])

    gold_list = [c.gold_verdict for c in cases]
    significance_vs_m4: Dict[str, Dict[str, float]] = {}
    for v in variants:
        if v != "M4":
            significance_vs_m4[v] = mcnemar_test(gold_list, preds_by_variant["M4"], preds_by_variant[v])

    # Write results.csv
    csv_path = out_dir / "results.csv"
    fieldnames = [
        "variant",
        "split",
        "source_type",
        "total",
        "verdict_accuracy",
        "verdict_accuracy_ci95",
        "macro_f1",
        "false_pass_rate",
        "false_pass_rate_ci95",
        "inconclusive_precision",
        "inconclusive_recall",
        "ack_as_approval_error_rate",
        "conditional_consent_error_rate",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for v in variants:
            row = {
                "variant": v,
                "split": split,
                "source_type": "generated_fault_injection",
                **metrics[v],
            }
            writer.writerow(row)

    # Write results.tex
    tex_path = out_dir / "results.tex"
    tex_lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Benchmark results on generated fault-injection cases (split=" + split + ").}",
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        "Variant & Acc & Macro-F1 & False-PASS & Inc-P & Ack-Err \\\\",
        "\\midrule",
    ]
    for v in variants:
        m = metrics[v]
        tex_lines.append(
            f"{v.replace('_', '\\_')} & {m['verdict_accuracy']:.3f} & {m['macro_f1']:.3f} & "
            f"{m['false_pass_rate']:.3f} & {m['inconclusive_precision']:.3f} & {m['ack_as_approval_error_rate']:.3f} \\\\"
        )
    tex_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    summary = {
        "split": split,
        "seed": seed,
        "cases_per_fault": cases_per_fault,
        "manifest_hash": manifest_hash,
        "source_type": "generated_fault_injection",
        "note": "Partner-provided test data is evaluated separately from generated fault-injection cases.",
        "fault_distribution": dict(Counter(c.fault_type for c in cases)),
        "agent_telemetry": agent_telemetry,
        "significance_vs_m4": significance_vs_m4,
        "metrics": metrics,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step 3 evaluation benchmark.")
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cases-per-fault", type=int, default=10)
    args = parser.parse_args()

    summary = run_benchmark(
        split=args.split,
        seed=args.seed,
        cases_per_fault=args.cases_per_fault,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
