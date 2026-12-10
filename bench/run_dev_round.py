from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.doc_gen.generator import generate_control_libraries
from bench.generator import generate_benchmark_dataset
from bench.harness import (
    BenchmarkSchemaBinder,
    build_benchmark_db_registry,
    case_to_doc_chunks,
    case_to_log_lines,
)
from bench.metrics import (
    compute_ma_extraction_metrics,
    compute_me_confidence_metrics,
    library_bootstrap_ci,
)
from bench.stage1_eval import (
    _filter_active_reqs,
    evaluate_b4_llm_extraction,
    evaluate_fragment_linking_variant,
    evaluate_multidoc_and_graph,
    run_s0_library,
)
from bench.variants import eval_m2_llm_judge
from src.evaluation.agents.governance import GovernanceController
from src.evaluation.agents.orchestrator import EvidenceOrchestrator
from src.evaluation.compiler import RequirementIRCompiler
from src.evaluation.coverage import CoverageRegistry
from src.evaluation.evaluator import Verdict


def _load_env() -> None:
    env_p = ROOT / ".env"
    if env_p.exists():
        for ln in env_p.read_text(encoding="utf-8").splitlines():
            if "=" in ln and not ln.strip().startswith("#"):
                k, v = ln.split("=", 1)
                os.environ[k.strip()] = v.strip()


def run_dev_round(round_num: int = 1) -> Dict[str, Any]:
    _load_env()
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    libs, lib_split_hash = generate_control_libraries(
        ROOT / "bench" / "generated_libs",
        seeds=(42, 43, 44, 45, 46),
        libs_per_split_per_seed=4,
    )
    dev_libs = [l for l in libs if l.split == "dev"]

    # E1-E4 on DEV control document libraries
    s0_req_f1s: List[float] = []
    s0_times: List[float] = []
    assoc_scores: Dict[str, List[float]] = {m: [] for m in ("S0", "A1", "A6", "B1", "B2", "B3")}
    s0_leak: List[float] = []
    a3_leak: List[float] = []
    s0_spur: List[float] = []
    a4_spur: List[float] = []

    confs: List[float] = []
    corrs: List[int] = []
    rev_flags: List[bool] = []
    sample_errors: List[Dict[str, Any]] = []

    for lib in dev_libs:
        res, ms = run_s0_library(lib)
        s0_times.append(ms)
        raw_texts = [
            Path(d.file_path).read_text(encoding="utf-8", errors="replace")
            if d.fmt in ("txt", "md")
            else "\n".join(d.text_blocks)
            for d in lib.documents
        ]
        active_golds = [g for g in lib.gold_requirements if not g.is_superseded_or_archived]
        active_preds = _filter_active_reqs(res)
        ma = compute_ma_extraction_metrics(active_preds, active_golds, raw_texts)
        s0_req_f1s.append(ma["requirement_f1"])

        for r in active_preds:
            confs.append(float(r.confidence))
            rev_flags.append(bool(r.review_required))
            # Check if requirement matches any active gold requirement
            matched = any(
                g.action.lower() in (r.action or "").lower()
                and any(tok in (r.object or r.scope or "").lower() for tok in g.object.lower().split())
                for g in active_golds
            )
            corrs.append(1 if matched else 0)
            if not matched and len(sample_errors) < 30:
                sample_errors.append({
                    "library_id": lib.library_id,
                    "req_id": r.requirement_id,
                    "doc": ", ".join(r.document_names),
                    "text": r.requirement_text[:120],
                    "conf": r.confidence,
                    "review_required": r.review_required,
                    "reasons": r.review_reasons,
                })

        for m in assoc_scores:
            mb = evaluate_fragment_linking_variant(lib, res, m, sim_threshold=0.20)  # type: ignore[arg-type]
            assoc_scores[m].append(mb["association_accuracy"])

        md = evaluate_multidoc_and_graph(lib, res)
        s0_leak.append(md["S0_superseded_leakage"])
        a3_leak.append(md["A3_superseded_leakage"])
        s0_spur.append(md["S0_graph"]["spurious_edge_rate"])
        a4_spur.append(md["A4_graph"]["spurious_edge_rate"])

    # B4 real Gemini extraction on 4 representative DEV libraries (to stay within rate limits)
    b4_flash = [evaluate_b4_llm_extraction(lib, "gemini-2.5-flash", few_shot=False) for lib in dev_libs[:4]]
    b4_lite = [evaluate_b4_llm_extraction(lib, "gemini-2.5-flash-lite", few_shot=True) for lib in dev_libs[:4]]

    # M-E Confidence
    me_stats = compute_me_confidence_metrics(confs, corrs, rev_flags)

    # E5 Step 3 evaluation on DEV cases (including new F1 cases!)
    ev_cases, ev_split_hash = generate_benchmark_dataset(seed=42, cases_per_fault_per_split=5)
    dev_cases = [c for c in ev_cases if c.split == "dev"]
    db_reg = build_benchmark_db_registry(dev_cases, ROOT / "bench" / "results" / "_dev_db")
    comp = RequirementIRCompiler()

    m4_preds: List[Verdict] = []
    m1_preds: List[Verdict] = []
    m2_flash_preds: List[Verdict] = []
    m2_lite_preds: List[Verdict] = []
    m4_stats = {"calls": 0, "tokens": 0}

    for idx, c in enumerate(dev_cases):
        ir = comp.compile_all([c.requirement])[0]
        cov = CoverageRegistry()
        for x in c.coverages:
            cov.register(x)
        d_chunks = case_to_doc_chunks(c)
        l_lines = case_to_log_lines(c)

        om1 = EvidenceOrchestrator(db_registry=db_reg, coverage=cov, governance=GovernanceController(), mode="M1", max_seeking_passes=1)
        om1.binder = BenchmarkSchemaBinder()
        rm1 = om1.evaluate_requirement(ir, c.entity_id, doc_chunks=d_chunks, log_lines_by_source=l_lines, as_of=c.as_of)
        m1_preds.append(rm1.result.verdict)

        om4 = EvidenceOrchestrator(db_registry=db_reg, coverage=cov, governance=GovernanceController(), mode="M4", max_seeking_passes=2)
        om4.binder = BenchmarkSchemaBinder()
        rm4 = om4.evaluate_requirement(ir, c.entity_id, doc_chunks=d_chunks, log_lines_by_source=l_lines, as_of=c.as_of)
        m4_preds.append(rm4.result.verdict)
        m4_stats["calls"] += rm4.actual_api_calls
        m4_stats["tokens"] += rm4.input_tokens + rm4.output_tokens

        # Real M2 judges on first 28 cases (2 per fault type) to respect rate limits cleanly
        if idx < 28:
            v_fl, _ = eval_m2_llm_judge(c, "gemini-2.5-flash")
            v_lt, _ = eval_m2_llm_judge(c, "gemini-2.5-flash-lite")
            m2_flash_preds.append(v_fl)
            m2_lite_preds.append(v_lt)

    def _ev_summary(cases_sub, preds_sub):
        acc = sum(1 for c, p in zip(cases_sub, preds_sub) if c.gold_verdict == p) / max(len(cases_sub), 1)
        non_p = [(c, p) for c, p in zip(cases_sub, preds_sub) if c.gold_verdict != Verdict.PASS]
        fp = sum(1 for _, p in non_p if p == Verdict.PASS) / max(len(non_p), 1)
        inc_g = [(c, p) for c, p in zip(cases_sub, preds_sub) if c.gold_verdict == Verdict.INCONCLUSIVE]
        inc_r = sum(1 for _, p in inc_g if p == Verdict.INCONCLUSIVE) / max(len(inc_g), 1)
        return {"accuracy": round(acc, 4), "false_pass_rate": round(fp, 4), "inconclusive_recall": round(inc_r, 4)}

    assoc_ci = {m: library_bootstrap_ci(vals) for m, vals in assoc_scores.items()}
    s0_f1_ci = library_bootstrap_ci(s0_req_f1s)

    report = {
        "round": round_num,
        "split": "dev",
        "lib_split_hash": lib_split_hash,
        "ev_split_hash": ev_split_hash,
        "num_dev_libraries": len(dev_libs),
        "num_dev_evidence_cases": len(dev_cases),
        "S0_requirement_f1_ci95": s0_f1_ci,
        "B4_flash_req_f1": round(sum(x["ma"]["requirement_f1"] for x in b4_flash) / len(b4_flash), 4),
        "B4_lite_fewshot_req_f1": round(sum(x["ma"]["requirement_f1"] for x in b4_lite) / len(b4_lite), 4),
        "association_accuracy_ci95": assoc_ci,
        "S0_superseded_leakage": round(sum(s0_leak) / len(s0_leak), 4),
        "A3_superseded_leakage": round(sum(a3_leak) / len(a3_leak), 4),
        "S0_spurious_edge_rate": round(sum(s0_spur) / len(s0_spur), 4),
        "A4_spurious_edge_rate": round(sum(a4_spur) / len(a4_spur), 4),
        "M_E_confidence": me_stats,
        "step3_dev": {
            "M1": _ev_summary(dev_cases, m1_preds),
            "M4": _ev_summary(dev_cases, m4_preds),
            "M2_flash_sub28": _ev_summary(dev_cases[:28], m2_flash_preds),
            "M2_lite_sub28": _ev_summary(dev_cases[:28], m2_lite_preds),
            "M4_api_calls": m4_stats["calls"],
            "M4_tokens": m4_stats["tokens"],
        },
        "targets_check": {
            "T1_assoc_margin_over_best_B1_B3": round(assoc_ci["S0"][0] - max(assoc_ci["B1"][0], assoc_ci["B2"][0], assoc_ci["B3"][0]), 4),
            "T2_superseded_leakage_ok": (sum(s0_leak) / len(s0_leak)) <= 0.5 * max(sum(a3_leak) / len(a3_leak), 1e-6),
            "T3_spurious_edge_ok": (sum(s0_spur) / len(s0_spur)) <= 0.5 * max(sum(a4_spur) / len(a4_spur), 1e-6),
            "T4_ece_le_010": me_stats["ece"] <= 0.10,
            "T4_capture_ge_090": me_stats["review_capture_at_40pct"] >= 0.90,
            "T5_m4_false_pass": _ev_summary(dev_cases, m4_preds)["false_pass_rate"],
            "T5_m4_inc_recall": _ev_summary(dev_cases, m4_preds)["inconclusive_recall"],
        },
    }
    (res_dir / f"dev_round_{round_num}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    err_md = [f"# DEV Error Analysis Round {round_num}", "", f"Total sampled unmatched predictions: {len(sample_errors)}", ""]
    for se in sample_errors:
        err_md.append(f"- `{se['library_id']}` | `{se['doc']}` | conf={se['conf']:.2f} | review={se['review_required']} | `{se['text']}`")
    (res_dir / f"error_analysis_round_{round_num}.md").write_text("\n".join(err_md), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_dev_round(1)
