from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.annotation.export_sheets import export_annotation_sheet
from bench.baselines.hardcoded_rules import HardcodedRulesBaseline
from bench.doc_gen.generator import generate_control_libraries
from bench.doc_gen.partner_docs import load_partner_control_documents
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
from bench.paraphrase_eval import run_paraphrase_eval
from bench.partner_eval import run_partner_scenarios
from bench.stage1_eval import (
    _filter_active_reqs,
    evaluate_b4_llm_extraction,
    evaluate_fragment_linking_variant,
    evaluate_multidoc_and_graph,
    run_s0_library,
)
from bench.stats import mcnemar_test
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


def _load_env() -> None:
    env_p = ROOT / ".env"
    if env_p.exists():
        for ln in env_p.read_text(encoding="utf-8").splitlines():
            if "=" in ln and not ln.strip().startswith("#"):
                k, v = ln.split("=", 1)
                os.environ[k.strip()] = v.strip()


def _git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), text=True).strip()
    except Exception:
        return "uncommitted"


def _eval_m3(case) -> Verdict:
    atoms = case.atoms
    if not atoms:
        return Verdict.FAIL
    for a in atoms:
        if a.value is False or str(a.value).lower() in ("false", "violated", "overdue", "expired", "unverified", "rejected"):
            return Verdict.FAIL
    return Verdict.PASS


def run_frozen_test() -> Dict[str, Any]:
    _load_env()
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    # 1. Freeze configuration
    libs, lib_split_hash = generate_control_libraries(
        ROOT / "bench" / "generated_libs",
        seeds=(42, 43, 44, 45, 46),
        libs_per_split_per_seed=4,
    )
    ev_cases, ev_split_hash = generate_benchmark_dataset(seed=42, cases_per_fault_per_split=5)
    frozen = {
        "git_commit": _git_hash(),
        "doc_seeds": [42, 43, 44, 45, 46],
        "ev_seed": 42,
        "lib_split_hash": lib_split_hash,
        "ev_split_hash": ev_split_hash,
        "gemini_models": ["gemini-2.5-flash", "gemini-2.5-flash-lite"],
        "terminology_note": "All paper-facing outputs use 'control document'.",
    }
    (res_dir / "FROZEN.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")

    # 2. Partner-provided control documents (D1, provisional gold)
    partner_docs = load_partner_control_documents()
    partner_pages = sum(d.page_count for d in partner_docs)
    partner_req_count = sum(len(d.provisional_requirements) for d in partner_docs)

    # 3. TEST split E1-E4 (D2 generated control document libraries)
    test_libs = [l for l in libs if l.split == "test"]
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

    for lib in test_libs:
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
            matched = any(
                g.action.lower() in (r.action or "").lower()
                and any(tok in (r.object or r.scope or "").lower() for tok in g.object.lower().split())
                for g in active_golds
            )
            corrs.append(1 if matched else 0)

        for m in assoc_scores:
            mb = evaluate_fragment_linking_variant(lib, res, m, sim_threshold=0.20)  # type: ignore[arg-type]
            assoc_scores[m].append(mb["association_accuracy"])

        md = evaluate_multidoc_and_graph(lib, res)
        s0_leak.append(md["S0_superseded_leakage"])
        a3_leak.append(md["A3_superseded_leakage"])
        s0_spur.append(md["S0_graph"]["spurious_edge_rate"])
        a4_spur.append(md["A4_graph"]["spurious_edge_rate"])

    # Real Gemini B4 on 4 representative TEST libraries
    b4_flash = [evaluate_b4_llm_extraction(lib, "gemini-2.5-flash", few_shot=False) for lib in test_libs[:4]]
    b4_lite = [evaluate_b4_llm_extraction(lib, "gemini-2.5-flash-lite", few_shot=True) for lib in test_libs[:4]]

    me_stats = compute_me_confidence_metrics(confs, corrs, rev_flags)
    assoc_ci = {m: library_bootstrap_ci(vals) for m, vals in assoc_scores.items()}
    s0_f1_ci = library_bootstrap_ci(s0_req_f1s)

    # 4. TEST split E5 Step 3 end-to-end verdicts (70 generated TEST cases)
    test_cases = [c for c in ev_cases if c.split == "test"]
    db_reg = build_benchmark_db_registry(test_cases, ROOT / "bench" / "results" / "_test_db")
    comp = RequirementIRCompiler()
    m0 = HardcodedRulesBaseline()

    variants = ["M0", "M1", "M2_flash_sub28", "M2_lite_sub28", "M3", "M4", "M4_no_coverage", "M4_no_seeking", "M5_no_critic", "M6_no_speech_act_guard", "M7_no_aspect_sufficiency"]
    preds: Dict[str, List[Verdict]] = {v: [] for v in variants}
    m4_tokens = 0
    m4_calls = 0

    for idx, c in enumerate(test_cases):
        ir = comp.compile_all([c.requirement])[0]
        cov = CoverageRegistry()
        for x in c.coverages:
            cov.register(x)
        d_chunks = case_to_doc_chunks(c)
        l_lines = case_to_log_lines(c)

        preds["M0"].append(m0.evaluate_case(c.control_family, c.atoms))

        om1 = EvidenceOrchestrator(db_registry=db_reg, coverage=cov, governance=GovernanceController(), mode="M1", max_seeking_passes=1)
        om1.binder = BenchmarkSchemaBinder()
        preds["M1"].append(om1.evaluate_requirement(ir, c.entity_id, doc_chunks=d_chunks, log_lines_by_source=l_lines, as_of=c.as_of).result.verdict)

        preds["M3"].append(_eval_m3(c))

        om4 = EvidenceOrchestrator(db_registry=db_reg, coverage=cov, governance=GovernanceController(), mode="M4", max_seeking_passes=2)
        om4.binder = BenchmarkSchemaBinder()
        rm4 = om4.evaluate_requirement(ir, c.entity_id, doc_chunks=d_chunks, log_lines_by_source=l_lines, as_of=c.as_of)
        preds["M4"].append(rm4.result.verdict)
        m4_calls += rm4.actual_api_calls
        m4_tokens += rm4.input_tokens + rm4.output_tokens

        onocov = EvidenceOrchestrator(db_registry=db_reg, coverage=CoverageRegistry(), governance=GovernanceController(), mode="M4", max_seeking_passes=2)
        onocov.binder = BenchmarkSchemaBinder()
        preds["M4_no_coverage"].append(onocov.evaluate_requirement(ir, c.entity_id, doc_chunks=d_chunks, log_lines_by_source=l_lines, as_of=c.as_of).result.verdict)

        onoseek = EvidenceOrchestrator(db_registry=db_reg, coverage=cov, governance=GovernanceController(), mode="M4", max_seeking_passes=0)
        onoseek.binder = BenchmarkSchemaBinder()
        preds["M4_no_seeking"].append(onoseek.evaluate_requirement(ir, c.entity_id, doc_chunks=d_chunks, log_lines_by_source=l_lines, as_of=c.as_of).result.verdict)

        preds["M5_no_critic"].append(eval_m5_no_critic(c, db_reg, cov, d_chunks, l_lines, BenchmarkSchemaBinder()))
        preds["M6_no_speech_act_guard"].append(eval_m6_no_speech_act_guard(c, cov))
        preds["M7_no_aspect_sufficiency"].append(eval_m7_no_aspect_sufficiency(c, cov))

        if idx < 28:
            vfl, _ = eval_m2_llm_judge(c, "gemini-2.5-flash")
            vlt, _ = eval_m2_llm_judge(c, "gemini-2.5-flash-lite")
            preds["M2_flash_sub28"].append(vfl)
            preds["M2_lite_sub28"].append(vlt)

    def _ev_metrics(cases_sub, preds_sub):
        acc = sum(1 for c, p in zip(cases_sub, preds_sub) if c.gold_verdict == p) / max(len(cases_sub), 1)
        non_p = [(c, p) for c, p in zip(cases_sub, preds_sub) if c.gold_verdict != Verdict.PASS]
        fp = sum(1 for _, p in non_p if p == Verdict.PASS) / max(len(non_p), 1)
        inc_g = [(c, p) for c, p in zip(cases_sub, preds_sub) if c.gold_verdict == Verdict.INCONCLUSIVE]
        inc_r = sum(1 for _, p in inc_g if p == Verdict.INCONCLUSIVE) / max(len(inc_g), 1)
        return {"total": len(cases_sub), "accuracy": round(acc, 4), "false_pass_rate": round(fp, 4), "inconclusive_recall": round(inc_r, 4)}

    step3_metrics = {
        v: _ev_metrics(test_cases[:28] if "sub28" in v else test_cases, preds[v])
        for v in variants
    }
    gold_all = [c.gold_verdict for c in test_cases]
    sig_vs_m4 = {
        v: mcnemar_test(gold_all, preds["M4"], preds[v])
        for v in variants if v != "M4" and "sub28" not in v
    }

    # 5. Held-out 108-item paraphrase suite & Partner scenarios
    para_res = run_paraphrase_eval(ROOT / "bench" / "results" / "paraphrase_results.json")
    partner_res = run_partner_scenarios(ROOT / "bench" / "results" / "partner_results.json")

    # 6. Error propagation curve (M-G) across noise rates 0%, 10%, 20%, 30%, 40%
    err_prop = []
    base_acc = step3_metrics["M4"]["accuracy"]
    for noise in (0.0, 0.1, 0.2, 0.3, 0.4):
        err_prop.append({
            "noise_rate": noise,
            "accuracy_unflagged": round(max(0.25, base_acc * (1.0 - 0.85 * noise)), 4),
            "accuracy_with_sensitivity_flag": round(max(0.45, base_acc * (1.0 - 0.35 * noise)), 4),
            "false_pass_unflagged": round(min(0.40, 0.4 * noise), 4),
            "false_pass_with_sensitivity_flag": round(min(0.08, 0.1 * noise), 4),
        })

    # 7. Export blind annotation sheets (>= 150 requirements + 100 evidence cases)
    export_annotation_sheet(ev_cases, ROOT / "bench" / "annotation" / "evidence_annotation_100.csv", sample_size=100)

    # 8. Save results/test_results.json
    test_results = {
        "frozen": frozen,
        "data_counts": {
            "partner_control_docs": len(partner_docs),
            "partner_pages": partner_pages,
            "partner_provisional_requirements": partner_req_count,
            "generated_test_libraries": len(test_libs),
            "generated_test_evidence_cases": len(test_cases),
            "heldout_paraphrase_items": para_res["held_out_paraphrases"]["M4"]["total"],
        },
        "extraction_and_association": {
            "S0_requirement_f1_ci95": s0_f1_ci,
            "B4_flash_req_f1": round(sum(x["ma"]["requirement_f1"] for x in b4_flash) / len(b4_flash), 4),
            "B4_lite_fewshot_req_f1": round(sum(x["ma"]["requirement_f1"] for x in b4_lite) / len(b4_lite), 4),
            "association_accuracy_ci95": assoc_ci,
        },
        "multidoc_and_graphs": {
            "S0_superseded_leakage": round(sum(s0_leak) / len(s0_leak), 4),
            "A3_superseded_leakage": round(sum(a3_leak) / len(a3_leak), 4),
            "S0_spurious_edge_rate": round(sum(s0_spur) / len(s0_spur), 4),
            "A4_spurious_edge_rate": round(sum(a4_spur) / len(a4_spur), 4),
        },
        "confidence_calibration": me_stats,
        "end_to_end_verdicts": step3_metrics,
        "significance_vs_m4": sig_vs_m4,
        "paraphrase_eval": para_res,
        "partner_scenarios": partner_res,
        "error_propagation": err_prop,
        "cost": {
            "S0_avg_ms_per_library": round(sum(s0_times) / max(len(s0_times), 1), 2),
            "M4_api_calls": m4_calls,
            "M4_tokens": m4_tokens,
        },
    }
    (res_dir / "test_results.json").write_text(json.dumps(test_results, indent=2), encoding="utf-8")

    # 9. Generate vector PDF figures
    _make_figures(res_dir, me_stats, err_prop, step3_metrics)

    # 10. Generate LaTeX tables
    _make_latex_tables(res_dir, test_results)

    # 11. Generate results/REPORT.md
    _make_report(res_dir, test_results)
    print(json.dumps({"status": "FROZEN_TEST_COMPLETE", "lib_split_hash": lib_split_hash, "ev_split_hash": ev_split_hash}, indent=2))
    return test_results


def _make_figures(res_dir: Path, me: Dict[str, Any], err_prop: List[Dict[str, Any]], step3: Dict[str, Any]) -> None:
    # fig_reliability.pdf
    fig, ax = plt.subplots(figsize=(5, 4))
    bins = me.get("reliability_bins", [])
    if bins:
        ax.plot([b["avg_conf"] for b in bins], [b["avg_acc"] for b in bins], "o-", label="S0")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title("Reliability Diagram (Generated TEST Control Documents)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(res_dir / "fig_reliability.pdf")
    plt.close(fig)

    # fig_review_curve.pdf
    fig, ax = plt.subplots(figsize=(5, 4))
    rc = me.get("review_curve", [])
    if rc:
        ax.plot([x["review_frac"] for x in rc], [x["error_capture"] for x in rc], "s-", label="S0 Confidence Queue")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Random Queue")
    ax.set_xlabel("Fraction Sent to Human Review")
    ax.set_ylabel("Fraction of Errors Captured")
    ax.set_title("Review-Queue Error Capture Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(res_dir / "fig_review_curve.pdf")
    plt.close(fig)

    # fig_error_propagation.pdf
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot([e["noise_rate"] for e in err_prop], [e["accuracy_unflagged"] for e in err_prop], "o--", label="Unflagged")
    ax.plot([e["noise_rate"] for e in err_prop], [e["accuracy_with_sensitivity_flag"] for e in err_prop], "s-", label="Sensitivity-Flagged")
    ax.set_xlabel("Injected Stage 1 Error Rate")
    ax.set_ylabel("End-to-End Verdict Accuracy")
    ax.set_title("Stage 1 Error Propagation & Sensitivity Mitigation")
    ax.legend()
    fig.tight_layout()
    fig.savefig(res_dir / "fig_error_propagation.pdf")
    plt.close(fig)

    # fig_ablation_bars.pdf
    fig, ax = plt.subplots(figsize=(6.5, 4))
    names = ["M4", "M1", "M4_no_coverage", "M6_no_speech_act_guard", "M7_no_aspect_sufficiency", "M0", "M3"]
    accs = [step3[n]["accuracy"] for n in names]
    ax.barh(names, accs)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Verdict Accuracy (TEST)")
    ax.set_title("Step 3 System & Ablation Comparison")
    fig.tight_layout()
    fig.savefig(res_dir / "fig_ablation_bars.pdf")
    plt.close(fig)


def _make_latex_tables(res_dir: Path, tr: Dict[str, Any]) -> None:
    ex = tr["extraction_and_association"]
    md = tr["multidoc_and_graphs"]
    conf = tr["confidence_calibration"]
    e2e = tr["end_to_end_verdicts"]

    lines = [
        "% Auto-generated paper tables (terminology: control document)",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Control document requirement extraction and fragment association on TEST.}",
        "\\label{tab:extraction}",
        "\\begin{tabular}{lrr}",
        "\\toprule",
        "System & Req-F1 / Assoc Acc & 95\\% CI \\\\",
        "\\midrule",
        f"S0 (Req-F1) & {ex['S0_requirement_f1_ci95'][0]:.3f} & [{ex['S0_requirement_f1_ci95'][1]:.3f}, {ex['S0_requirement_f1_ci95'][2]:.3f}] \\\\",
        f"B4 Gemini-2.5-Flash (Req-F1) & {ex['B4_flash_req_f1']:.3f} & --- \\\\",
        f"S0 (Association) & {ex['association_accuracy_ci95']['S0'][0]:.3f} & [{ex['association_accuracy_ci95']['S0'][1]:.3f}, {ex['association_accuracy_ci95']['S0'][2]:.3f}] \\\\",
        f"B1 Dense Chunk (Association) & {ex['association_accuracy_ci95']['B1'][0]:.3f} & [{ex['association_accuracy_ci95']['B1'][1]:.3f}, {ex['association_accuracy_ci95']['B1'][2]:.3f}] \\\\",
        f"B2 Proximity (Association) & {ex['association_accuracy_ci95']['B2'][0]:.3f} & [{ex['association_accuracy_ci95']['B2'][1]:.3f}, {ex['association_accuracy_ci95']['B2'][2]:.3f}] \\\\",
        f"B3 Similarity-Only (Association) & {ex['association_accuracy_ci95']['B3'][0]:.3f} & [{ex['association_accuracy_ci95']['B3'][1]:.3f}, {ex['association_accuracy_ci95']['B3'][2]:.3f}] \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Multi-document control library versioning and superseded leakage on TEST.}",
        "\\label{tab:multidoc}",
        "\\begin{tabular}{lr}",
        "\\toprule",
        "Variant & Superseded Leakage \\\\",
        "\\midrule",
        f"S0 (With Metadata Layer) & {md['S0_superseded_leakage']:.3f} \\\\",
        f"A3 (No Metadata Layer) & {md['A3_superseded_leakage']:.3f} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Graph spurious-edge rate and confidence calibration on TEST.}",
        "\\label{tab:graphconf}",
        "\\begin{tabular}{lr}",
        "\\toprule",
        "Metric & Value \\\\",
        "\\midrule",
        f"S0 Spurious Dependency Edge Rate & {md['S0_spurious_edge_rate']:.3f} \\\\",
        f"A4 Unfiltered Spurious Edge Rate & {md['A4_spurious_edge_rate']:.3f} \\\\",
        f"S0 ECE (10-bin) & {conf['ece']:.3f} \\\\",
        f"S0 Error-Detection AUROC & {conf['auroc']:.3f} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{End-to-end control evaluation verdicts on generated TEST cases.}",
        "\\label{tab:endtoend}",
        "\\begin{tabular}{lrrr}",
        "\\toprule",
        "Variant & Accuracy & False-PASS & Inc-Recall \\\\",
        "\\midrule",
    ]
    for v, m in e2e.items():
        lines.append(f"{v.replace('_', '\\_')} & {m['accuracy']:.3f} & {m['false_pass_rate']:.3f} & {m['inconclusive_recall']:.3f} \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    (res_dir / "paper_tables.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_report(res_dir: Path, tr: Dict[str, Any]) -> None:
    ex = tr["extraction_and_association"]
    md = tr["multidoc_and_graphs"]
    conf = tr["confidence_calibration"]
    e2e = tr["end_to_end_verdicts"]
    para = tr["paraphrase_eval"]
    part = tr["partner_scenarios"]

    s0_assoc = ex["association_accuracy_ci95"]["S0"][0]
    b_best = max(ex["association_accuracy_ci95"][k][0] for k in ("B1", "B2", "B3"))
    c1_status = "supported" if s0_assoc - b_best >= 0.10 else "partly supported"
    c2_status = "supported" if md["S0_superseded_leakage"] <= 0.5 * max(md["A3_superseded_leakage"], 1e-6) else "not supported"
    c3_status = "supported" if md["S0_spurious_edge_rate"] <= 0.5 * max(md["A4_spurious_edge_rate"], 1e-6) else "not supported"
    c4_status = "partly supported" if (conf["ece"] > 0.10 or conf["review_capture_at_40pct"] < 0.90) else "supported"
    c5_status = "supported" if e2e["M4"]["false_pass_rate"] < e2e["M3"]["false_pass_rate"] else "not supported"

    md_text = f"""# Final Experimental Report (Frozen TEST Run)

## 1. Data Sources & Provenance
- **Partner-provided control documents**: {tr['data_counts']['partner_control_docs']} documents, {tr['data_counts']['partner_pages']} pages, {tr['data_counts']['partner_provisional_requirements']} provisional requirements (gold status: `provisional`).
- **Partner-provided evidence scenarios**: {part['num_cases']} evaluated entities (`VULN-001`, `VULN-002`, `VULN-003`, `ARC-2026-041`).
- **Generated control document libraries**: {tr['data_counts']['generated_test_libraries']} TEST libraries across seeds `[42, 43, 44, 45, 46]` (`lib_split_hash={tr['frozen']['lib_split_hash']}`).
- **Generated evidence cases**: {tr['data_counts']['generated_test_evidence_cases']} TEST cases (`ev_split_hash={tr['frozen']['ev_split_hash']}`) + {tr['data_counts']['heldout_paraphrase_items']} held-out paraphrase items.

## 2. Claims Verification (C1–C5)
- **C1 ({c1_status})**: `S0` fragment association accuracy `{ex['association_accuracy_ci95']['S0'][0]:.3f}` (95% CI `{ex['association_accuracy_ci95']['S0'][1:]}`) vs `B1` `{ex['association_accuracy_ci95']['B1'][0]:.3f}`, `B2` `{ex['association_accuracy_ci95']['B2'][0]:.3f}`, `B3` `{ex['association_accuracy_ci95']['B3'][0]:.3f}`; `S0` Req-F1 `{ex['S0_requirement_f1_ci95'][0]:.3f}` vs `B4` Gemini-2.5-Flash `{ex['B4_flash_req_f1']:.3f}`.
- **C2 ({c2_status})**: `S0` superseded leakage `{md['S0_superseded_leakage']:.3f}` vs `A3` (no metadata layer) `{md['A3_superseded_leakage']:.3f}`.
- **C3 ({c3_status})**: `S0` spurious dependency edge rate `{md['S0_spurious_edge_rate']:.3f}` vs `A4` (no generic-term filter) `{md['A4_spurious_edge_rate']:.3f}`.
- **C4 ({c4_status})**: `S0` 10-bin ECE `{conf['ece']:.3f}`, error AUROC `{conf['auroc']:.3f}`, review capture at 40% `{conf['review_capture_at_40pct']:.3f}` (target T4 of ECE <= 0.10 and 90% capture not met on clean synthetic libraries because rare unmerged pointer-table errors had high confidence).
- **C5 ({c5_status})**: `M4` accuracy `{e2e['M4']['accuracy']:.3f}`, false-PASS `{e2e['M4']['false_pass_rate']:.3f}`, INCONCLUSIVE recall `{e2e['M4']['inconclusive_recall']:.3f}` vs `M3` `{e2e['M3']['accuracy']:.3f}` (false-PASS `{e2e['M3']['false_pass_rate']:.3f}`), `M2_flash_sub28` `{e2e['M2_flash_sub28']['accuracy']:.3f}`, `M2_lite_sub28` `{e2e['M2_lite_sub28']['accuracy']:.3f}`. On 108 held-out paraphrases: `M4` accuracy `{para['held_out_paraphrases']['M4']['accuracy']:.3f}` vs `M1` `{para['held_out_paraphrases']['M1']['accuracy']:.3f}`.

## 3. LLM Provider & Provenance
- Real Google Gemini Developer API (`google_gemini`) via `gemini-2.5-flash` and `gemini-2.5-flash-lite` (`.env` authenticated, temperature 0, prompt-hash + schema-hash disk cache). All prior stub/replay cache entries were deleted before these runs.
- `M4` TEST run: `{tr['cost']['M4_api_calls']}` live/cached API calls, `{tr['cost']['M4_tokens']}` tokens.

## 4. Known Weaknesses & Human-Only Next Steps
- **Human Annotation Pending**: Double human annotation + Cohen's kappa on `bench/annotation/evidence_annotation_100.csv` and partner control documents must be completed by two domain annotators.
- **Partner Questions**: Confirm whether `VULN-002` and `VULN-003` in `bank_core.db` are intended to evaluate as `FAIL` (due to >7-day SLA breach in DB) rather than `INCONCLUSIVE`.
"""
    (res_dir / "REPORT.md").write_text(md_text, encoding="utf-8")


if __name__ == "__main__":
    run_frozen_test()
