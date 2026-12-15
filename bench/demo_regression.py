"""Regression snapshot for the demo workflow: extraction JSON and deterministic M1 verdicts.

Usage:
    python -m bench.demo_regression snapshot OUT_DIR [--db-root DIR --domain-evidence]
    python -m bench.demo_regression compare BASE_DIR NEW_DIR

`snapshot` runs the existing extraction pipeline (embeddings off) on four policies and
evaluates every requirement in M1 against a fixed entity list, writing one JSON file per
policy. `compare` reports every difference in extraction output and in verdicts and proof
traces. Nothing in the repository or the databases is written; databases are opened read-only.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "ai_controls_unstructured_sample_evidence"

POLICIES = {
    "DA-01": EVIDENCE / "data_archival" / "DA-01_retention_and_disposition_policy.pdf",
    "VM-01": EVIDENCE / "vulnerability_management" / "VM-01_vulnerability_management_policy.pdf",
    "DATA-017": ROOT / "control_documents" / "POL-DATA-017_Data_Archival_and_Retention_Control_Policy.pdf",
    "TECH-024": ROOT / "control_documents" / "POL-TECH-024_Vulnerability_and_Patch_Management_Control_Policy.pdf",
}
ARCHIVAL_ENTITIES = ["ARC-2026-041", "ACC-001004", "1", "1000"]
VULN_ENTITIES = ["V-1001", "V-1002", "V-1003", "VULN-001", "VULN-005", "VULN-006", "VULN-007", "VULN-008"]
ENTITIES = {"DA-01": ARCHIVAL_ENTITIES, "DATA-017": ARCHIVAL_ENTITIES,
            "VM-01": VULN_ENTITIES, "TECH-024": VULN_ENTITIES}
AS_OF = "2026-11-28"
# Fields that change on every run and carry no extraction content.
VOLATILE_KEYS = {"upload_timestamp", "modified_at", "latency_ms"}


# Run-to-run noise that predates this harness: document IDs are random per upload, and
# fragment entity lists come from an unordered set.
DOC_ID_RE = re.compile(r"DOC-[0-9A-F]{8}")
UNORDERED_KEYS = {"entities"}


def _strip(value: Any, key: str = "") -> Any:
    if isinstance(value, dict):
        return {k: _strip(v, k) for k, v in value.items() if k not in VOLATILE_KEYS}
    if isinstance(value, list):
        items = [_strip(v) for v in value]
        if key in UNORDERED_KEYS and all(isinstance(v, str) for v in items):
            items = sorted(items)
        return items
    if isinstance(value, str):
        return DOC_ID_RE.sub("DOC-*", value)
    return value


def _trace(report) -> Dict[str, Any]:
    """Verdict and proof trace of one evaluation, without runtime counters."""
    res = report.result
    return {
        "verdict": res.verdict.value,
        "binding_status": report.binding_status,
        "binding_reason": report.binding_reason,
        "source_status": report.source_status,
        "stop_reason": report.stop_reason,
        "atoms": [[a.atom_id, a.aspect, a.status.value, a.explanation] for a in res.atom_results],
        "aspects": [[c.aspect, c.role, c.status] for c in res.aspect_coverage],
        "temporal_trace": res.temporal_trace,
        "evidence_requests": res.evidence_requests,
        "conflicts": res.conflicts,
        "minimal_core": res.minimal_core_atom_ids,
        "flip_set": res.counterfactual_flip_set,
        "explanation": res.explanation_text,
    }


def snapshot(out_dir: Path, db_root: Path, domain_evidence: bool) -> None:
    os.environ.setdefault("CONTROL_EMBEDDINGS", "off")
    from src.db_connector import BankDatabaseRegistry
    from src.evaluation.agents.governance import GovernanceController
    from src.evaluation.agents.orchestrator import EvidenceOrchestrator
    from src.evaluation.compiler import RequirementIRCompiler
    from src.evaluation.coverage import CoverageRegistry
    from src.file_connector import FileEvidenceRegistry
    from src.pipeline import ControlExtractionPipeline

    out_dir.mkdir(parents=True, exist_ok=True)
    pipeline = ControlExtractionPipeline(use_embeddings=False)
    registry = FileEvidenceRegistry()
    registry.register_source("data_archival", EVIDENCE / "data_archival", domain="data_archival")
    registry.register_source("vulnerability_management", EVIDENCE / "vulnerability_management",
                             domain="vulnerability_management")
    for key, path in POLICIES.items():
        result = pipeline.run_file(path)
        extraction = _strip(json.loads(result.model_dump_json()))
        irs = RequirementIRCompiler().compile_all(result.requirements, result.dependencies)
        domain = "data_archival" if key in ("DA-01", "DATA-017") else "vulnerability_management"
        sources = [domain] if domain_evidence else None
        chunks, logs, manifest = registry.select_evidence(sources)
        root = db_root / domain / "db" if domain_evidence else db_root
        db = BankDatabaseRegistry(root)
        verdicts: Dict[str, Dict[str, Any]] = {}
        for entity in ENTITIES[key]:
            for ir in irs:
                # One orchestrator (and governance budget) per evaluation, as the UI now does.
                orchestrator = EvidenceOrchestrator(db_registry=db, coverage=CoverageRegistry(),
                                                    governance=GovernanceController(), mode="M1")
                report = orchestrator.evaluate_requirement(
                    ir, entity_id=entity, doc_chunks=chunks, log_lines_by_source=logs,
                    source_manifest=manifest, as_of=AS_OF)
                verdicts[f"{entity}|{ir.requirement_id}"] = _strip(_trace(report))
        (out_dir / f"{key}.json").write_text(
            json.dumps({"extraction": extraction, "evaluation": verdicts}, indent=1, sort_keys=True),
            encoding="utf-8")
        counts: Dict[str, int] = {}
        for item in verdicts.values():
            counts[item["verdict"]] = counts.get(item["verdict"], 0) + 1
        print(f"{key}: {len(result.requirements)} requirements, verdicts {counts}")


def _diff(a: Any, b: Any, path: str, out: List[str], limit: int = 400) -> None:
    if len(out) >= limit:
        return
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a:
                out.append(f"+ {path}/{k}")
            elif k not in b:
                out.append(f"- {path}/{k}")
            else:
                _diff(a[k], b[k], f"{path}/{k}", out, limit)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            _diff(x, y, f"{path}[{i}]", out, limit)
    elif a != b:
        out.append(f"~ {path}: {str(a)[:160]!r} -> {str(b)[:160]!r}")


def compare(base: Path, new: Path) -> int:
    total = 0
    for key in POLICIES:
        a = json.loads((base / f"{key}.json").read_text(encoding="utf-8"))
        b = json.loads((new / f"{key}.json").read_text(encoding="utf-8"))
        ext: List[str] = []
        _diff(a["extraction"], b["extraction"], "extraction", ext)
        ev: List[str] = []
        _diff(a["evaluation"], b["evaluation"], "evaluation", ev)
        changed = [k for k in a["evaluation"] if a["evaluation"][k]["verdict"] != b["evaluation"].get(k, {}).get("verdict")]
        print(f"== {key}: extraction diffs {len(ext)}, trace diffs {len(ev)}, verdict changes {len(changed)}")
        for line in (ext + ev)[:60]:
            print("   ", line)
        for k in changed[:40]:
            print(f"    verdict {k}: {a['evaluation'][k]['verdict']} -> {b['evaluation'].get(k, {}).get('verdict')}")
        total += len(ext) + len(ev)
    return total


def transitions(base: Path, new: Path, out: Path) -> None:
    """Every requirement/entity pair whose verdict changed, with the new proof trace."""
    lines = [f"# Verdict changes: {base.name} -> {new.name}", ""]
    for key in POLICIES:
        a = json.loads((base / f"{key}.json").read_text(encoding="utf-8"))["evaluation"]
        b = json.loads((new / f"{key}.json").read_text(encoding="utf-8"))["evaluation"]
        changed = sorted(k for k in a if a[k]["verdict"] != b.get(k, {}).get("verdict"))
        counts: Dict[str, int] = {}
        for k in changed:
            t = f"{a[k]['verdict']} -> {b[k]['verdict']}"
            counts[t] = counts.get(t, 0) + 1
        lines.append(f"## {key}: {len(changed)} changed of {len(a)}  {counts}")
        lines.append("")
        lines.append("| Entity | Requirement | Before | After | Checks before | Checks after |")
        lines.append("|---|---|---|---|---|---|")
        for k in changed:
            entity, rid = k.split("|", 1)
            def deciding(trace):
                text = "; ".join(dict.fromkeys(
                    f"{atom[1]}: {atom[2]}, {atom[3]}" for atom in trace["atoms"]
                    if atom[2] in ("VIOLATED", "SATISFIED") or atom[1] == "DATA"
                ))
                return text.replace("|", "/").replace("\n", " ")
            lines.append(f"| {entity} | {rid} | {a[k]['verdict']} | {b[k]['verdict']} | "
                         f"{deciding(a[k])} | {deciding(b[k])} |")
        lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("snapshot")
    s.add_argument("out_dir", type=Path)
    s.add_argument("--db-root", type=Path, default=ROOT)
    s.add_argument("--domain-evidence", action="store_true",
                   help="Use <db-root>/<domain>/db and only that domain's evidence folder.")
    c = sub.add_parser("compare")
    c.add_argument("base", type=Path)
    c.add_argument("new", type=Path)
    t = sub.add_parser("transitions")
    t.add_argument("base", type=Path)
    t.add_argument("new", type=Path)
    t.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    if args.cmd == "snapshot":
        snapshot(args.out_dir, args.db_root, args.domain_evidence)
        return 0
    if args.cmd == "transitions":
        transitions(args.base, args.new, args.out)
        return 0
    return 1 if compare(args.base, args.new) else 0


if __name__ == "__main__":
    raise SystemExit(main())
