from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

from src.graph_evaluation import run_external_evaluation
from src.pipeline import ControlExtractionPipeline


def _run_evaluate_subcommand(argv: list[str]) -> int:
    import json

    from src.db_connector import BankDatabaseRegistry
    from src.evaluation.agents.governance import GovernanceController
    from src.evaluation.agents.orchestrator import EvidenceOrchestrator
    from src.evaluation.compiler import RequirementIRCompiler
    from src.evaluation.coverage import CoverageRegistry
    from src.models import ExtractionResult

    parser = argparse.ArgumentParser(
        prog="cli.py evaluate",
        description="AI for Controls - Step 3: Evaluate extracted requirements against evidence",
    )
    parser.add_argument(
        "--policy",
        nargs="+",
        help="Path(s) to control policy document(s) (.pdf, .docx, .txt, .md)",
        default=None,
    )
    parser.add_argument(
        "--requirements-json",
        help="Path to pre-extracted Stage 1 ExtractionResult JSON",
        default=None,
    )
    parser.add_argument("--entity", default="ENT-001", help="Target entity ID")
    parser.add_argument(
        "--evidence",
        nargs="+",
        help="Evidence file(s) or directory path(s) to ingest (.pdf, .docx, .txt, .md, .eml, .log, images)",
        default=None,
    )
    parser.add_argument("--mode", choices=["M1", "M4"], default="M4")
    parser.add_argument("--as-of", default="2026-11-28", help="Evaluation date (YYYY-MM-DD)")
    parser.add_argument("-o", "--output", default=None, help="Optional JSON output path")
    args = parser.parse_args(argv)

    if not args.policy and not args.requirements_json:
        parser.error("Provide --policy FILE(s) or --requirements-json JSON.")

    if args.requirements_json:
        result = ExtractionResult.model_validate_json(
            Path(args.requirements_json).read_text(encoding="utf-8")
        )
    else:
        pipeline = ControlExtractionPipeline()
        paths = [Path(p) for p in args.policy]
        result = pipeline.run_file(paths[0]) if len(paths) == 1 else pipeline.run_files(paths)

    registry = None
    core_db = Path("bank_core.db")
    arch_db = Path("bank_archive.db")
    if core_db.exists() or arch_db.exists():
        registry = BankDatabaseRegistry(".")

    compiler = RequirementIRCompiler()
    irs = compiler.compile_all(result.requirements, result.dependencies)
    orch = EvidenceOrchestrator(
        db_registry=registry,
        coverage=CoverageRegistry(),
        governance=GovernanceController(),
        mode=args.mode,
    )

    evidence_chunks = []
    log_lines_by_source = {}
    source_manifest = []
    if args.evidence:
        from src.file_connector import FileEvidenceRegistry

        file_registry = FileEvidenceRegistry()
        source_ids = []
        for index, value in enumerate(args.evidence, start=1):
            evidence_path = Path(value).expanduser().resolve()
            if not evidence_path.exists():
                parser.error(f"Evidence path does not exist: {evidence_path}")
            path_key = hashlib.sha256(str(evidence_path).encode("utf-8")).hexdigest()[:10]
            source_id = f"cli-{index}-{path_key}"
            file_registry.register_source(source_id, evidence_path)
            source_ids.append(source_id)
        evidence_chunks, log_lines_by_source, source_manifest = file_registry.select_evidence(source_ids)

    reports = []
    for ir in irs:
        rep = orch.evaluate_requirement(
            ir,
            entity_id=args.entity,
            doc_chunks=evidence_chunks,
            log_lines_by_source=log_lines_by_source,
            source_manifest=source_manifest,
            as_of=args.as_of,
        )
        reports.append(rep.model_dump(mode="json"))

    payload = json.dumps(
        {
            "mode": args.mode,
            "entity_id": args.entity,
            "as_of": args.as_of,
            "num_requirements": len(reports),
            "results": reports,
        },
        indent=2,
    )
    if args.output:
        Path(args.output).write_text(payload, encoding="utf-8")
        print(f"Step 3 evaluation complete ({len(reports)} requirements). Saved to {args.output}")
    else:
        print(payload)
    return 0


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "evaluate":
        return _run_evaluate_subcommand(sys.argv[2:])

    parser = argparse.ArgumentParser(
        description="AI for Controls - Step 1: Document-Based Control Requirement Extraction"
    )
    parser.add_argument(
        "input_files",
        nargs="*",
        help="Path(s) to control document(s) (.pdf, .docx, .txt, .md)",
    )
    parser.add_argument(
        "-o", "--output", help="Optional path to save extracted JSON output", default=None
    )
    parser.add_argument(
        "--evaluate",
        help="Optional path to an annotated evaluation manifest JSON to benchmark external documents",
        default=None,
    )
    parser.add_argument(
        "--split",
        help="Optional dataset split filter when using --evaluate (train, dev, test)",
        default=None,
    )
    args = parser.parse_args()

    if args.evaluate:
        manifest_path = Path(args.evaluate)
        if not manifest_path.exists():
            print(f"Error: Manifest not found: {manifest_path}", file=sys.stderr)
            return 1
        try:
            report = run_external_evaluation(manifest_path, split=args.split)
        except Exception as e:
            print(f"Evaluation failed: {e}", file=sys.stderr)
            return 1
        json_str = report.model_dump_json(indent=2)
        if args.output:
            Path(args.output).write_text(json_str, encoding="utf-8")
            print(f"Evaluation complete ({report.cases_evaluated} cases). Saved to {args.output}")
        else:
            print(json_str)
        return 0

    if not args.input_files:
        parser.error("Provide at least one input file or --evaluate MANIFEST.")

    input_paths = [Path(f) for f in args.input_files]
    for p in input_paths:
        if not p.exists():
            print(f"Error: File not found: {p}", file=sys.stderr)
            return 1

    pipeline = ControlExtractionPipeline()
    try:
        if len(input_paths) == 1:
            result = pipeline.run_file(input_paths[0])
        else:
            result = pipeline.run_files(input_paths)
    except Exception as e:
        print(f"Extraction failed: {e}", file=sys.stderr)
        return 1

    json_str = result.model_dump_json(indent=2)
    if args.output:
        Path(args.output).write_text(json_str, encoding="utf-8")
        print(f"Extraction complete. Saved to {args.output}")
        print(
            f"Summary: {result.metadata.num_sections} sections, "
            f"{len(result.tables)} tables, "
            f"{result.metadata.num_fragments} fragments, "
            f"{result.metadata.num_requirements} requirements, "
            f"{len(result.fragment_relationships)} fragment relationships, "
            f"{len(result.dependencies)} dependencies, "
            f"{len(result.validation_issues)} validation issues "
            f"({result.metadata.num_review_required} requiring review, "
            f"{result.metadata.num_unresolved_fragments} unresolved)."
        )
    else:
        print(json_str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
