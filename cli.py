from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.graph_evaluation import run_external_evaluation
from src.pipeline import ControlExtractionPipeline


def main() -> int:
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
