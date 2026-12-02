from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.pipeline import ControlExtractionPipeline


def main() -> int:
    parser = argparse.ArgumentParser(
        description="AI for Controls - Step 1: Document-Based Control Requirement Extraction"
    )
    parser.add_argument("input_file", help="Path to control document (.pdf, .docx, .txt, .md)")
    parser.add_argument(
        "-o", "--output", help="Optional path to save extracted JSON output", default=None
    )
    args = parser.parse_args()

    input_path = Path(args.input_file)
    if not input_path.exists():
        print(f"Error: File not found: {input_path}", file=sys.stderr)
        return 1

    pipeline = ControlExtractionPipeline()
    try:
        result = pipeline.run_file(input_path)
    except Exception as e:
        print(f"Extraction failed: {e}", file=sys.stderr)
        return 1

    json_str = result.model_dump_json(indent=2)
    if args.output:
        Path(args.output).write_text(json_str, encoding="utf-8")
        print(f"Extraction complete. Saved to {args.output}")
        print(
            f"Summary: {result.metadata.num_sections} sections, "
            f"{result.metadata.num_fragments} fragments, "
            f"{result.metadata.num_requirements} requirements "
            f"({result.metadata.num_review_required} requiring review, "
            f"{result.metadata.num_unresolved_fragments} unresolved)."
        )
    else:
        print(json_str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
