from __future__ import annotations

from pathlib import Path
from typing import Optional

from .associator import CrossContextAssociator
from .context_graph import ContextGraphBuilder
from .dependency_graph import RequirementDependencyBuilder
from .fragment_extractor import FragmentExtractor
from .models import (
    BlockType,
    ExtractedTable,
    ExtractionMetadata,
    ExtractionResult,
    ParsedDocument,
)
from .parser import DocumentParser
from .reconstructor import RequirementReconstructor
from .validator import RequirementValidator


class ControlExtractionPipeline:
    """End-to-end Step 1 pipeline: Document-Based Control Requirement Extraction."""

    def __init__(self) -> None:
        self.parser = DocumentParser()
        self.extractor = FragmentExtractor()
        self.graph_builder = ContextGraphBuilder()
        self.associator = CrossContextAssociator()
        self.reconstructor = RequirementReconstructor()
        self.validator = RequirementValidator()
        self.dependency_builder = RequirementDependencyBuilder()

    def run_file(self, file_path: str | Path) -> ExtractionResult:
        parsed_doc = self.parser.parse_file(file_path)
        return self._run_parsed(parsed_doc)

    def run_bytes(self, data: bytes, filename: str) -> ExtractionResult:
        parsed_doc = self.parser.parse_bytes(data, filename)
        return self._run_parsed(parsed_doc)

    def _run_parsed(self, parsed_doc: ParsedDocument) -> ExtractionResult:
        errors = []
        warnings = list(parsed_doc.warnings)

        fragments = self.extractor.extract(parsed_doc)
        graph = self.graph_builder.build(parsed_doc, fragments)
        graph_stats = self.graph_builder.get_stats(graph)

        associations, unresolved = self.associator.associate(fragments, graph)
        requirements = self.reconstructor.reconstruct(
            fragments, associations, document_name=parsed_doc.document_name
        )
        requirements, val_warnings = self.validator.validate(requirements, unresolved)
        completeness = self.validator.validate_completeness(parsed_doc, requirements)
        _, dependencies, dep_graph_stats = self.dependency_builder.build(
            requirements, parsed_doc.sections
        )
        warnings.extend(val_warnings)
        warnings.extend(completeness.issues)

        review_count = sum(1 for r in requirements if r.review_required)

        metadata = ExtractionMetadata(
            document_name=parsed_doc.document_name,
            file_type=parsed_doc.file_type,
            extraction_status=completeness.extraction_status,
            num_pages=parsed_doc.num_pages,
            num_sections=len(parsed_doc.sections),
            num_fragments=len(fragments),
            num_requirements=len(requirements),
            num_unresolved_fragments=len(unresolved),
            num_review_required=review_count,
            completeness=completeness,
            warnings=warnings,
            errors=errors,
        )

        # Persist structured tables from TABLE_ROW blocks
        tables: list[ExtractedTable] = []
        table_groups: dict[tuple, ExtractedTable] = {}
        for blk in parsed_doc.blocks:
            if blk.block_type == BlockType.TABLE_ROW and blk.table_data and len(blk.table_data) >= 2:
                headers = blk.table_data[0]
                row_vals = blk.table_data[1]
                key = (blk.section_id, blk.page, tuple(headers))
                if key not in table_groups:
                    tbl = ExtractedTable(
                        table_id=f"tbl-{len(table_groups) + 1}",
                        headers=headers,
                        rows=[],
                        section_id=blk.section_id,
                        section_number=blk.section_number,
                        section_title=blk.section_title,
                        page=blk.page,
                    )
                    table_groups[key] = tbl
                    tables.append(tbl)
                row_dict = {
                    headers[i] if i < len(headers) and headers[i] else f"col_{i+1}": row_vals[i]
                    for i in range(len(row_vals))
                }
                table_groups[key].rows.append(row_dict)

        return ExtractionResult(
            metadata=metadata,
            sections=parsed_doc.sections,
            tables=tables,
            fragments=fragments,
            requirements=requirements,
            dependencies=dependencies,
            unresolved_fragments=unresolved,
            graph_stats=graph_stats,
            dependency_graph_stats=dep_graph_stats,
        )
