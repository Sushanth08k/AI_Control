from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .associator import CrossContextAssociator
from .context_graph import ContextGraphBuilder
from .dependency_graph import RequirementDependencyBuilder
from .fragment_extractor import FragmentExtractor
from .graph_evaluation import GraphQualityEvaluator
from .models import (
    BlockType,
    ExtractedTable,
    ExtractionMetadata,
    ExtractionResult,
    ParsedDocument,
    PolicyDocumentMetadata,
)
from .parser import DocumentParser
from .policy_metadata import PolicyMetadataExtractor
from .reconstructor import RequirementReconstructor
from .validator import RequirementValidator


class ControlExtractionPipeline:
    """End-to-end 7-stage Control Requirement Reconstruction Pipeline with cross-cutting enhancements."""

    def __init__(self) -> None:
        self.metadata_extractor = PolicyMetadataExtractor()
        self.parser = DocumentParser()
        self.extractor = FragmentExtractor()
        self.graph_builder = ContextGraphBuilder()
        self.associator = CrossContextAssociator()
        self.reconstructor = RequirementReconstructor()
        self.validator = RequirementValidator()
        self.dependency_builder = RequirementDependencyBuilder()
        self.graph_evaluator = GraphQualityEvaluator()

    def run_file(
        self,
        file_path: str | Path,
        manual_metadata_overrides: Optional[Dict[str, object]] = None,
    ) -> ExtractionResult:
        # Pre-Stage 1: Policy Metadata Management
        policy_meta = self.metadata_extractor.extract_from_file(
            file_path, manual_overrides=manual_metadata_overrides
        )
        # Stage 1: Hierarchical Document Parsing
        parsed_doc = self.parser.parse_file(file_path)
        return self._run_parsed(parsed_doc, policy_meta=policy_meta)

    def run_bytes(
        self,
        data: bytes,
        filename: str,
        manual_metadata_overrides: Optional[Dict[str, object]] = None,
    ) -> ExtractionResult:
        # Pre-Stage 1: Policy Metadata Management
        policy_meta = self.metadata_extractor.extract_from_bytes(
            data, filename, manual_overrides=manual_metadata_overrides
        )
        # Stage 1: Hierarchical Document Parsing
        parsed_doc = self.parser.parse_bytes(data, filename)
        return self._run_parsed(parsed_doc, policy_meta=policy_meta)

    def run_files(
        self,
        file_paths: Sequence[str | Path],
    ) -> ExtractionResult:
        items: List[Tuple[bytes, str]] = []
        for fp in file_paths:
            p = Path(fp)
            items.append((p.read_bytes(), p.name))
        return self.run_bytes_batch(items)

    def run_bytes_batch(
        self,
        items: Sequence[Tuple[bytes, str]],
    ) -> ExtractionResult:
        """Process multiple control documents together with cross-document graph association & dependencies."""
        if not items:
            raise ValueError("At least one document must be provided.")
        if len(items) == 1:
            return self.run_bytes(items[0][0], items[0][1])

        policy_meta_list: List[PolicyDocumentMetadata] = []
        doc_name_map: Dict[str, str] = {}
        all_sections = []
        all_blocks = []
        all_fragments = []
        warnings: List[str] = []
        total_pages = 0
        has_pages = False
        order_offset = 0

        for idx, (data, filename) in enumerate(items, start=1):
            p_meta = self.metadata_extractor.extract_from_bytes(data, filename)
            # Ensure unique document_id in batch
            if p_meta.document_id in doc_name_map:
                p_meta.document_id = f"{p_meta.document_id}-{idx}"
            policy_meta_list.append(p_meta)
            doc_name_map[p_meta.document_id] = filename

            parsed = self.parser.parse_bytes(data, filename)
            warnings.extend(parsed.warnings)
            if parsed.num_pages is not None:
                total_pages += parsed.num_pages
                has_pages = True

            # Namespace section_ids to avoid collisions across documents
            sec_id_map: Dict[str, str] = {}
            for sec in parsed.sections:
                new_sec_id = f"{p_meta.document_id}:{sec.section_id}"
                sec_id_map[sec.section_id] = new_sec_id
                sec_copy = sec.model_copy(deep=True)
                sec_copy.section_id = new_sec_id
                if sec_copy.parent_id and sec_copy.parent_id in sec_id_map:
                    sec_copy.parent_id = sec_id_map[sec_copy.parent_id]
                all_sections.append(sec_copy)

            for blk in parsed.blocks:
                blk_copy = blk.model_copy(deep=True)
                blk_copy.block_id = f"{p_meta.document_id}:{blk.block_id}"
                blk_copy.order_index = blk.order_index + order_offset
                if blk_copy.section_id and blk_copy.section_id in sec_id_map:
                    blk_copy.section_id = sec_id_map[blk_copy.section_id]
                all_blocks.append(blk_copy)

            frags = self.extractor.extract(parsed, document_id=p_meta.document_id)
            for f in frags:
                f.fragment_id = f"{p_meta.document_id}:{f.fragment_id}"
                f.block_id = f"{p_meta.document_id}:{f.block_id}"
                f.order_index = f.order_index + order_offset
                if f.section_id and f.section_id in sec_id_map:
                    f.section_id = sec_id_map[f.section_id]
                all_fragments.append(f)

            order_offset += len(parsed.blocks) + 100

        combined_parsed = ParsedDocument(
            document_name=", ".join(name for _, name in items),
            file_type="multi_document",
            num_pages=total_pages if has_pages else None,
            sections=all_sections,
            blocks=all_blocks,
            warnings=warnings,
        )
        return self._run_parsed_multi(
            combined_parsed,
            all_fragments=all_fragments,
            policy_meta_list=policy_meta_list,
            doc_name_map=doc_name_map,
        )

    def _run_parsed_multi(
        self,
        parsed_doc: ParsedDocument,
        all_fragments: list,
        policy_meta_list: List[PolicyDocumentMetadata],
        doc_name_map: Dict[str, str],
    ) -> ExtractionResult:
        return self._run_parsed(
            parsed_doc=parsed_doc,
            policy_meta=policy_meta_list[0] if policy_meta_list else None,
            policy_meta_list=policy_meta_list,
            pre_extracted_fragments=all_fragments,
            doc_name_map=doc_name_map,
        )

    def _run_parsed(
        self,
        parsed_doc: ParsedDocument,
        policy_meta: Optional[PolicyDocumentMetadata] = None,
        policy_meta_list: Optional[List[PolicyDocumentMetadata]] = None,
        pre_extracted_fragments: Optional[list] = None,
        doc_name_map: Optional[Dict[str, str]] = None,
    ) -> ExtractionResult:
        errors = []
        warnings = list(parsed_doc.warnings)
        doc_id = policy_meta.document_id if policy_meta else None

        # Stage 2: Requirement Fragment Discovery (+ Terminology Normalization)
        fragments = (
            pre_extracted_fragments
            if pre_extracted_fragments is not None
            else self.extractor.extract(parsed_doc, document_id=doc_id)
        )
        # Stage 3: Context Graph Construction
        graph = self.graph_builder.build(parsed_doc, fragments)
        graph_stats = self.graph_builder.get_stats(graph)

        # Stage 4: Cross-Context Fragment Association
        associations, unresolved = self.associator.associate(fragments, graph)
        # Stage 5: Requirement Reconstruction
        requirements = self.reconstructor.reconstruct(
            fragments,
            associations,
            document_name=parsed_doc.document_name,
            doc_name_map=doc_name_map,
        )
        # Stage 6: Validation
        requirements, val_warnings = self.validator.validate(requirements, unresolved)
        completeness = self.validator.validate_completeness(parsed_doc, requirements)
        # Stage 7: Requirement Interdependency Discovery
        req_graph, dependencies, dep_graph_stats = self.dependency_builder.build(
            requirements, parsed_doc.sections
        )
        # Stage 6/Evaluation: Independent Graph Quality Diagnostics
        graph_quality = self.graph_evaluator.evaluate(
            context_graph=graph,
            requirement_graph=req_graph,
            fragments=fragments,
            requirements=requirements,
            dependencies=dependencies,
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
            policy_metadata=policy_meta,
            policy_metadata_list=policy_meta_list or ([policy_meta] if policy_meta else []),
            sections=parsed_doc.sections,
            tables=tables,
            fragments=fragments,
            requirements=requirements,
            dependencies=dependencies,
            unresolved_fragments=unresolved,
            graph_stats=graph_stats,
            dependency_graph_stats=dep_graph_stats,
            graph_quality_report=graph_quality,
        )
