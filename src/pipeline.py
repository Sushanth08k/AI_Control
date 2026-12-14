from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .associator import CrossContextAssociator
from .context_graph import ContextGraphBuilder
from .cross_section import CrossSectionAssembler
from .dependency_graph import RequirementDependencyBuilder
from .fragment_extractor import FragmentExtractor
from .graph_evaluation import GraphQualityEvaluator
from .models import (
    ExtractionMetadata,
    ExtractionResult,
    ExtractionStatus,
    ParsedDocument,
    PolicyDocumentMetadata,
)
from .parser import DocumentParser
from .policy_metadata import PolicyMetadataExtractor
from .reconstructor import (
    DocumentExtractionPackage,
    MultiDocumentRequirementReconstructor,
    RequirementReconstructor,
    build_extracted_tables,
)
from .validator import RequirementValidator


class ControlExtractionPipeline:
    """End-to-end 7-stage Control Requirement Reconstruction Pipeline with cross-cutting enhancements."""

    def __init__(self, *, use_embeddings: bool = True, cross_section: bool = True,
                 llm_linking: Optional[str] = None) -> None:
        from .local_embeddings import local_provider
        self.embedding_provider = local_provider() if use_embeddings else None
        self.metadata_extractor = PolicyMetadataExtractor()
        self.parser = DocumentParser()
        self.extractor = FragmentExtractor(embedding_provider=self.embedding_provider)
        self.graph_builder = ContextGraphBuilder()
        self.associator = CrossContextAssociator(embedding_provider=self.embedding_provider)
        self.reconstructor = RequirementReconstructor()
        self.validator = RequirementValidator()
        self.dependency_builder = RequirementDependencyBuilder(self.embedding_provider)
        self.graph_evaluator = GraphQualityEvaluator()
        # Stage H: link each requirement to its fragments in other sections.
        # Optional language-model linking: pass llm_linking="union" | "hybrid" | "replace", or set
        # CONTROL_LLM_LINKING. Off by default: it sends the policy text to the configured Gemini model.
        llm_linking = llm_linking or os.getenv("CONTROL_LLM_LINKING") or None
        linker = None
        if cross_section and llm_linking and llm_linking.lower() not in {"0", "off", "false", "none"}:
            from .llm_linking import LLMLinker
            linker = LLMLinker()
        self.cross_section = (CrossSectionAssembler(llm_linker=linker, llm_mode=(llm_linking or "union").lower())
                              if cross_section else None)
        self.multi_doc_reconstructor = MultiDocumentRequirementReconstructor(
            graph_builder=self.graph_builder,
            associator=self.associator,
            reconstructor=self.reconstructor,
            validator=self.validator,
            dependency_builder=self.dependency_builder,
            graph_evaluator=self.graph_evaluator,
        )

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
        parsed_doc.document_id = policy_meta.document_id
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
        parsed_doc.document_id = policy_meta.document_id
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
        """Run each file in its own context, then combine the isolated results."""
        if not items:
            raise ValueError("At least one document must be provided.")
        if len(items) == 1:
            return self.run_bytes(items[0][0], items[0][1])

        packages: List[DocumentExtractionPackage] = []
        seen_doc_ids: set[str] = set()

        for idx, (data, filename) in enumerate(items, start=1):
            p_meta = self.metadata_extractor.extract_from_bytes(data, filename)
            original_id = p_meta.document_id
            suffix = idx
            while p_meta.document_id in seen_doc_ids:
                p_meta.document_id = f"{original_id}-{suffix}"
                suffix += 1
            seen_doc_ids.add(p_meta.document_id)

            parsed = self.parser.parse_bytes(data, filename)
            parsed.document_id = p_meta.document_id
            for blk in parsed.blocks:
                blk.document_id = p_meta.document_id
                blk.document_name = filename

            frags = self.extractor.extract(parsed, document_id=p_meta.document_id)
            packages.append(
                DocumentExtractionPackage(
                    policy_metadata=p_meta,
                    parsed_doc=parsed,
                    fragments=frags,
                )
            )

        return self._assemble(self.multi_doc_reconstructor.reconstruct_documents(packages))

    def compare_documents(self, result: ExtractionResult):
        """Opt-in comparison only. Never attach links or change extracted fields."""
        import copy
        _, edges, _ = self.dependency_builder.build(
            copy.deepcopy(result.requirements), result.sections,
            policy_metadata_list=result.policy_metadata_list)
        return [edge for edge in edges if edge.source_document_id and edge.target_document_id
                and edge.source_document_id != edge.target_document_id]

    def _run_parsed(
        self,
        parsed_doc: ParsedDocument,
        policy_meta: Optional[PolicyDocumentMetadata] = None,
        policy_meta_list: Optional[List[PolicyDocumentMetadata]] = None,
        pre_extracted_fragments: Optional[list] = None,
        doc_name_map: Optional[Dict[str, str]] = None,
    ) -> ExtractionResult:
        errors: List[str] = []
        doc_id = policy_meta.document_id if policy_meta else parsed_doc.document_id
        for blk in parsed_doc.blocks:
            if blk.document_id is None:
                blk.document_id = doc_id
            if blk.document_name is None:
                blk.document_name = parsed_doc.document_name

        # Stage 2: Requirement Fragment Discovery (+ Terminology Normalization)
        fragments = (
            pre_extracted_fragments
            if pre_extracted_fragments is not None
            else self.extractor.extract(parsed_doc, document_id=doc_id)
        )
        warnings = list(parsed_doc.warnings)
        # Stage 3: Context Graph Construction
        graph = self.graph_builder.build(parsed_doc, fragments)

        # Stage 4: Cross-Context Fragment Association & Relationship Classification
        associations, unresolved, frag_rels, promoted_anchors = self.associator.associate_detailed(
            fragments, graph
        )
        self.graph_builder.add_fragment_relationships(graph, frag_rels)
        graph_stats = self.graph_builder.get_stats(graph)

        # Stage 5: Requirement Reconstruction
        requirements = self.reconstructor.reconstruct(
            fragments,
            associations,
            document_name=parsed_doc.document_name,
            doc_name_map=doc_name_map,
            promoted_anchors=promoted_anchors,
            consolidated_anchor_ids=self.associator.consolidated_anchor_ids,
        )

        # Stage 7: Requirement Interdependency Discovery (run before final validation to capture conflict issues)
        meta_list = policy_meta_list or ([policy_meta] if policy_meta else [])
        req_graph, dependencies, dep_graph_stats = self.dependency_builder.build(
            requirements,
            parsed_doc.sections,
            policy_metadata_list=meta_list,
            structural_links=self.associator.requirement_links(self.reconstructor.fragment_to_requirement, fragments),
        )

        # Stage 6: Validation & Completeness
        requirements, val_warnings, validation_issues = self.validator.validate_all(
            requirements=requirements,
            unresolved_fragments=unresolved,
            fragment_relationships=frag_rels,
            dependencies=dependencies,
            policy_metadata_list=meta_list,
            parsed_doc=parsed_doc,
        )
        completeness = self.validator.validate_completeness(parsed_doc, requirements, fragments=fragments)
        if (
            any(r.review_required for r in requirements)
            and completeness.extraction_status == ExtractionStatus.SUCCESSFULLY_EXTRACTED
        ):
            completeness.extraction_status = ExtractionStatus.REVIEW_REQUIRED

        # Independent Graph Quality Diagnostics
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

        tables = build_extracted_tables(parsed_doc, doc_name_map=doc_name_map)
        doc_summaries = []
        if policy_meta is not None:
            doc_summaries.append(
                {
                    "document_id": policy_meta.document_id,
                    "document_name": parsed_doc.document_name,
                    "version": policy_meta.version,
                    "document_status": policy_meta.document_status.value,
                    "num_sections": len(parsed_doc.sections),
                    "num_fragments": len(fragments),
                    "num_single_doc_requirements": len(requirements),
                }
            )

        return self._assemble(ExtractionResult(
            unclassified_statements=parsed_doc.metadata.get("unclassified_statements", []),
            metadata=metadata,
            policy_metadata=policy_meta,
            policy_metadata_list=meta_list,
            sections=parsed_doc.sections,
            tables=tables,
            fragments=fragments,
            fragment_relationships=frag_rels,
            requirements=requirements,
            dependencies=dependencies,
            unresolved_fragments=unresolved,
            validation_issues=validation_issues,
            document_results=doc_summaries,
            graph_stats=graph_stats,
            dependency_graph_stats=dep_graph_stats,
            graph_quality_report=graph_quality,
        ))

    def _assemble(self, result: ExtractionResult) -> ExtractionResult:
        if self.cross_section is not None:
            self.cross_section.assemble(result)
        return result
