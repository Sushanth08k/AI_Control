from __future__ import annotations

from typing import List, Set, Tuple

from .models import (
    BlockType,
    CompletenessReport,
    ControlRequirement,
    ExtractionStatus,
    ParsedDocument,
    RequirementFragment,
)


class RequirementValidator:
    """Stage F: Validates reconstructed requirements, document completeness, and flags conflicts."""

    def validate_completeness(
        self,
        parsed_doc: ParsedDocument,
        requirements: List[ControlRequirement],
    ) -> CompletenessReport:
        paragraphs = sum(1 for b in parsed_doc.blocks if b.block_type == BlockType.PARAGRAPH)
        tables = sum(1 for b in parsed_doc.blocks if b.block_type == BlockType.TABLE_ROW)
        lists = sum(1 for b in parsed_doc.blocks if b.block_type == BlockType.LIST_ITEM)
        pages_seen = {b.page for b in parsed_doc.blocks if b.page is not None}

        issues: List[str] = []
        if parsed_doc.num_pages and len(pages_seen) < parsed_doc.num_pages:
            issues.append(
                f"Only {len(pages_seen)} of {parsed_doc.num_pages} pages yielded extractable blocks."
            )
        if not parsed_doc.blocks:
            issues.append("No content blocks were extracted from the document.")

        if not parsed_doc.blocks:
            status = ExtractionStatus.EXTRACTION_FAILED
        elif issues or (tables > 0 and not any(b.table_data and len(b.table_data) >= 2 for b in parsed_doc.blocks if b.block_type == BlockType.TABLE_ROW)):
            status = ExtractionStatus.PARTIALLY_EXTRACTED
        elif any(r.review_required for r in requirements):
            status = ExtractionStatus.REVIEW_REQUIRED
        else:
            status = ExtractionStatus.SUCCESSFULLY_EXTRACTED

        return CompletenessReport(
            pages_total=parsed_doc.num_pages,
            pages_processed=len(pages_seen) if parsed_doc.num_pages else (1 if parsed_doc.blocks else 0),
            sections_identified=len(parsed_doc.sections),
            paragraphs_extracted=paragraphs,
            tables_extracted=tables,
            lists_extracted=lists,
            total_blocks=len(parsed_doc.blocks),
            accounted_blocks=len(parsed_doc.blocks),
            extraction_status=status,
            issues=issues,
        )

    def validate(
        self,
        requirements: List[ControlRequirement],
        unresolved_fragments: List[RequirementFragment],
    ) -> Tuple[List[ControlRequirement], List[str]]:
        warnings: List[str] = []
        seen_signatures: Set[Tuple[str, ...]] = set()

        for req in requirements:
            if not req.action:
                req.review_required = True
                req.review_reasons.append("Missing identifiable action or obligation.")

            if req.confidence < 0.5:
                req.review_required = True
                req.review_reasons.append(f"Low extraction confidence ({req.confidence:.2f}).")

            if req.confidence_breakdown.action_identification < 0.5:
                req.review_required = True
                req.review_reasons.append("Action missing or low action-identification confidence.")

            # Check for missing or ambiguous/pronoun-only key context
            ambiguous_pronouns = {"it", "they", "this", "that", "these", "those", "such"}
            scope_norm = (req.scope or "").strip().lower()
            if req.actor is None and (req.scope is None or scope_norm in ambiguous_pronouns):
                req.review_required = True
                req.review_reasons.append(
                    "Actor is missing and scope is missing or an unresolved pronoun; requirement may be ambiguous."
                )

            sig = (
                req.modality.value,
                (req.action or "").strip().lower(),
                (req.scope or "").strip().lower(),
                (req.frequency or "").strip().lower(),
                (req.condition or "").strip().lower(),
                (req.exception or "").strip().lower(),
                (req.approval_requirement or "").strip().lower(),
            )
            if any(sig[1:]) and sig in seen_signatures:
                req.review_required = True
                req.review_reasons.append("Potential duplicate requirement detected.")
            else:
                seen_signatures.add(sig)

        if unresolved_fragments:
            warnings.append(
                f"{len(unresolved_fragments)} requirement-bearing fragment(s) could not be confidently "
                f"associated with an anchor requirement and are listed under unresolved fragments."
            )

        return requirements, warnings
