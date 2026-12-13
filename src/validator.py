from __future__ import annotations

import re
from typing import Dict, List, Optional, Set, Tuple

from .models import (
    BlockType,
    CompletenessReport,
    ControlRequirement,
    DependencyRelationType,
    DocumentStatus,
    ExtractionStatus,
    FragmentRelationship,
    ModalityType,
    ParsedDocument,
    PolicyDocumentMetadata,
    RequirementDependency,
    RequirementFragment,
    ValidationIssue,
    ValidationIssueCategory,
)


class RequirementValidator:
    """Stage F: Validates reconstructed requirements, provenance, conflicts, version ambiguity, and completeness."""

    def validate_completeness(
        self,
        parsed_doc: ParsedDocument,
        requirements: List[ControlRequirement],
        fragments: Optional[List[RequirementFragment]] = None,
    ) -> CompletenessReport:
        paragraphs = sum(1 for b in parsed_doc.blocks if b.block_type == BlockType.PARAGRAPH)
        tables = sum(1 for b in parsed_doc.blocks if b.block_type == BlockType.TABLE_ROW)
        lists = sum(1 for b in parsed_doc.blocks if b.block_type == BlockType.LIST_ITEM)
        pages_seen = {b.page for b in parsed_doc.blocks if b.page is not None}

        frag_block_ids = {f.block_id for f in (fragments or [])}
        cue_re = re.compile(r"\b(must|shall|should|may|applies\s+to|except|unless|limited\s+to|excluding)\b", re.IGNORECASE)
        accounted = 0
        issues: List[str] = []
        for blk in parsed_doc.blocks:
            if blk.block_type in (BlockType.HEADING, BlockType.CAPTION, BlockType.FOOTNOTE) or blk.block_id in frag_block_ids:
                accounted += 1
            elif blk.metadata.get("scope_statement_handled") or blk.metadata.get("intentionally_ignored"):
                accounted += 1
            elif fragments is not None and cue_re.search(blk.text):
                issues.append(f"Block {blk.block_id} contains obligation/scope cue but yielded no fragment.")
            else:
                accounted += 1

        meta_dict = parsed_doc.metadata or {}
        attempted_pages = meta_dict.get("pages_processed")
        empty_pages = meta_dict.get("empty_pages", [])
        if isinstance(attempted_pages, list) and attempted_pages:
            pages_processed_count = len(attempted_pages)
        elif isinstance(attempted_pages, int) and attempted_pages > 0:
            pages_processed_count = attempted_pages
        else:
            pages_processed_count = len(pages_seen) if parsed_doc.num_pages else (1 if parsed_doc.blocks else 0)

        if parsed_doc.num_pages and pages_processed_count < parsed_doc.num_pages:
            issues.append(
                f"Only {pages_processed_count} of {parsed_doc.num_pages} pages were processed."
            )
        elif empty_pages:
            issues.append(
                f"Genuinely empty page(s) with no extractable text or tables: {empty_pages}."
            )
        if not parsed_doc.blocks:
            issues.append("No content blocks were extracted from the document.")

        table_metas = parsed_doc.metadata.get("tables", []) if parsed_doc.metadata else []
        for tm in table_metas:
            if tm.get("uncertain"):
                issues.append(
                    f"Table {tm.get('table_id', 'unknown')}: {tm.get('uncertainty_reason') or 'Uncertain table layout.'}"
                )

        if not parsed_doc.blocks:
            status = ExtractionStatus.EXTRACTION_FAILED
        elif issues or (
            tables > 0
            and not any(
                b.table_data and len(b.table_data) >= 2
                for b in parsed_doc.blocks
                if b.block_type == BlockType.TABLE_ROW
            )
        ):
            status = ExtractionStatus.PARTIALLY_EXTRACTED
        elif any(r.review_required for r in requirements):
            status = ExtractionStatus.REVIEW_REQUIRED
        else:
            status = ExtractionStatus.SUCCESSFULLY_EXTRACTED

        return CompletenessReport(
            pages_total=parsed_doc.num_pages,
            pages_processed=pages_processed_count,
            sections_identified=len(parsed_doc.sections),
            paragraphs_extracted=paragraphs,
            tables_extracted=tables,
            lists_extracted=lists,
            total_blocks=len(parsed_doc.blocks),
            accounted_blocks=accounted,
            extraction_status=status,
            issues=issues,
        )

    def validate(
        self,
        requirements: List[ControlRequirement],
        unresolved_fragments: List[RequirementFragment],
    ) -> Tuple[List[ControlRequirement], List[str]]:
        reqs, warnings, _ = self.validate_all(
            requirements=requirements,
            unresolved_fragments=unresolved_fragments,
        )
        return reqs, warnings

    def validate_all(
        self,
        requirements: List[ControlRequirement],
        unresolved_fragments: List[RequirementFragment],
        fragment_relationships: Optional[List[FragmentRelationship]] = None,
        dependencies: Optional[List[RequirementDependency]] = None,
        policy_metadata_list: Optional[List[PolicyDocumentMetadata]] = None,
        parsed_doc: Optional[ParsedDocument] = None,
    ) -> Tuple[List[ControlRequirement], List[str], List[ValidationIssue]]:
        warnings: List[str] = []
        issues: List[ValidationIssue] = []
        seen_signatures: Set[Tuple[str, ...]] = set()
        req_map = {r.requirement_id: r for r in requirements}

        if parsed_doc is not None and not parsed_doc.blocks:
            issues.append(
                ValidationIssue(
                    category=ValidationIssueCategory.EXTRACTION_FAILURE,
                    document_id=parsed_doc.document_id,
                    message=f"No content blocks could be extracted from '{parsed_doc.document_name}'.",
                    severity="error",
                )
            )

        ambiguous_pronouns = {"it", "they", "this", "that", "these", "those", "such"}

        stopword_actors = {"the", "a", "an", "it", "they", "this", "that", "these", "those"}

        for req in requirements:
            if req.modality == ModalityType.UNKNOWN:
                req.review_required = True
                msg = "Obligation modality is not established by the source."
                if msg not in req.review_reasons:
                    req.review_reasons.append(msg)

            if req.actor and req.actor.strip().lower() in stopword_actors:
                req.actor = None
                req.review_required = True
                req.review_reasons.append("Extracted actor was a stopword and has been cleared for review.")

            if not req.action:
                req.review_required = True
                msg = "Missing identifiable action or obligation."
                if msg not in req.review_reasons:
                    req.review_reasons.append(msg)
                issues.append(
                    ValidationIssue(
                        category=ValidationIssueCategory.INCOMPLETE_REQUIREMENT,
                        requirement_id=req.requirement_id,
                        message=msg,
                    )
                )

            if req.confidence < 0.5:
                req.review_required = True
                msg = f"Low extraction confidence ({req.confidence:.2f})."
                if msg not in req.review_reasons:
                    req.review_reasons.append(msg)
                issues.append(
                    ValidationIssue(
                        category=ValidationIssueCategory.HUMAN_REVIEW_REQUIRED,
                        requirement_id=req.requirement_id,
                        message=msg,
                    )
                )

            if req.confidence_breakdown.action_identification < 0.5:
                req.review_required = True
                msg = "Action missing or low action-identification confidence."
                if msg not in req.review_reasons:
                    req.review_reasons.append(msg)
                issues.append(
                    ValidationIssue(
                        category=ValidationIssueCategory.INCOMPLETE_REQUIREMENT,
                        requirement_id=req.requirement_id,
                        message=msg,
                    )
                )

            scope_norm = (req.scope or "").strip().lower()
            if req.actor is None and not req.evidence_items and (req.scope is None or scope_norm in ambiguous_pronouns):
                req.review_required = True
                msg = "Actor is missing and scope is missing or an unresolved pronoun; requirement may be ambiguous."
                if msg not in req.review_reasons:
                    req.review_reasons.append(msg)
                issues.append(
                    ValidationIssue(
                        category=ValidationIssueCategory.INCOMPLETE_REQUIREMENT,
                        requirement_id=req.requirement_id,
                        message=msg,
                    )
                )

            # Provenance check
            if not req.source_fragments or any(
                not s.fragment_id or not s.text for s in req.source_fragments
            ):
                req.review_required = True
                msg = "Missing or incomplete source provenance."
                if msg not in req.review_reasons:
                    req.review_reasons.append(msg)
                issues.append(
                    ValidationIssue(
                        category=ValidationIssueCategory.MISSING_PROVENANCE,
                        requirement_id=req.requirement_id,
                        message=msg,
                    )
                )

            # Contradictory attributes preserved on requirement
            if req.contradictions:
                req.review_required = True
                for contra in req.contradictions:
                    issues.append(
                        ValidationIssue(
                            category=ValidationIssueCategory.REQUIREMENT_CONFLICT,
                            requirement_id=req.requirement_id,
                            message=contra.explanation,
                            severity="error",
                        )
                    )

            sig = (
                req.modality.value,
                (req.actor or "").strip().lower(),
                (req.action or "").strip().lower(),
                (req.scope or "").strip().lower(),
                (req.frequency or "").strip().lower(),
                (req.condition or "").strip().lower(),
                (req.exception or "").strip().lower(),
                (req.approval_requirement or "").strip().lower(),
            )
            if any(sig[1:]) and sig in seen_signatures:
                req.review_required = True
                msg = "Potential duplicate requirement detected."
                if msg not in req.review_reasons:
                    req.review_reasons.append(msg)
                issues.append(
                    ValidationIssue(
                        category=ValidationIssueCategory.DUPLICATE_REQUIREMENT,
                        requirement_id=req.requirement_id,
                        message=msg,
                    )
                )
            else:
                seen_signatures.add(sig)

            # Dangling / incomplete explicit section references
            if parsed_doc is not None:
                known_secs = {s.number for s in parsed_doc.sections if s.number}
                for ref_num in re.findall(r"\b(?:section|clause|article)\s+(\d+(?:\.\d+)*)\b", req.requirement_text, re.IGNORECASE):
                    if ref_num not in known_secs:
                        req.review_required = True
                        ref_msg = f"Unresolved external or missing reference: Section {ref_num}."
                        if ref_msg not in req.review_reasons:
                            req.review_reasons.append(ref_msg)
                        issues.append(
                            ValidationIssue(
                                category=ValidationIssueCategory.ASSOCIATION_UNCERTAINTY,
                                requirement_id=req.requirement_id,
                                message=ref_msg,
                            )
                        )

        # Unresolved fragments & uncertain fragment relationships
        if unresolved_fragments:
            warnings.append(
                f"{len(unresolved_fragments)} requirement-bearing fragment(s) could not be confidently "
                f"associated with an anchor requirement and are listed under unresolved fragments."
            )
            for uf in unresolved_fragments:
                issues.append(
                    ValidationIssue(
                        category=ValidationIssueCategory.ASSOCIATION_UNCERTAINTY,
                        fragment_id=uf.fragment_id,
                        document_id=uf.document_id,
                        message=f"Unresolved fragment '{uf.fragment_id}': \"{uf.text[:80]}\"",
                    )
                )

        for rel in fragment_relationships or []:
            if not rel.resolved or rel.review_required:
                issues.append(
                    ValidationIssue(
                        category=ValidationIssueCategory.ASSOCIATION_UNCERTAINTY,
                        fragment_id=rel.source_fragment_id,
                        document_id=rel.source_document_id,
                        message=rel.explanation,
                    )
                )

        # Cross-document conflicts & duplicates from Stage 7 dependencies
        meta_by_id: Dict[str, PolicyDocumentMetadata] = {
            m.document_id: m for m in (policy_metadata_list or [])
        }
        for dep in dependencies or []:
            if dep.relationship_type == DependencyRelationType.CONFLICTS_WITH:
                cross_doc = bool(
                    dep.source_document_id
                    and dep.target_document_id
                    and dep.source_document_id != dep.target_document_id
                )
                src_meta = meta_by_id.get(dep.source_document_id or "")
                tgt_meta = meta_by_id.get(dep.target_document_id or "")
                precedence_note = ""
                if cross_doc:
                    if src_meta and tgt_meta:
                        if src_meta.document_status == DocumentStatus.ACTIVE and tgt_meta.document_status == DocumentStatus.ACTIVE:
                            precedence_note = " Both documents are active; precedence is ambiguous."
                        elif src_meta.document_status != tgt_meta.document_status:
                            precedence_note = (
                                f" Document statuses differ ({src_meta.document_status.value} vs {tgt_meta.document_status.value})."
                            )
                    for rid in (dep.source_requirement_id, dep.target_requirement_id):
                        r_obj = req_map.get(rid)
                        if r_obj:
                            r_obj.review_required = True
                            c_msg = f"Cross-document conflict with {dep.target_requirement_id if rid == dep.source_requirement_id else dep.source_requirement_id}: {dep.explanation}{precedence_note}"
                            if c_msg not in r_obj.review_reasons:
                                r_obj.review_reasons.append(c_msg)
                issues.append(
                    ValidationIssue(
                        category=ValidationIssueCategory.REQUIREMENT_CONFLICT,
                        requirement_id=dep.source_requirement_id,
                        document_id=dep.source_document_id,
                        message=f"{dep.explanation}{precedence_note}",
                        severity="error" if cross_doc else "warning",
                    )
                )
            elif dep.relationship_type == DependencyRelationType.DUPLICATES:
                issues.append(
                    ValidationIssue(
                        category=ValidationIssueCategory.DUPLICATE_REQUIREMENT,
                        requirement_id=dep.source_requirement_id,
                        document_id=dep.source_document_id,
                        message=dep.explanation,
                    )
                )

        # Version & applicability ambiguity across multiple documents
        if policy_metadata_list and len(policy_metadata_list) > 1:
            missing_ver = [m for m in policy_metadata_list if not m.version]
            non_active = [m for m in policy_metadata_list if m.document_status != DocumentStatus.ACTIVE]
            if missing_ver:
                issues.append(
                    ValidationIssue(
                        category=ValidationIssueCategory.VERSION_AMBIGUITY,
                        message=(
                            f"{len(missing_ver)} document(s) in multi-document batch lack explicit version metadata "
                            f"({', '.join(m.document_name for m in missing_ver)})."
                        ),
                    )
                )
            for m in non_active:
                issues.append(
                    ValidationIssue(
                        category=ValidationIssueCategory.VERSION_AMBIGUITY,
                        document_id=m.document_id,
                        message=f"Document '{m.document_name}' has status '{m.document_status.value}'.",
                    )
                )

        return requirements, warnings, issues
