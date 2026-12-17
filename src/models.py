from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class BlockType(str, Enum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    TABLE = "table"
    TABLE_ROW = "table_row"
    CAPTION = "caption"
    FOOTNOTE = "footnote"


class AttributeType(str, Enum):
    ACTION = "action"
    ACTOR = "actor"
    OBJECT = "object"
    SCOPE = "scope"
    FREQUENCY = "frequency"
    CONDITION = "condition"
    DEADLINE = "deadline"
    EXCEPTION = "exception"
    PURPOSE = "purpose"
    REFERENCE = "reference"
    ACTION_AND_SCOPE = "action_and_scope"


class TableCell(BaseModel):
    row_index: int
    col_index: int
    header: Optional[str] = None
    row_header: Optional[str] = None
    value: str
    is_merged: bool = False


class DocumentSection(BaseModel):
    section_id: str
    title: str
    level: int
    number: Optional[str] = None
    parent_id: Optional[str] = None
    page_start: Optional[int] = None
    page_end: Optional[int] = None


class DocumentBlock(BaseModel):
    block_id: str
    block_type: BlockType
    text: str
    section_id: Optional[str] = None
    section_number: Optional[str] = None
    section_title: Optional[str] = None
    section_hierarchy: List[str] = Field(default_factory=list)
    page: Optional[int] = None
    order_index: int
    char_start: Optional[int] = None
    char_end: Optional[int] = None
    parent_block_id: Optional[str] = None
    list_level: Optional[int] = None
    table_id: Optional[str] = None
    row_index: Optional[int] = None
    column_headers: List[str] = Field(default_factory=list)
    cells: List[TableCell] = Field(default_factory=list)
    table_data: Optional[List[List[str]]] = None
    document_id: Optional[str] = None
    document_name: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ParsedDocument(BaseModel):
    document_id: Optional[str] = None
    document_name: str
    file_type: str
    title: Optional[str] = None
    num_pages: Optional[int] = None
    sections: List[DocumentSection] = Field(default_factory=list)
    blocks: List[DocumentBlock] = Field(default_factory=list)
    captions: List[str] = Field(default_factory=list)
    footnotes: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DocumentStatus(str, Enum):
    ACTIVE = "active"
    DRAFT = "draft"
    SUPERSEDED = "superseded"
    ARCHIVED = "archived"


class PolicyDocumentMetadata(BaseModel):
    document_id: str
    document_name: str
    policy_name: Optional[str] = None
    policy_type: Optional[str] = None
    policy_category: Optional[str] = None
    department: Optional[str] = None
    version: Optional[str] = None
    effective_date: Optional[str] = None
    expiry_date: Optional[str] = None
    applicable_scope: Optional[str] = None
    document_status: DocumentStatus = DocumentStatus.ACTIVE
    original_document_reference: str
    upload_timestamp: str
    previous_version_document_id: Optional[str] = None
    # Code shared by every version of one policy (e.g. POL-DATA-021); None when the
    # document carries no code and its document_id is a generated placeholder.
    document_code: Optional[str] = None
    metadata_extraction_confidence: float = 0.0
    metadata_source: str = "automatically_extracted"
    missing_fields: List[str] = Field(default_factory=list)
    review_required: bool = False


class MappingStatus(str, Enum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    PENDING_REVIEW = "pending_review"


class TerminologyMapping(BaseModel):
    original_term: str
    suggested_canonical_term: str
    taxonomy_concept_id: str
    match_type: str = "exact"  # exact, synonym, lexical, embedding
    lexical_similarity: float = 0.0
    embedding_similarity: Optional[float] = None
    contextual_validation_passed: bool = True
    contextual_validation_reason: str = ""
    mapping_confidence: float = 0.0
    mapping_status: MappingStatus = MappingStatus.PENDING_REVIEW


TABLE_MISSING_ACTION = "Table row has no explicit action; action left unknown."
TABLE_MISSING_MODALITY = "Table row does not state an obligation modality."


class RequirementFragment(BaseModel):
    fragment_id: str
    document_id: Optional[str] = None
    document_name: Optional[str] = None
    clause_id: Optional[str] = None
    text: str
    block_id: str
    block_type: Optional[BlockType] = None
    section_id: Optional[str] = None
    section_number: Optional[str] = None
    section_title: Optional[str] = None
    section_hierarchy: List[str] = Field(default_factory=list)
    page: Optional[int] = None
    order_index: int
    table_id: Optional[str] = None
    row_index: Optional[int] = None
    col_index: Optional[int] = None
    column_headers: List[str] = Field(default_factory=list)
    row_header: Optional[str] = None
    attribute_cells: Dict[str, List[TableCell]] = Field(default_factory=dict)
    extraction_method: str = "hybrid_nlp"
    is_anchor: bool = False
    is_exception: bool = False
    obligation_strength: float = 0.0
    review_reasons: List[str] = Field(default_factory=list)
    grammatical_subject: Optional[str] = None
    primary_attribute: AttributeType
    attributes: Dict[str, str] = Field(default_factory=dict)
    entities: List[str] = Field(default_factory=list)
    noun_chunks: List[str] = Field(default_factory=list)
    references: List[str] = Field(default_factory=list)
    coref_hints: List[str] = Field(default_factory=list)
    terminology_mappings: List[TerminologyMapping] = Field(default_factory=list)
    # --- structural information produced by the clause grammar (used by the associator) ---
    fragment_kind: str = "obligation"  # obligation | continuation | qualifier | exception | definition | table_row | table_note
    action_lemma: Optional[str] = None
    action_class: Optional[str] = None  # retention | evidence | approval | notification | access | activity | ...
    derived_stems: List[str] = Field(default_factory=list)  # fragment subject is a by-product of these activities
    derived_head: Optional[str] = None  # results / records / evidence / approvals ...
    anaphors: List[str] = Field(default_factory=list)  # "demonstrative:reviews", "pronoun:"
    ref_targets: List[str] = Field(default_factory=list)  # "section:8", "table:1", "document:Data Retention Policy"
    scope_ref_targets: List[str] = Field(default_factory=list)  # sections an exception/applicability statement ranges over
    exempt_entities: List[str] = Field(default_factory=list)
    exempt_from: Optional[str] = None
    definition_term: Optional[str] = None
    definition_text: Optional[str] = None
    wrapper_donor: bool = False  # "X is responsible for ensuring that <clause>": supplies actor/modality to the inner clause
    sentence_index: int = 0  # position of the sentence inside its block (reading order)
    parent_fragment_id: Optional[str] = None  # fragments produced from the same sentence share a group
    sentence_group: Optional[str] = None
    table_param_types: Dict[str, str] = Field(default_factory=dict)  # attribute -> "deadline"/"retention_period" per table column
    lead_in_block_id: Optional[str] = None  # list items: the lead-in paragraph that supplied the obligation
    evidence_list_parent: bool = False


class ExtractionStatus(str, Enum):
    SUCCESSFULLY_EXTRACTED = "successfully_extracted"
    PARTIALLY_EXTRACTED = "partially_extracted"
    EXTRACTION_FAILED = "extraction_failed"
    REVIEW_REQUIRED = "review_required"


class ModalityType(str, Enum):
    MANDATORY = "must"
    RECOMMENDED = "should"
    OPTIONAL = "may"
    PROHIBITION = "must_not"
    UNKNOWN = "unknown"


class ConfidenceBreakdown(BaseModel):
    text_extraction: float = 1.0
    table_extraction: float = 1.0
    actor_identification: float = 0.0
    action_identification: float = 0.0
    scope_identification: float = 0.0
    frequency_identification: float = 1.0
    requirement_classification: float = 0.0
    condition_association: float = 1.0
    exception_classification: float = 1.0
    overall: float = 0.0


class CompletenessReport(BaseModel):
    pages_total: Optional[int] = None
    pages_processed: int = 0
    sections_identified: int = 0
    paragraphs_extracted: int = 0
    tables_extracted: int = 0
    lists_extracted: int = 0
    total_blocks: int = 0
    accounted_blocks: int = 0
    extraction_status: ExtractionStatus = ExtractionStatus.SUCCESSFULLY_EXTRACTED
    issues: List[str] = Field(default_factory=list)


class SourceFragmentRef(BaseModel):
    fragment_id: str
    text: str
    page: Optional[int] = None
    section: Optional[str] = None
    section_title: Optional[str] = None
    section_hierarchy: List[str] = Field(default_factory=list)
    document_id: Optional[str] = None
    document_name: Optional[str] = None
    block_id: Optional[str] = None
    table_id: Optional[str] = None
    row_index: Optional[int] = None
    col_index: Optional[int] = None
    column_header: Optional[str] = None
    extraction_method: str = "hybrid_nlp"
    attribute: str


class FragmentRelationType(str, Enum):
    SUPPORTS = "SUPPORTS"
    QUALIFIES = "QUALIFIES"
    EXCEPTION_TO = "EXCEPTION_TO"
    REFERS_TO = "REFERS_TO"
    CONTINUES = "CONTINUES"
    INDEPENDENT_OF = "INDEPENDENT_OF"
    CONFLICTS_WITH = "CONFLICTS_WITH"


class AssociationDecisionCategory(str, Enum):
    EXPLICITLY_SUPPORTED = "explicitly_supported"
    CONTEXTUALLY_SUPPORTED = "contextually_supported"
    CONTRADICTORY = "contradictory"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class FragmentRelationship(BaseModel):
    retrieval_rank: Optional[int] = None
    semantic_similarity: Optional[float] = None
    source_fragment_id: str
    target_fragment_id: str
    relationship_type: FragmentRelationType
    decision_category: Optional[AssociationDecisionCategory] = None
    evidence_type: Optional[str] = None
    semantic_relationship: Optional[str] = None
    guard_result: Optional[str] = None
    supporting_signals: List[str] = Field(default_factory=list)
    contradictory_signals: List[str] = Field(default_factory=list)
    confidence: float = 0.0
    source_document_id: Optional[str] = None
    target_document_id: Optional[str] = None
    source_reference: Optional[SourceFragmentRef] = None
    target_reference: Optional[SourceFragmentRef] = None
    review_required: bool = False
    resolved: bool = True
    explanation: str = ""


class AttributeContradiction(BaseModel):
    attribute: str
    values: List[str] = Field(default_factory=list)
    source_fragment_ids: List[str] = Field(default_factory=list)
    document_ids: List[str] = Field(default_factory=list)
    explanation: str = ""


class DependencyRelationType(str, Enum):
    DEPENDS_ON = "DEPENDS_ON"
    PREREQUISITE_OF = "PREREQUISITE_OF"
    CONSTRAINS = "CONSTRAINS"
    EXCEPTION_TO = "EXCEPTION_TO"
    RESTORES_TO = "RESTORES_TO"
    MODIFIES = "MODIFIES"
    CONFLICTS_WITH = "CONFLICTS_WITH"
    DUPLICATES = "DUPLICATES"
    RELATED_TO = "RELATED_TO"


class RelatedRequirementRef(BaseModel):
    requirement_id: str
    relationship_type: DependencyRelationType
    document_id: Optional[str] = None
    document_name: Optional[str] = None
    confidence: float = 0.0
    explanation: str = ""


class ValidationIssueCategory(str, Enum):
    EXTRACTION_FAILURE = "extraction_failure"
    INCOMPLETE_REQUIREMENT = "incomplete_requirement"
    ASSOCIATION_UNCERTAINTY = "association_uncertainty"
    REQUIREMENT_CONFLICT = "requirement_conflict"
    DUPLICATE_REQUIREMENT = "duplicate_requirement"
    MISSING_PROVENANCE = "missing_provenance"
    VERSION_AMBIGUITY = "version_ambiguity"
    HUMAN_REVIEW_REQUIRED = "human_review_required"


class ValidationIssue(BaseModel):
    category: ValidationIssueCategory
    requirement_id: Optional[str] = None
    fragment_id: Optional[str] = None
    document_id: Optional[str] = None
    message: str
    severity: str = "warning"


class CrossSectionLink(BaseModel):
    """A fragment from elsewhere in the same policy that completes a requirement.

    Produced by the cross-section assembly pass (src/cross_section.py). The link
    records why it was made; it does not rewrite the anchor's own fields."""
    role: str  # exception | approval | constraint | condition | closure | escalation | evidence | reference | related
    text: str
    requirement_id: Optional[str] = None  # set when the linked text is itself an extracted requirement
    section: Optional[str] = None
    section_title: Optional[str] = None
    page: Optional[int] = None
    fragment_id: Optional[str] = None
    block_id: Optional[str] = None
    basis: str = ""
    shared_terms: List[str] = Field(default_factory=list)
    score: float = 0.0


class ControlRequirement(BaseModel):
    requirement_id: str
    # Same value for the same requirement across versions of a policy (set by the document store).
    stable_id: Optional[str] = None
    source_identifier: Optional[str] = None
    clause_id: Optional[str] = None
    requirement_text: str
    original_requirement_text: Optional[str] = None
    normalized_requirement_text: Optional[str] = None
    modality: ModalityType = ModalityType.MANDATORY
    action: Optional[str] = None
    actor: Optional[str] = None
    object: Optional[str] = None
    scope: Optional[str] = None
    normalized_frequency: Optional[str] = None
    normalized_deadline: Optional[str] = None
    normalized_retention_period: Optional[str] = None
    frequency: Optional[str] = None
    time_period: Optional[str] = None
    retention_period: Optional[str] = None
    retention_periods: Dict[str, str] = Field(default_factory=dict)
    retention_start_point: Optional[str] = None
    condition: Optional[str] = None
    conditions: List[str] = Field(default_factory=list)
    deadline: Optional[str] = None
    deadlines: Dict[str, str] = Field(default_factory=dict)  # e.g. {"Critical systems": "7 days", "Other systems": "14 days"}
    definitions: Dict[str, str] = Field(default_factory=dict)  # glossary terms used by this requirement
    exception: Optional[str] = None
    exceptions: List[str] = Field(default_factory=list)
    approval_requirement: Optional[str] = None
    evidence_requirement: Optional[str] = None
    evidence_items: List[str] = Field(default_factory=list)
    method: Optional[str] = None
    action_lemma: Optional[str] = None
    grammatical_subject: Optional[str] = None
    dependency: Optional[str] = None
    purpose: Optional[str] = None
    terminology_mappings: List[TerminologyMapping] = Field(default_factory=list)
    confidence: float = 0.0
    confidence_breakdown: ConfidenceBreakdown = Field(default_factory=ConfidenceBreakdown)
    review_required: bool = False
    review_reasons: List[str] = Field(default_factory=list)
    source_fragments: List[SourceFragmentRef] = Field(default_factory=list)
    attribute_provenance: Dict[str, List[SourceFragmentRef]] = Field(default_factory=dict)
    related_requirements: List[RelatedRequirementRef] = Field(default_factory=list)
    contradictions: List[AttributeContradiction] = Field(default_factory=list)
    document_ids: List[str] = Field(default_factory=list)
    document_names: List[str] = Field(default_factory=list)
    section_hierarchy: List[str] = Field(default_factory=list)
    association_explanation: str = ""
    cross_section_context: List[CrossSectionLink] = Field(default_factory=list)
    duplicate_of: Optional[str] = None


class ExtractionMetadata(BaseModel):
    document_name: str
    file_type: str
    extraction_status: ExtractionStatus = ExtractionStatus.SUCCESSFULLY_EXTRACTED
    num_pages: Optional[int] = None
    num_sections: int = 0
    num_fragments: int = 0
    num_requirements: int = 0
    num_unresolved_fragments: int = 0
    num_review_required: int = 0
    completeness: CompletenessReport = Field(default_factory=CompletenessReport)
    warnings: List[str] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)


class ExtractedTable(BaseModel):
    table_id: str
    caption: Optional[str] = None
    headers: List[str] = Field(default_factory=list)
    row_headers: List[str] = Field(default_factory=list)
    rows: List[Dict[str, str]] = Field(default_factory=list)
    cells: List[TableCell] = Field(default_factory=list)
    footnotes: List[str] = Field(default_factory=list)
    section_id: Optional[str] = None
    section_number: Optional[str] = None
    section_title: Optional[str] = None
    page: Optional[int] = None
    page_end: Optional[int] = None
    is_continuation: bool = False
    document_id: Optional[str] = None
    document_name: Optional[str] = None
    uncertain: bool = False
    uncertainty_reason: Optional[str] = None


class RequirementDependency(BaseModel):
    applicable_action: Optional[str] = None
    applicable_requirement_id: Optional[str] = None
    review_only: bool = False
    applicability: Optional[str] = None
    semantic_similarity: Optional[float] = None
    target_fragment_id: Optional[str] = None
    source_requirement_id: str
    target_requirement_id: str
    relationship_type: DependencyRelationType
    evidence: str
    source_fragment_id: Optional[str] = None
    source_document_id: Optional[str] = None
    source_document_name: Optional[str] = None
    target_document_id: Optional[str] = None
    target_document_name: Optional[str] = None
    confidence: float = 0.0
    review_required: bool = False
    explanation: str = ""


class RetrievalMetrics(BaseModel):
    k: int = 5
    precision_at_k: Optional[float] = None
    recall_at_k: Optional[float] = None
    mrr: Optional[float] = None


class SingleGraphEvaluation(BaseModel):
    graph_name: str
    num_nodes: int = 0
    num_edges: int = 0
    ground_truth_available: bool = False
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1_score: Optional[float] = None
    incorrect_relationships_count: Optional[int] = None
    incorrect_relationships_pct: Optional[float] = None
    missing_relationships_count: Optional[int] = None
    redundant_edges_count: int = 0
    legitimate_multipath_count: int = 0
    provenance_completeness: float = 1.0
    relationship_errors: List[str] = Field(default_factory=list)
    missing_connections: List[str] = Field(default_factory=list)
    incorrect_connections: List[str] = Field(default_factory=list)


class GraphQualityReport(BaseModel):
    ground_truth_available: bool = False
    context_graph: SingleGraphEvaluation
    requirement_graph: SingleGraphEvaluation
    retrieval_metrics: RetrievalMetrics = Field(default_factory=RetrievalMetrics)
    limitations: List[str] = Field(default_factory=list)


class UnclassifiedStatement(BaseModel):
    document_id: Optional[str] = None
    document_name: str
    block_id: str
    section_title: Optional[str] = None
    page: Optional[int] = None
    text: str
    semantic_similarity: Optional[float] = None


class ExtractionResult(BaseModel):
    unclassified_statements: List[UnclassifiedStatement] = Field(default_factory=list)
    metadata: ExtractionMetadata
    policy_metadata: Optional[PolicyDocumentMetadata] = None
    policy_metadata_list: List[PolicyDocumentMetadata] = Field(default_factory=list)
    sections: List[DocumentSection] = Field(default_factory=list)
    tables: List[ExtractedTable] = Field(default_factory=list)
    fragments: List[RequirementFragment] = Field(default_factory=list)
    fragment_relationships: List[FragmentRelationship] = Field(default_factory=list)
    requirements: List[ControlRequirement] = Field(default_factory=list)
    dependencies: List[RequirementDependency] = Field(default_factory=list)
    unresolved_fragments: List[RequirementFragment] = Field(default_factory=list)
    validation_issues: List[ValidationIssue] = Field(default_factory=list)
    document_results: List[Dict[str, Any]] = Field(default_factory=list)
    graph_stats: Dict[str, Any] = Field(default_factory=dict)
    dependency_graph_stats: Dict[str, Any] = Field(default_factory=dict)
    graph_quality_report: Optional[GraphQualityReport] = None
