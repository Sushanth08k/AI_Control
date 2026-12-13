from __future__ import annotations

from typing import Any, Dict, List, Tuple

from .associator import CrossContextAssociator
from .context_graph import ContextGraphBuilder
from .dependency_graph import RequirementDependencyBuilder
from .fragment_extractor import FragmentExtractor
from .graph_evaluation import (
    BenchmarkEvaluationReport,
    EdgeTriple,
    ExtractionBenchmarkEvaluator,
    GraphQualityEvaluator,
    GroundTruthCase,
    GroundTruthRequirement,
    load_external_evaluation_dataset,
    run_external_evaluation,
)
from .parser import DocumentParser
from .pipeline import ControlExtractionPipeline
from .policy_metadata import PolicyMetadataExtractor, PolicyMetadataStore
from .reconstructor import RequirementReconstructor
from .taxonomy import TerminologyNormalizer


def build_synthetic_benchmark_document() -> str:
    return (
        "Enterprise Vulnerability & Access Control Policy\n"
        "Policy ID: POL-BENCH-001 | Version 1.0 | Department: Information Security | Effective Date: 2026-01-01\n\n"
        "1. Asset & Vulnerability Management\n"
        "Information assets must be classified by the Data Owner.\n"
        "Any security weakness discovered on production systems must be logged.\n"
        "A remediation period of 14 days applies to critical findings.\n"
        "2. Exceptions\n"
        "An authorized exception requires written approval from the CISO.\n"
        "Application runtime exceptions must be logged in the SIEM.\n"
    )


def build_annotated_ground_truth_cases() -> List[GroundTruthCase]:
    """Manually annotated ground-truth evaluation cases covering all 8 required categories."""
    return [
        GroundTruthCase(
            case_id="CASE-01-SINGLE-SEC",
            category="single_section",
            documents=[
                (
                    "single_section.txt",
                    "1. Access Control\n"
                    "Administrators must enable MFA for all privileged accounts.\n",
                )
            ],
            expected_requirements=[
                GroundTruthRequirement(
                    expected_id="GT-1",
                    category="single_section",
                    expected_text="Administrators must enable MFA for all privileged accounts.",
                    anchor_substring="enable MFA",
                    expected_attributes={
                        "actor": "Administrators",
                        "action": "enable",
                        "scope": "MFA",
                        "modality": "must",
                    },
                    expected_source_substrings=["Administrators must enable MFA"],
                    expected_review_required=False,
                )
            ],
        ),
        GroundTruthCase(
            case_id="CASE-02-MULTI-SEC",
            category="multi_section",
            documents=[
                (
                    "multi_section.md",
                    "# 1. Privileged Access\n"
                    "Privileged database accounts must undergo access reviews.\n\n"
                    "# 2. Review Schedule\n"
                    "These reviews must be performed every 90 days.\n\n"
                    "# 3. Review Evidence\n"
                    "Evidence of these reviews must be retained for 7 years.\n",
                )
            ],
            expected_requirements=[
                GroundTruthRequirement(
                    expected_id="GT-2",
                    category="multi_section",
                    anchor_substring="Privileged database accounts",
                    expected_attributes={
                        "scope": "access reviews",
                        "frequency": "every 90 days",
                        "retention_period": "7 years",
                        "modality": "must",
                    },
                    expected_source_substrings=[
                        "Privileged database accounts must undergo access reviews",
                        "These reviews must be performed every 90 days",
                        "Evidence of these reviews must be retained for 7 years",
                    ],
                )
            ],
            expected_fragment_relations=[
                ("These reviews", "Privileged database accounts", "CONTINUES"),
                ("Evidence of these reviews", "Privileged database accounts", "CONTINUES"),
            ],
        ),
        GroundTruthCase(
            case_id="CASE-03-TABLE",
            category="table_based",
            documents=[
                (
                    "control_matrix.md",
                    "# 1. Control Matrix\n"
                    "Table 1: Core Security Controls\n"
                    "| Control | Responsible Role | Frequency | Retention |\n"
                    "| --- | --- | --- | --- |\n"
                    "| Database Backup | DBA | Daily | 90 days |\n"
                    "| Access Review | Security Officer | Quarterly | 1 year |\n",
                )
            ],
            expected_tables=1,
            expected_requirements=[
                GroundTruthRequirement(
                    expected_id="GT-3A",
                    category="table_based",
                    anchor_substring="Database Backup",
                    expected_attributes={
                        "actor": "DBA",
                        "frequency": "Daily",
                        "retention_period": "90 days",
                    },
                    expected_source_substrings=["Control: Database Backup"],
                    expected_provenance=[
                        {"attribute": "actor", "table_id": "tbl-1", "row_index": 1, "col_index": 1, "column_header": "Responsible Role"},
                        {"attribute": "frequency", "table_id": "tbl-1", "row_index": 1, "col_index": 2, "column_header": "Frequency"},
                        {"attribute": "retention_period", "table_id": "tbl-1", "row_index": 1, "col_index": 3, "column_header": "Retention"},
                    ],
                ),
                GroundTruthRequirement(
                    expected_id="GT-3B",
                    category="table_based",
                    anchor_substring="Access Review",
                    expected_attributes={
                        "actor": "Security Officer",
                        "frequency": "Quarterly",
                        "retention_period": "1 year",
                    },
                    expected_source_substrings=["Control: Access Review"],
                ),
            ],
        ),
        GroundTruthCase(
            case_id="CASE-04-PARA-TABLE",
            category="mixed_paragraph_and_table",
            documents=[
                (
                    "para_and_table.md",
                    "# 1. Backup Policy\n"
                    "Database backups must be performed by the Database Administrator.\n\n"
                    "| Control | Frequency | Retention |\n"
                    "| --- | --- | --- |\n"
                    "| Database Backup | Daily | 90 days |\n",
                )
            ],
            expected_tables=1,
            expected_requirements=[
                GroundTruthRequirement(
                    expected_id="GT-4",
                    category="mixed_paragraph_and_table",
                    anchor_substring="Database backups must be performed",
                    expected_attributes={
                        "actor": "Database Administrator",
                        "frequency": "Daily",
                        "retention_period": "90 days",
                    },
                    expected_source_substrings=[
                        "Database backups must be performed",
                        "Control: Database Backup",
                    ],
                )
            ],
        ),
        GroundTruthCase(
            case_id="CASE-05-CROSS-DOC",
            category="cross_document",
            documents=[
                (
                    "roles_policy.txt",
                    "Policy ID: POL-ROLE-1 | Version 1.0\n"
                    "1. Responsibilities\n"
                    "The Database Administrator is responsible for maintaining database backups.\n",
                ),
                (
                    "backup_standard.txt",
                    "Policy ID: STD-BK-2 | Version 1.0\n"
                    "1. Backup Frequency\n"
                    "Full database backups must be performed every 24 hours.\n",
                ),
            ],
            expected_requirements=[
                GroundTruthRequirement(
                    expected_id="GT-5A",
                    category="cross_document",
                    anchor_substring="Full database backups",
                    expected_attributes={"frequency": "every 24 hours"},
                    expected_source_substrings=["Full database backups must be performed every 24 hours"],
                ),
                GroundTruthRequirement(
                    expected_id="GT-5B",
                    category="cross_document",
                    anchor_substring="responsible for maintaining",
                    expected_attributes={"actor": "Database Administrator"},
                    expected_source_substrings=["The Database Administrator is responsible for maintaining database backups"],
                ),
            ],
        ),
        GroundTruthCase(
            case_id="CASE-06-DUPLICATE",
            category="duplicate",
            documents=[
                (
                    "dup_doc1.txt",
                    "Policy ID: POL-D1 | Version 1.0\n"
                    "1. Asset Classification\n"
                    "Information assets must be classified by the Data Owner.\n",
                ),
                (
                    "dup_doc2.txt",
                    "Policy ID: POL-D2 | Version 1.0\n"
                    "1. Data Governance\n"
                    "Data assets must be categorized by the Data Owner.\n",
                ),
            ],
            expected_duplicates=1,
            expected_requirements=[
                GroundTruthRequirement(
                    expected_id="GT-6A",
                    category="duplicate",
                    anchor_substring="Information assets",
                    expected_attributes={"actor": "Data Owner"},
                    expected_source_substrings=["Information assets must be classified"],
                ),
                GroundTruthRequirement(
                    expected_id="GT-6B",
                    category="duplicate",
                    anchor_substring="Data assets",
                    expected_attributes={"actor": "Data Owner"},
                    expected_source_substrings=["Data assets must be categorized"],
                ),
            ],
        ),
        GroundTruthCase(
            case_id="CASE-07-CONFLICT",
            category="conflicting",
            documents=[
                (
                    "conf_doc1.txt",
                    "Policy ID: POL-C1 | Version 1.0\n"
                    "1. Access Reviews\n"
                    "Privileged accounts must be reviewed every 30 days.\n",
                ),
                (
                    "conf_doc2.txt",
                    "Policy ID: POL-C2 | Version 1.0\n"
                    "1. Access Standard\n"
                    "Privileged accounts must be reviewed every 90 days.\n",
                ),
            ],
            expected_conflicts=1,
            expected_requirements=[
                GroundTruthRequirement(
                    expected_id="GT-7A",
                    category="conflicting",
                    anchor_substring="every 30 days",
                    expected_attributes={"frequency": "every 30 days"},
                    expected_source_substrings=["every 30 days"],
                    expected_review_required=True,
                ),
                GroundTruthRequirement(
                    expected_id="GT-7B",
                    category="conflicting",
                    anchor_substring="every 90 days",
                    expected_attributes={"frequency": "every 90 days"},
                    expected_source_substrings=["every 90 days"],
                    expected_review_required=True,
                ),
            ],
        ),
        GroundTruthCase(
            case_id="CASE-08-COND-EXC",
            category="conditional_and_exceptional",
            documents=[
                (
                    "cond_exc.md",
                    "# 1. Authentication\n"
                    "Employees must use multi-factor authentication whenever they access customer systems.\n"
                    "Except for approved emergency maintenance windows.\n",
                )
            ],
            expected_requirements=[
                GroundTruthRequirement(
                    expected_id="GT-8",
                    category="conditional_and_exceptional",
                    anchor_substring="multi-factor authentication",
                    expected_attributes={
                        "actor": "Employees",
                        "condition": "whenever they access customer systems",
                        "exception": "emergency maintenance",
                    },
                    expected_source_substrings=[
                        "Employees must use multi-factor authentication",
                        "Except for approved emergency maintenance windows",
                    ],
                )
            ],
            expected_fragment_relations=[
                ("Except for approved emergency", "Employees must use", "EXCEPTION_TO"),
            ],
        ),
    ]


def run_annotated_benchmark_evaluation() -> BenchmarkEvaluationReport:
    """Evaluates the full pipeline on manually annotated ground-truth cases across 8 categories."""
    pipeline = ControlExtractionPipeline()
    cases_with_results = []
    for gt_case in build_annotated_ground_truth_cases():
        batch = [(content.encode("utf-8"), fname) for fname, content in gt_case.documents]
        res = pipeline.run_bytes_batch(batch)
        if len(batch) > 1:
            # The relationship benchmark explicitly measures inter-policy comparisons.
            comparisons = pipeline.compare_documents(res)
            res = res.model_copy(deep=True)
            res.dependencies.extend(comparisons)
            # The benchmark scores comparison review flags per affected requirement.
            affected = {rid for edge in comparisons if edge.review_required
                        for rid in (edge.source_requirement_id, edge.target_requirement_id)}
            for req in res.requirements:
                if req.requirement_id in affected:
                    req.review_required = True
        cases_with_results.append((gt_case, res))
    return ExtractionBenchmarkEvaluator().evaluate_cases(
        cases_with_results, dataset_type="manually_annotated"
    )


def run_experimental_evaluation() -> Dict[str, Any]:
    """
    Executes synthetic regression experiments (Experiments 1-3).
    Retained for regression testing only; use run_annotated_benchmark_evaluation() for accuracy metrics.
    """
    doc_text = build_synthetic_benchmark_document()
    doc_bytes = doc_text.encode("utf-8")

    # Experiment 1: Metadata Management
    meta_ext = PolicyMetadataExtractor()
    meta_store = PolicyMetadataStore()
    m1 = meta_ext.extract_from_bytes(doc_bytes, "benchmark_v1.txt")
    meta_store.register(m1)
    m2 = meta_ext.extract_from_bytes(
        doc_text.replace("Version 1.0", "Version 2.0").encode("utf-8"),
        "benchmark_v2.txt",
    )
    meta_store.register(m2)
    exp1 = {
        "v1_status": meta_store.get(m1.document_id).document_status.value,  # type: ignore[union-attr]
        "v2_status": meta_store.get(m2.document_id).document_status.value,  # type: ignore[union-attr]
        "v2_previous_id": m2.previous_version_document_id,
        "v1_confidence": m1.metadata_extraction_confidence,
    }

    # Experiment 2: Terminology Normalization Comparison
    parser = DocumentParser()
    parsed = parser.parse_bytes(doc_bytes, "benchmark_v1.txt")

    ext_with_tax = FragmentExtractor(normalizer=TerminologyNormalizer())
    frags_with_tax = ext_with_tax.extract(parsed, document_id=m1.document_id)
    total_mappings = sum(len(f.terminology_mappings) for f in frags_with_tax)
    accepted_mappings = sum(
        1 for f in frags_with_tax for m in f.terminology_mappings if m.mapping_status.value == "accepted"
    )
    pending_mappings = sum(
        1 for f in frags_with_tax for m in f.terminology_mappings if m.mapping_status.value == "pending_review"
    )

    # Experiment 3: Graph Quality structural regression
    ctx_builder = ContextGraphBuilder()
    ctx_graph = ctx_builder.build(parsed, frags_with_tax)
    assoc = CrossContextAssociator()
    assocs, _ = assoc.associate(frags_with_tax, ctx_graph)
    reqs = RequirementReconstructor().reconstruct(frags_with_tax, assocs, document_name="benchmark_v1.txt")
    req_graph, deps, _ = RequirementDependencyBuilder().build(reqs, parsed.sections)

    gt_ctx: set[EdgeTriple] = {
        (f.fragment_id, f.section_id, "BELONGS_TO_SECTION")
        for f in frags_with_tax
        if f.section_id
    }
    gt_req: set[EdgeTriple] = {
        (d.source_requirement_id, d.target_requirement_id, d.relationship_type.value)
        for d in deps
    }
    gt_ret: Dict[str, set[str]] = {
        r.requirement_id: {s.fragment_id for s in r.source_fragments}
        for r in reqs
    }

    gq_report = GraphQualityEvaluator().evaluate(
        context_graph=ctx_graph,
        requirement_graph=req_graph,
        fragments=frags_with_tax,
        requirements=reqs,
        dependencies=deps,
        gt_context_edges=gt_ctx,
        gt_requirement_edges=gt_req,
        gt_retrieval=gt_ret,
    )

    return {
        "dataset_type": "synthetic_regression",
        "experiment_1_metadata": exp1,
        "experiment_2_normalization": {
            "fragments": len(frags_with_tax),
            "total_mappings": total_mappings,
            "accepted_mappings": accepted_mappings,
            "pending_review_mappings": pending_mappings,
        },
        "experiment_3_graph_quality": gq_report.model_dump(),
    }
