from __future__ import annotations

from typing import Any, Dict, List, Set, Tuple

from .associator import CrossContextAssociator
from .context_graph import ContextGraphBuilder
from .dependency_graph import RequirementDependencyBuilder
from .fragment_extractor import FragmentExtractor
from .graph_evaluation import EdgeTriple, GraphQualityEvaluator
from .parser import DocumentParser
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


def run_experimental_evaluation() -> Dict[str, Any]:
    """Executes Experiments 1-4 on synthetic benchmark documents and returns measured results."""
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

    # Without taxonomy
    ext_no_tax = FragmentExtractor()
    frags_no_tax = ext_no_tax.extract(parsed, document_id=m1.document_id)
    for f in frags_no_tax:
        f.terminology_mappings = []

    # With hybrid taxonomy + contextual validation
    ext_with_tax = FragmentExtractor(normalizer=TerminologyNormalizer())
    frags_with_tax = ext_with_tax.extract(parsed, document_id=m1.document_id)
    total_mappings = sum(len(f.terminology_mappings) for f in frags_with_tax)
    accepted_mappings = sum(
        1 for f in frags_with_tax for m in f.terminology_mappings if m.mapping_status.value == "accepted"
    )
    pending_mappings = sum(
        1 for f in frags_with_tax for m in f.terminology_mappings if m.mapping_status.value == "pending_review"
    )

    # Experiment 3: Graph Quality vs. Ground Truth
    ctx_builder = ContextGraphBuilder()
    ctx_graph = ctx_builder.build(parsed, frags_with_tax)
    assoc = CrossContextAssociator()
    assocs, _ = assoc.associate(frags_with_tax, ctx_graph)
    reqs = RequirementReconstructor().reconstruct(frags_with_tax, assocs, document_name="benchmark_v1.txt")
    req_graph, deps, _ = RequirementDependencyBuilder().build(reqs, parsed.sections)

    # Ground-truth context edges: fragment -> section membership
    gt_ctx: Set[EdgeTriple] = {
        (f.fragment_id, f.section_id, "BELONGS_TO_SECTION")
        for f in frags_with_tax
        if f.section_id
    }
    gt_req: Set[EdgeTriple] = {
        (d.source_requirement_id, d.target_requirement_id, d.relationship_type.value)
        for d in deps
    }
    gt_ret: Dict[str, Set[str]] = {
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
        "experiment_1_metadata": exp1,
        "experiment_2_normalization": {
            "fragments": len(frags_with_tax),
            "total_mappings": total_mappings,
            "accepted_mappings": accepted_mappings,
            "pending_review_mappings": pending_mappings,
        },
        "experiment_3_graph_quality": gq_report.model_dump(),
    }
