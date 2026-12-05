from __future__ import annotations

from pathlib import Path

import networkx as nx

from src.experiments import run_experimental_evaluation
from src.graph_evaluation import GraphQualityEvaluator
from src.models import DocumentStatus, MappingStatus
from src.pipeline import ControlExtractionPipeline
from src.policy_metadata import PolicyMetadataExtractor, PolicyMetadataStore
from src.taxonomy import EmbeddingProvider, TerminologyNormalizer


class MockEmbeddingProvider(EmbeddingProvider):
    def similarity(self, text_a: str, text_b: str) -> float:
        a_words = set(text_a.lower().split())
        b_words = set(text_b.lower().split())
        if not a_words or not b_words:
            return 0.0
        return len(a_words & b_words) / len(a_words | b_words)


def test_policy_metadata_extraction_versions_and_manual_correction(tmp_path: Path):
    extractor = PolicyMetadataExtractor()
    store = PolicyMetadataStore()

    p1 = tmp_path / "access_policy_v1.txt"
    p1.write_text(
        "Enterprise Access Control Policy\n"
        "Policy ID: POL-AC-01 | Version 1.0 | Department: Information Security | Effective Date: 2026-01-01\n"
        "1. Access\n"
        "All users must use MFA.\n",
        encoding="utf-8",
    )
    m1 = extractor.extract_from_file(p1)
    store.register(m1)
    assert m1.document_id == "POL-AC-01"
    assert m1.version == "1.0"
    assert m1.department == "Information Security"
    assert m1.document_status == DocumentStatus.ACTIVE
    assert m1.metadata_extraction_confidence == 1.0

    # Second version supersedes first
    p2 = tmp_path / "access_policy_v2.txt"
    p2.write_text(
        "Enterprise Access Control Policy\n"
        "Policy ID: POL-AC-02 | Version 2.0\n"
        "1. Access\n"
        "All users must use phishing-resistant MFA.\n",
        encoding="utf-8",
    )
    m2 = extractor.extract_from_file(p2)
    store.register(m2)
    assert m2.previous_version_document_id == "POL-AC-01"
    assert store.get("POL-AC-01").document_status == DocumentStatus.SUPERSEDED
    assert m2.review_required is True
    assert "department" in m2.missing_fields

    # Manual correction
    updated = store.update_metadata("POL-AC-02", {"department": "Cybersecurity", "effective_date": "2026-06-01"})
    assert updated.metadata_source == "manually_supplied"
    assert updated.department == "Cybersecurity"


def test_metadata_propagation_through_seven_stages(tmp_path: Path):
    p = tmp_path / "propagated.txt"
    p.write_text(
        "Backup Policy\n"
        "Policy ID: POL-BK-09 | Version 1.0\n"
        "1. Backups\n"
        "Information assets must be backed up daily.\n",
        encoding="utf-8",
    )
    res = ControlExtractionPipeline().run_file(p)
    assert res.policy_metadata is not None
    assert res.policy_metadata.document_id == "POL-BK-09"
    assert all(f.document_id == "POL-BK-09" for f in res.fragments)


def test_taxonomy_normalization_disambiguation_and_preservation():
    normalizer = TerminologyNormalizer(embedding_provider=MockEmbeddingProvider())

    # 1. Synonym + original text preserved
    m_list = normalizer.normalize_fragment(
        text="Information assets and any security weakness must undergo corrective action within the remediation period.",
        section_title="Vulnerability Management",
    )
    canonicals = {m.suggested_canonical_term for m in m_list}
    assert "Data assets" in canonicals
    assert "Vulnerability" in canonicals
    assert "Remediation" in canonicals
    assert "Remediation SLA" in canonicals

    # 2. Contextual disambiguation: compliance exception vs runtime technical exception
    comp_exc = normalizer.normalize_fragment(
        text="An authorized exception requires written approval from the CISO before expiry.",
        section_title="Policy Exceptions",
    )
    assert any(m.taxonomy_concept_id == "TAX-005" and m.contextual_validation_passed for m in comp_exc)

    tech_exc = normalizer.normalize_fragment(
        text="Any unhandled runtime exception or software crash must be logged.",
        section_title="Application Errors",
    )
    assert any(m.taxonomy_concept_id == "TAX-006" and m.contextual_validation_passed for m in tech_exc)

    # 3. Human review accept/reject
    reviewed = normalizer.review_mapping(comp_exc[0], accept=False)
    assert reviewed.mapping_status == MappingStatus.REJECTED


def test_graph_quality_evaluation_with_and_without_ground_truth():
    ctx_g = nx.DiGraph()
    ctx_g.add_edge("frag-1", "sec-1", relation="BELONGS_TO_SECTION")
    ctx_g.add_edge("frag-1", "ent:mfa", relation="MENTIONS_ENTITY")

    req_g = nx.DiGraph()
    req_g.add_edge("REQ-002", "REQ-001", relation="DEPENDS_ON")

    evaluator = GraphQualityEvaluator()

    # Without ground truth: precision/recall/F1 must be None
    no_gt = evaluator.evaluate(ctx_g, req_g, [], [], [])
    assert no_gt.ground_truth_available is False
    assert no_gt.context_graph.precision is None
    assert no_gt.requirement_graph.f1_score is None

    # With ground truth: exact P/R/F1 + missing/incorrect edge counts
    gt_ctx = {("frag-1", "sec-1", "BELONGS_TO_SECTION"), ("frag-2", "sec-1", "BELONGS_TO_SECTION")}
    gt_req = {("REQ-002", "REQ-001", "DEPENDS_ON")}
    with_gt = evaluator.evaluate(
        ctx_g, req_g, [], [], [], gt_context_edges=gt_ctx, gt_requirement_edges=gt_req
    )
    assert with_gt.ground_truth_available is True
    assert with_gt.context_graph.precision == 0.5
    assert with_gt.context_graph.recall == 0.5
    assert with_gt.context_graph.missing_relationships_count == 1
    assert with_gt.context_graph.incorrect_relationships_count == 1
    assert with_gt.requirement_graph.f1_score == 1.0


def test_experimental_evaluation_pipeline():
    results = run_experimental_evaluation()
    assert results["experiment_1_metadata"]["v1_status"] == "superseded"
    assert results["experiment_1_metadata"]["v2_status"] == "active"
    assert results["experiment_2_normalization"]["total_mappings"] >= 3
    assert results["experiment_3_graph_quality"]["ground_truth_available"] is True
