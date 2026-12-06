from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx
from pydantic import BaseModel, Field

from .models import (
    ControlRequirement,
    DependencyRelationType,
    ExtractionResult,
    GraphQualityReport,
    RequirementDependency,
    RequirementFragment,
    RetrievalMetrics,
    SingleGraphEvaluation,
)

EdgeTriple = Tuple[str, str, str]  # (source, target, relation)


class GraphQualityEvaluator:
    """
    Independent Stage 6 & experimental evaluator for Context Graph and Requirement Graph.
    Computes precision/recall/F1 only when ground truth is provided; otherwise computes
    structural diagnostics, redundancy, and source traceability.
    """

    def evaluate(
        self,
        context_graph: nx.DiGraph,
        requirement_graph: nx.DiGraph,
        fragments: List[RequirementFragment],
        requirements: List[ControlRequirement],
        dependencies: List[RequirementDependency],
        gt_context_edges: Optional[Set[EdgeTriple]] = None,
        gt_requirement_edges: Optional[Set[EdgeTriple]] = None,
        gt_retrieval: Optional[Dict[str, Set[str]]] = None,
        k: int = 5,
    ) -> GraphQualityReport:
        ctx_eval = self._evaluate_single_graph(
            graph_name="Context Graph",
            graph=context_graph,
            gt_edges=gt_context_edges,
            provenance_completeness=self._compute_context_provenance(fragments),
        )
        req_eval = self._evaluate_single_graph(
            graph_name="Requirement Graph",
            graph=requirement_graph,
            gt_edges=gt_requirement_edges,
            provenance_completeness=self._compute_requirement_provenance(requirements, dependencies),
        )
        retrieval = self._evaluate_retrieval(requirements, gt_retrieval, k=k)

        limitations = []
        if not (gt_context_edges is not None or gt_requirement_edges is not None):
            limitations.append(
                "No ground-truth edge annotations supplied; precision, recall, and F1 are omitted (null)."
            )

        return GraphQualityReport(
            ground_truth_available=bool(gt_context_edges is not None or gt_requirement_edges is not None),
            context_graph=ctx_eval,
            requirement_graph=req_eval,
            retrieval_metrics=retrieval,
            limitations=limitations,
        )

    def _evaluate_single_graph(
        self,
        graph_name: str,
        graph: nx.DiGraph,
        gt_edges: Optional[Set[EdgeTriple]],
        provenance_completeness: float,
    ) -> SingleGraphEvaluation:
        predicted_edges: Set[EdgeTriple] = set()
        redundant_count = 0
        multipath_count = 0
        pair_relations: Dict[Tuple[str, str], List[str]] = {}

        for u, v, data in graph.edges(data=True):
            rel = str(data.get("relation", "RELATED_TO"))
            triple = (str(u), str(v), rel)
            if triple in predicted_edges:
                redundant_count += 1
            predicted_edges.add(triple)
            pair_relations.setdefault((str(u), str(v)), []).append(rel)

        # Legitimate multi-path: same (u, v) connected via distinct relation types
        for _, rels in pair_relations.items():
            if len(set(rels)) > 1:
                multipath_count += len(set(rels)) - 1

        if gt_edges is None:
            return SingleGraphEvaluation(
                graph_name=graph_name,
                num_nodes=graph.number_of_nodes(),
                num_edges=graph.number_of_edges(),
                ground_truth_available=False,
                redundant_edges_count=redundant_count,
                legitimate_multipath_count=multipath_count,
                provenance_completeness=provenance_completeness,
            )

        tp_edges = predicted_edges & gt_edges
        fp_edges = predicted_edges - gt_edges
        fn_edges = gt_edges - predicted_edges

        precision = round(len(tp_edges) / len(predicted_edges), 4) if predicted_edges else (1.0 if not gt_edges else 0.0)
        recall = round(len(tp_edges) / len(gt_edges), 4) if gt_edges else 1.0
        f1 = (
            round(2 * precision * recall / (precision + recall), 4)
            if (precision + recall) > 0
            else 0.0
        )
        incorrect_pct = round((len(fp_edges) / len(predicted_edges)) * 100, 2) if predicted_edges else 0.0

        return SingleGraphEvaluation(
            graph_name=graph_name,
            num_nodes=graph.number_of_nodes(),
            num_edges=graph.number_of_edges(),
            ground_truth_available=True,
            precision=precision,
            recall=recall,
            f1_score=f1,
            incorrect_relationships_count=len(fp_edges),
            incorrect_relationships_pct=incorrect_pct,
            missing_relationships_count=len(fn_edges),
            redundant_edges_count=redundant_count,
            legitimate_multipath_count=multipath_count,
            provenance_completeness=provenance_completeness,
            incorrect_connections=[f"{u} -[{r}]-> {v}" for u, v, r in sorted(fp_edges)],
            missing_connections=[f"{u} -[{r}]-> {v}" for u, v, r in sorted(fn_edges)],
            relationship_errors=(
                [f"{len(fp_edges)} incorrect edge(s), {len(fn_edges)} missing edge(s)."]
                if (fp_edges or fn_edges)
                else []
            ),
        )

    @staticmethod
    def _compute_context_provenance(fragments: List[RequirementFragment]) -> float:
        if not fragments:
            return 1.0
        valid = sum(1 for f in fragments if f.text and f.block_id)
        return round(valid / len(fragments), 4)

    @staticmethod
    def _compute_requirement_provenance(
        requirements: List[ControlRequirement],
        dependencies: List[RequirementDependency],
    ) -> float:
        total = len(requirements) + len(dependencies)
        if total == 0:
            return 1.0
        valid_reqs = sum(1 for r in requirements if len(r.source_fragments) > 0)
        valid_deps = sum(1 for d in dependencies if bool(d.evidence))
        return round((valid_reqs + valid_deps) / total, 4)

    @staticmethod
    def _evaluate_retrieval(
        requirements: List[ControlRequirement],
        gt_retrieval: Optional[Dict[str, Set[str]]],
        k: int = 5,
    ) -> RetrievalMetrics:
        if not gt_retrieval:
            return RetrievalMetrics(k=k)

        req_map = {r.requirement_id: r for r in requirements}
        precisions: List[float] = []
        recalls: List[float] = []
        rrs: List[float] = []

        for req_id, expected_frags in gt_retrieval.items():
            req = req_map.get(req_id)
            if not req:
                precisions.append(0.0)
                recalls.append(0.0)
                rrs.append(0.0)
                continue
            retrieved = [s.fragment_id for s in req.source_fragments[:k]]
            hits = [fid for fid in retrieved if fid in expected_frags]
            precisions.append(len(hits) / min(k, len(retrieved)) if retrieved else 0.0)
            recalls.append(len(hits) / len(expected_frags) if expected_frags else 1.0)
            rr = 0.0
            for rank, fid in enumerate(retrieved, start=1):
                if fid in expected_frags:
                    rr = 1.0 / rank
                    break
            rrs.append(rr)

        n = len(gt_retrieval)
        return RetrievalMetrics(
            k=k,
            precision_at_k=round(sum(precisions) / n, 4),
            recall_at_k=round(sum(recalls) / n, 4),
            mrr=round(sum(rrs) / n, 4),
        )


class GroundTruthRequirement(BaseModel):
    expected_id: str
    category: str
    anchor_substring: str
    expected_attributes: Dict[str, str] = Field(default_factory=dict)
    expected_source_substrings: List[str] = Field(default_factory=list)


class GroundTruthCase(BaseModel):
    case_id: str
    category: str
    documents: List[Tuple[str, str]]
    expected_requirements: List[GroundTruthRequirement] = Field(default_factory=list)
    expected_fragment_relations: List[Tuple[str, str, str]] = Field(default_factory=list)
    expected_dependencies: List[Tuple[str, str, str]] = Field(default_factory=list)
    expected_tables: int = 0
    expected_conflicts: int = 0
    expected_duplicates: int = 0


class BenchmarkEvaluationReport(BaseModel):
    dataset_type: str = "manually_annotated"
    cases_evaluated: int = 0
    requirement_precision: float = 0.0
    requirement_recall: float = 0.0
    requirement_f1: float = 0.0
    attribute_precision: float = 0.0
    attribute_recall: float = 0.0
    attribute_f1: float = 0.0
    fragment_relationship_accuracy: float = 0.0
    fragment_association_precision: float = 0.0
    fragment_association_recall: float = 0.0
    reconstruction_accuracy: float = 0.0
    false_association_rate: float = 0.0
    table_extraction_accuracy: float = 0.0
    cross_section_reconstruction_accuracy: float = 0.0
    cross_document_reconstruction_accuracy: float = 0.0
    provenance_completeness: float = 0.0
    conflict_identification_accuracy: float = 0.0
    by_category: Dict[str, Dict[str, float]] = Field(default_factory=dict)
    case_details: List[Dict[str, Any]] = Field(default_factory=list)


class ExtractionBenchmarkEvaluator:
    """Evaluates end-to-end extraction, association, reconstruction, table, and conflict accuracy against ground truth."""

    @staticmethod
    def _prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
        p = round(tp / (tp + fp), 4) if (tp + fp) else (1.0 if fn == 0 else 0.0)
        r = round(tp / (tp + fn), 4) if (tp + fn) else 1.0
        f1 = round(2 * p * r / (p + r), 4) if (p + r) > 0 else 0.0
        return p, r, f1

    @staticmethod
    def _get_attr_value(req: ControlRequirement, key: str) -> str:
        if key == "modality":
            return req.modality.value
        val = getattr(req, key, None)
        return str(val).strip() if val is not None else ""

    def evaluate_cases(
        self,
        cases: List[Tuple[GroundTruthCase, ExtractionResult]],
        dataset_type: str = "manually_annotated",
    ) -> BenchmarkEvaluationReport:
        req_tp = req_fp = req_fn = 0
        attr_tp = attr_fp = attr_fn = 0
        assoc_tp = assoc_fp = assoc_fn = 0
        rel_correct = rel_total = 0
        recon_correct = recon_total = 0
        tbl_correct = tbl_total = 0
        xsec_correct = xsec_total = 0
        xdoc_correct = xdoc_total = 0
        conf_correct = conf_total = 0
        prov_scores: List[float] = []

        cat_acc: Dict[str, Dict[str, int]] = {}
        case_details: List[Dict[str, Any]] = []

        for gt_case, res in cases:
            matched_reqs: Set[str] = set()
            c_req_tp = c_req_fn = 0
            c_recon_ok = c_recon_n = 0

            for gt_req in gt_case.expected_requirements:
                cat = gt_req.category
                cat_acc.setdefault(cat, {"tp": 0, "fp": 0, "fn": 0, "recon_ok": 0, "recon_n": 0})
                cand = next(
                    (
                        r
                        for r in res.requirements
                        if r.requirement_id not in matched_reqs
                        and gt_req.anchor_substring.lower() in r.requirement_text.lower()
                    ),
                    None,
                )
                if cand is None:
                    req_fn += 1
                    c_req_fn += 1
                    cat_acc[cat]["fn"] += 1
                    attr_fn += len(gt_req.expected_attributes)
                    assoc_fn += len(gt_req.expected_source_substrings)
                    recon_total += 1
                    c_recon_n += 1
                    cat_acc[cat]["recon_n"] += 1
                    if cat == "multi_section":
                        xsec_total += 1
                    elif cat == "cross_document":
                        xdoc_total += 1
                    continue

                matched_reqs.add(cand.requirement_id)
                req_tp += 1
                c_req_tp += 1
                cat_acc[cat]["tp"] += 1

                # Attribute extraction P/R/F1
                all_attrs_ok = True
                for ak, expected_val in gt_req.expected_attributes.items():
                    actual_val = self._get_attr_value(cand, ak).lower()
                    if actual_val and expected_val.lower() in actual_val:
                        attr_tp += 1
                    else:
                        attr_fn += 1
                        all_attrs_ok = False
                        if actual_val:
                            attr_fp += 1

                # Source fragment association P/R
                src_texts = [s.text.lower() for s in cand.source_fragments]
                matched_srcs = 0
                for exp_sub in gt_req.expected_source_substrings:
                    if any(exp_sub.lower() in st for st in src_texts):
                        assoc_tp += 1
                        matched_srcs += 1
                    else:
                        assoc_fn += 1
                for st in src_texts:
                    if not any(exp_sub.lower() in st for exp_sub in gt_req.expected_source_substrings):
                        assoc_fp += 1

                sources_ok = matched_srcs == len(gt_req.expected_source_substrings)
                recon_ok = all_attrs_ok and sources_ok
                recon_total += 1
                c_recon_n += 1
                cat_acc[cat]["recon_n"] += 1
                if recon_ok:
                    recon_correct += 1
                    c_recon_ok += 1
                    cat_acc[cat]["recon_ok"] += 1

                if cat == "multi_section":
                    xsec_total += 1
                    if recon_ok:
                        xsec_correct += 1
                elif cat == "cross_document":
                    xdoc_total += 1
                    if recon_ok:
                        xdoc_correct += 1

                # Provenance completeness per matched requirement
                has_prov = bool(cand.source_fragments) and all(
                    bool(s.fragment_id and s.document_name and s.text) for s in cand.source_fragments
                )
                prov_scores.append(1.0 if has_prov else 0.0)

            extra_reqs = len(res.requirements) - len(matched_reqs)
            if extra_reqs > 0:
                req_fp += extra_reqs
                cat_acc.setdefault(gt_case.category, {"tp": 0, "fp": 0, "fn": 0, "recon_ok": 0, "recon_n": 0})
                cat_acc[gt_case.category]["fp"] += extra_reqs

            # Fragment relationships accuracy
            for s_sub, t_sub, rel_str in gt_case.expected_fragment_relations:
                rel_total += 1
                if any(
                    fr.relationship_type.value == rel_str
                    and fr.source_reference
                    and fr.target_reference
                    and s_sub.lower() in fr.source_reference.text.lower()
                    and t_sub.lower() in fr.target_reference.text.lower()
                    for fr in res.fragment_relationships
                ):
                    rel_correct += 1

            # Table extraction accuracy
            if gt_case.expected_tables > 0:
                tbl_total += 1
                if len(res.tables) >= gt_case.expected_tables and all(len(t.rows) > 0 for t in res.tables):
                    tbl_correct += 1

            # Conflict identification accuracy
            if gt_case.expected_conflicts > 0:
                conf_total += 1
                actual_conflicts = sum(
                    1 for d in res.dependencies if d.relationship_type == DependencyRelationType.CONFLICTS_WITH
                )
                if actual_conflicts >= gt_case.expected_conflicts:
                    conf_correct += 1

            case_details.append(
                {
                    "case_id": gt_case.case_id,
                    "category": gt_case.category,
                    "req_tp": c_req_tp,
                    "req_fn": c_req_fn,
                    "extra_reqs": max(extra_reqs, 0),
                    "recon_ok": c_recon_ok,
                    "recon_total": c_recon_n,
                }
            )

        req_p, req_r, req_f1 = self._prf(req_tp, req_fp, req_fn)
        attr_p, attr_r, attr_f1 = self._prf(attr_tp, attr_fp, attr_fn)
        assoc_p, assoc_r, _ = self._prf(assoc_tp, assoc_fp, assoc_fn)
        false_assoc_rate = round(assoc_fp / (assoc_tp + assoc_fp), 4) if (assoc_tp + assoc_fp) else 0.0

        by_cat: Dict[str, Dict[str, float]] = {}
        for cat, counts in cat_acc.items():
            cp, cr, cf1 = self._prf(counts["tp"], counts["fp"], counts["fn"])
            by_cat[cat] = {
                "precision": cp,
                "recall": cr,
                "f1": cf1,
                "reconstruction_accuracy": round(counts["recon_ok"] / counts["recon_n"], 4)
                if counts["recon_n"]
                else 1.0,
            }

        return BenchmarkEvaluationReport(
            dataset_type=dataset_type,
            cases_evaluated=len(cases),
            requirement_precision=req_p,
            requirement_recall=req_r,
            requirement_f1=req_f1,
            attribute_precision=attr_p,
            attribute_recall=attr_r,
            attribute_f1=attr_f1,
            fragment_relationship_accuracy=round(rel_correct / rel_total, 4) if rel_total else 1.0,
            fragment_association_precision=assoc_p,
            fragment_association_recall=assoc_r,
            reconstruction_accuracy=round(recon_correct / recon_total, 4) if recon_total else 1.0,
            false_association_rate=false_assoc_rate,
            table_extraction_accuracy=round(tbl_correct / tbl_total, 4) if tbl_total else 1.0,
            cross_section_reconstruction_accuracy=round(xsec_correct / xsec_total, 4) if xsec_total else 1.0,
            cross_document_reconstruction_accuracy=round(xdoc_correct / xdoc_total, 4) if xdoc_total else 1.0,
            provenance_completeness=round(sum(prov_scores) / len(prov_scores), 4) if prov_scores else 1.0,
            conflict_identification_accuracy=round(conf_correct / conf_total, 4) if conf_total else 1.0,
            by_category=by_cat,
            case_details=case_details,
        )
