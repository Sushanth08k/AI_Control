from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import networkx as nx

from .models import (
    ControlRequirement,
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
