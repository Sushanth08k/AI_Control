from __future__ import annotations

import json
import re
from pathlib import Path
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
    expected_text: Optional[str] = None
    anchor_substring: str = ""
    expected_attributes: Dict[str, str] = Field(default_factory=dict)
    expected_source_substrings: List[str] = Field(default_factory=list)
    expected_provenance: List[Dict[str, Any]] = Field(default_factory=list)
    expected_review_required: Optional[bool] = None


class GroundTruthCase(BaseModel):
    case_id: str
    category: str
    split: str = "test"
    documents: List[Tuple[str, str]] = Field(default_factory=list)
    document_paths: List[str] = Field(default_factory=list)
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
    exact_reconstruction_accuracy: float = 0.0
    false_association_rate: float = 0.0
    false_merge_rate: float = 0.0
    false_split_rate: float = 0.0
    table_extraction_accuracy: float = 0.0
    cross_section_reconstruction_accuracy: float = 0.0
    cross_document_reconstruction_accuracy: float = 0.0
    provenance_completeness: float = 0.0
    provenance_accuracy: float = 0.0
    conflict_identification_accuracy: float = 0.0
    duplicate_identification_accuracy: float = 0.0
    dependency_identification_accuracy: float = 0.0
    review_detection_precision: float = 0.0
    review_detection_recall: float = 0.0
    by_category: Dict[str, Dict[str, float]] = Field(default_factory=dict)
    by_split: Dict[str, Dict[str, float]] = Field(default_factory=dict)
    case_details: List[Dict[str, Any]] = Field(default_factory=list)


class ExtractionBenchmarkEvaluator:
    """Evaluates end-to-end extraction, association, reconstruction, provenance, and conflict accuracy against ground truth."""

    @staticmethod
    def _prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
        p = round(tp / (tp + fp), 4) if (tp + fp) else (1.0 if fn == 0 else 0.0)
        r = round(tp / (tp + fn), 4) if (tp + fn) else 1.0
        f1 = round(2 * p * r / (p + r), 4) if (p + r) > 0 else 0.0
        return p, r, f1

    @staticmethod
    def _norm_text(s: str) -> str:
        s = s.lower().replace(" - ", "-")
        s = re.sub(r"\s+", " ", s).strip().strip(".,;:")
        return s

    @classmethod
    def _norm_tokens(cls, s: str) -> Set[str]:
        stop = {"the", "a", "an", "of", "to", "in", "for", "on", "by", "be", "is", "are"}
        return {t for t in re.findall(r"[a-z0-9\-]+", cls._norm_text(s)) if t not in stop}

    @classmethod
    def _token_jaccard(cls, a: str, b: str) -> float:
        ta, tb = cls._norm_tokens(a), cls._norm_tokens(b)
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / len(ta | tb)

    @classmethod
    def _attr_match(cls, actual: str, expected: str) -> bool:
        na, ne = cls._norm_text(actual), cls._norm_text(expected)
        if not ne:
            return not na
        if not na:
            return False
        if na == ne:
            return True
        ta, te = cls._norm_tokens(na), cls._norm_tokens(ne)
        if te and te <= ta and len(te) / max(len(ta), 1) >= 0.5:
            return True
        return ne in na and len(ne) >= 3

    @classmethod
    def _frag_match(cls, actual_text: str, expected_text: str) -> bool:
        na, ne = cls._norm_text(actual_text), cls._norm_text(expected_text)
        if not na or not ne:
            return False
        if na == ne or (len(ne) >= 12 and ne in na):
            return True
        return cls._token_jaccard(na, ne) >= 0.70

    @staticmethod
    def _get_attr_value(req: ControlRequirement, key: str) -> str:
        if key == "modality":
            return req.modality.value
        val = getattr(req, key, None)
        return str(val).strip() if val is not None else ""

    @classmethod
    def _match_requirement(
        cls,
        gt_req: GroundTruthRequirement,
        candidates: List[ControlRequirement],
        already_matched: Set[str],
    ) -> Optional[ControlRequirement]:
        best_cand: Optional[ControlRequirement] = None
        best_score = 0.0
        gt_text_ref = gt_req.expected_text or gt_req.anchor_substring
        for r in candidates:
            if r.requirement_id in already_matched:
                continue
            r_text = r.original_requirement_text or r.requirement_text
            full_text = r.requirement_text
            score = 0.0
            if gt_req.anchor_substring and gt_req.anchor_substring.lower() in full_text.lower():
                score += 0.55
            if gt_text_ref:
                score += 0.45 * max(
                    cls._token_jaccard(r_text, gt_text_ref),
                    cls._token_jaccard(full_text, gt_text_ref),
                )
            # Boost for matching expected attributes
            if gt_req.expected_attributes:
                attr_hits = sum(
                    1
                    for ak, ev in gt_req.expected_attributes.items()
                    if cls._attr_match(cls._get_attr_value(r, ak), ev)
                )
                score += 0.30 * (attr_hits / len(gt_req.expected_attributes))
            if score >= 0.40 and score > best_score:
                best_score = score
                best_cand = r
        return best_cand

    @classmethod
    def _check_provenance(
        cls,
        cand: ControlRequirement,
        gt_req: GroundTruthRequirement,
    ) -> Tuple[bool, bool]:
        """Returns (completeness_ok, provenance_accuracy_ok)."""
        completeness_ok = bool(cand.source_fragments) and all(
            bool(s.fragment_id and s.document_name and s.text) for s in cand.source_fragments
        )
        if not completeness_ok:
            return False, False
        if not gt_req.expected_provenance:
            # Verify table cells have exact row & col coordinates when sourced from a table
            for refs in cand.attribute_provenance.values():
                for ref in refs:
                    if ref.table_id and (ref.row_index is None or ref.col_index is None):
                        return True, False
            return True, True

        for exp_p in gt_req.expected_provenance:
            attr_name = exp_p.get("attribute")
            pool = cand.attribute_provenance.get(attr_name, []) if attr_name else cand.source_fragments
            matched = False
            for ref in pool:
                if exp_p.get("document_name") and ref.document_name != exp_p["document_name"]:
                    continue
                if exp_p.get("section") is not None and ref.section != exp_p["section"]:
                    continue
                if exp_p.get("table_id") is not None and ref.table_id != exp_p["table_id"]:
                    continue
                if exp_p.get("row_index") is not None and ref.row_index != exp_p["row_index"]:
                    continue
                if exp_p.get("col_index") is not None and ref.col_index != exp_p["col_index"]:
                    continue
                if exp_p.get("column_header") is not None and (ref.column_header or "").lower() != exp_p["column_header"].lower():
                    continue
                if exp_p.get("page") is not None and ref.page != exp_p["page"]:
                    continue
                matched = True
                break
            if not matched:
                return True, False
        return True, True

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
        dup_correct = dup_total = 0
        dep_correct = dep_total = 0
        false_merges = total_pred_reqs = 0
        false_splits = multi_frag_gt_total = 0
        rev_tp = rev_fp = rev_fn = 0
        prov_complete_scores: List[float] = []
        prov_acc_scores: List[float] = []

        cat_acc: Dict[str, Dict[str, int]] = {}
        split_acc: Dict[str, Dict[str, int]] = {}
        case_details: List[Dict[str, Any]] = []

        for gt_case, res in cases:
            matched_reqs: Set[str] = set()
            c_req_tp = c_req_fn = 0
            c_recon_ok = c_recon_n = 0
            sp = gt_case.split
            split_acc.setdefault(sp, {"tp": 0, "fp": 0, "fn": 0, "recon_ok": 0, "recon_n": 0})
            total_pred_reqs += len(res.requirements)

            # Map predicted requirements to GT requirements for false-merge / false-split tracking
            pred_to_gt_hits: Dict[str, Set[str]] = {r.requirement_id: set() for r in res.requirements}
            gt_to_pred_hits: Dict[str, Set[str]] = {g.expected_id: set() for g in gt_case.expected_requirements}
            for g in gt_case.expected_requirements:
                for r in res.requirements:
                    src_texts = [s.text for s in r.source_fragments]
                    for exp_src in g.expected_source_substrings:
                        if any(self._frag_match(st, exp_src) for st in src_texts):
                            pred_to_gt_hits[r.requirement_id].add(g.expected_id)
                            gt_to_pred_hits[g.expected_id].add(r.requirement_id)

            for r_id, gt_hits in pred_to_gt_hits.items():
                if len(gt_hits) > 1:
                    false_merges += 1
            for g in gt_case.expected_requirements:
                if len(g.expected_source_substrings) >= 2:
                    multi_frag_gt_total += 1
                    if len(gt_to_pred_hits.get(g.expected_id, set())) > 1:
                        false_splits += 1

            for gt_req in gt_case.expected_requirements:
                cat = gt_req.category
                cat_acc.setdefault(cat, {"tp": 0, "fp": 0, "fn": 0, "recon_ok": 0, "recon_n": 0})
                cand = self._match_requirement(gt_req, res.requirements, matched_reqs)
                if cand is None:
                    req_fn += 1
                    c_req_fn += 1
                    cat_acc[cat]["fn"] += 1
                    split_acc[sp]["fn"] += 1
                    attr_fn += len(gt_req.expected_attributes)
                    assoc_fn += len(gt_req.expected_source_substrings)
                    recon_total += 1
                    c_recon_n += 1
                    cat_acc[cat]["recon_n"] += 1
                    split_acc[sp]["recon_n"] += 1
                    if gt_req.expected_review_required is True:
                        rev_fn += 1
                    if cat == "multi_section":
                        xsec_total += 1
                    elif cat == "cross_document":
                        xdoc_total += 1
                    continue

                matched_reqs.add(cand.requirement_id)
                req_tp += 1
                c_req_tp += 1
                cat_acc[cat]["tp"] += 1
                split_acc[sp]["tp"] += 1

                # Review detection P/R
                if gt_req.expected_review_required is not None:
                    if cand.review_required and gt_req.expected_review_required:
                        rev_tp += 1
                    elif cand.review_required and not gt_req.expected_review_required:
                        rev_fp += 1
                    elif not cand.review_required and gt_req.expected_review_required:
                        rev_fn += 1

                # Normalized Attribute extraction P/R/F1
                all_attrs_ok = True
                for ak, expected_val in gt_req.expected_attributes.items():
                    actual_val = self._get_attr_value(cand, ak)
                    if self._attr_match(actual_val, expected_val):
                        attr_tp += 1
                    else:
                        attr_fn += 1
                        all_attrs_ok = False
                        if actual_val:
                            attr_fp += 1

                # Normalized Source fragment association P/R
                src_texts = [s.text for s in cand.source_fragments]
                matched_srcs = 0
                for exp_sub in gt_req.expected_source_substrings:
                    if any(self._frag_match(st, exp_sub) for st in src_texts):
                        assoc_tp += 1
                        matched_srcs += 1
                    else:
                        assoc_fn += 1
                for st in src_texts:
                    if not any(self._frag_match(st, exp_sub) for exp_sub in gt_req.expected_source_substrings):
                        assoc_fp += 1

                sources_ok = matched_srcs == len(gt_req.expected_source_substrings) and len(src_texts) == len(gt_req.expected_source_substrings)
                recon_ok = all_attrs_ok and sources_ok
                recon_total += 1
                c_recon_n += 1
                cat_acc[cat]["recon_n"] += 1
                split_acc[sp]["recon_n"] += 1
                if recon_ok:
                    recon_correct += 1
                    c_recon_ok += 1
                    cat_acc[cat]["recon_ok"] += 1
                    split_acc[sp]["recon_ok"] += 1

                if cat == "multi_section":
                    xsec_total += 1
                    if recon_ok:
                        xsec_correct += 1
                elif cat == "cross_document":
                    xdoc_total += 1
                    if recon_ok:
                        xdoc_correct += 1

                # Provenance completeness & accuracy
                prov_comp, prov_acc = self._check_provenance(cand, gt_req)
                prov_complete_scores.append(1.0 if prov_comp else 0.0)
                prov_acc_scores.append(1.0 if prov_acc else 0.0)

            extra_reqs = len(res.requirements) - len(matched_reqs)
            if extra_reqs > 0:
                req_fp += extra_reqs
                cat_acc.setdefault(gt_case.category, {"tp": 0, "fp": 0, "fn": 0, "recon_ok": 0, "recon_n": 0})
                cat_acc[gt_case.category]["fp"] += extra_reqs
                split_acc[sp]["fp"] += extra_reqs

            # Fragment relationships accuracy
            for s_sub, t_sub, rel_str in gt_case.expected_fragment_relations:
                rel_total += 1
                if any(
                    fr.relationship_type.value == rel_str
                    and fr.source_reference
                    and fr.target_reference
                    and self._frag_match(fr.source_reference.text, s_sub)
                    and self._frag_match(fr.target_reference.text, t_sub)
                    for fr in res.fragment_relationships
                ):
                    rel_correct += 1

            # Table extraction accuracy
            if gt_case.expected_tables > 0:
                tbl_total += 1
                if len(res.tables) >= gt_case.expected_tables and all(len(t.rows) > 0 for t in res.tables):
                    tbl_correct += 1

            # Conflict identification accuracy (check both positives and explicit negatives)
            actual_conflicts = sum(
                1 for d in res.dependencies if d.relationship_type == DependencyRelationType.CONFLICTS_WITH
            )
            if gt_case.expected_conflicts > 0:
                conf_total += 1
                if actual_conflicts == gt_case.expected_conflicts:
                    conf_correct += 1
            elif gt_case.category in ("conflicting", "duplicate", "independent"):
                conf_total += 1
                if actual_conflicts == 0:
                    conf_correct += 1

            # Duplicate identification accuracy
            actual_dups = sum(
                1 for d in res.dependencies if d.relationship_type == DependencyRelationType.DUPLICATES
            )
            if gt_case.expected_duplicates > 0:
                dup_total += 1
                if actual_dups == gt_case.expected_duplicates:
                    dup_correct += 1
            elif gt_case.category in ("conflicting", "duplicate", "independent"):
                dup_total += 1
                if actual_dups == 0:
                    dup_correct += 1

            # Expected requirement dependency edges
            if gt_case.expected_dependencies:
                req_text_by_id = {r.requirement_id: r.requirement_text for r in res.requirements}
                for src_sub, tgt_sub, rel_type in gt_case.expected_dependencies:
                    dep_total += 1
                    if any(
                        d.relationship_type.value == rel_type
                        and src_sub.lower() in req_text_by_id.get(d.source_requirement_id, "").lower()
                        and tgt_sub.lower() in req_text_by_id.get(d.target_requirement_id, "").lower()
                        for d in res.dependencies
                    ):
                        dep_correct += 1

            case_details.append(
                {
                    "case_id": gt_case.case_id,
                    "split": gt_case.split,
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
        rev_p, rev_r, _ = self._prf(rev_tp, rev_fp, rev_fn)
        false_assoc_rate = round(assoc_fp / (assoc_tp + assoc_fp), 4) if (assoc_tp + assoc_fp) else 0.0
        false_merge_rate = round(false_merges / total_pred_reqs, 4) if total_pred_reqs else 0.0
        false_split_rate = round(false_splits / multi_frag_gt_total, 4) if multi_frag_gt_total else 0.0
        exact_recon = round(recon_correct / recon_total, 4) if recon_total else 1.0

        def _summarize(acc: Dict[str, Dict[str, int]]) -> Dict[str, Dict[str, float]]:
            out: Dict[str, Dict[str, float]] = {}
            for k, counts in acc.items():
                cp, cr, cf1 = self._prf(counts["tp"], counts["fp"], counts["fn"])
                out[k] = {
                    "precision": cp,
                    "recall": cr,
                    "f1": cf1,
                    "reconstruction_accuracy": round(counts["recon_ok"] / counts["recon_n"], 4)
                    if counts["recon_n"]
                    else 1.0,
                }
            return out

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
            reconstruction_accuracy=exact_recon,
            exact_reconstruction_accuracy=exact_recon,
            false_association_rate=false_assoc_rate,
            false_merge_rate=false_merge_rate,
            false_split_rate=false_split_rate,
            table_extraction_accuracy=round(tbl_correct / tbl_total, 4) if tbl_total else 1.0,
            cross_section_reconstruction_accuracy=round(xsec_correct / xsec_total, 4) if xsec_total else 1.0,
            cross_document_reconstruction_accuracy=round(xdoc_correct / xdoc_total, 4) if xdoc_total else 1.0,
            provenance_completeness=round(sum(prov_complete_scores) / len(prov_complete_scores), 4) if prov_complete_scores else 1.0,
            provenance_accuracy=round(sum(prov_acc_scores) / len(prov_acc_scores), 4) if prov_acc_scores else 1.0,
            conflict_identification_accuracy=round(conf_correct / conf_total, 4) if conf_total else 1.0,
            duplicate_identification_accuracy=round(dup_correct / dup_total, 4) if dup_total else 1.0,
            dependency_identification_accuracy=round(dep_correct / dep_total, 4) if dep_total else 1.0,
            review_detection_precision=rev_p,
            review_detection_recall=rev_r,
            by_category=_summarize(cat_acc),
            by_split=_summarize(split_acc),
            case_details=case_details,
        )


def load_external_evaluation_dataset(
    manifest_path: str | Path,
    split: Optional[str] = None,
) -> Tuple[str, List[GroundTruthCase]]:
    """
    Load an independently annotated external evaluation dataset from a JSON manifest.
    Supports PDF, DOCX, TXT, and Markdown files (single or multi-document batches).
    """
    m_path = Path(manifest_path)
    payload = json.loads(m_path.read_text(encoding="utf-8"))
    dataset_type = payload.get("dataset_type", "external_annotated")
    base_dir = m_path.parent

    cases: List[GroundTruthCase] = []
    for raw_case in payload.get("cases", []):
        c = GroundTruthCase(**raw_case)
        if split is not None and c.split != split:
            continue
        resolved_paths: List[str] = []
        for rel_p in c.document_paths:
            full_p = (base_dir / rel_p).resolve()
            if not full_p.exists():
                raise FileNotFoundError(f"Evaluation document not found: {full_p}")
            resolved_paths.append(str(full_p))
        c.document_paths = resolved_paths
        cases.append(c)
    return dataset_type, cases


def run_external_evaluation(
    manifest_path: str | Path,
    split: Optional[str] = None,
) -> BenchmarkEvaluationReport:
    """Execute the end-to-end ControlExtractionPipeline against an external annotated dataset manifest."""
    from .pipeline import ControlExtractionPipeline

    dataset_type, cases = load_external_evaluation_dataset(manifest_path, split=split)
    pipeline = ControlExtractionPipeline()
    evaluated: List[Tuple[GroundTruthCase, ExtractionResult]] = []

    for gt_case in cases:
        if gt_case.document_paths:
            res = pipeline.run_files(gt_case.document_paths)
        elif gt_case.documents:
            batch = [(txt.encode("utf-8"), fname) for fname, txt in gt_case.documents]
            res = pipeline.run_bytes_batch(batch)
        else:
            raise ValueError(f"Case '{gt_case.case_id}' has neither document_paths nor documents.")
        evaluated.append((gt_case, res))

    return ExtractionBenchmarkEvaluator().evaluate_cases(
        evaluated,
        dataset_type=dataset_type,
    )
