from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .models import (
    AssociationDecisionCategory,
    AttributeType,
    BlockType,
    FragmentRelationship,
    FragmentRelationType,
    RequirementFragment,
    SourceFragmentRef,
)
from .taxonomy import EmbeddingProvider

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "for", "on", "with", "by",
    "must", "shall", "should", "may", "not", "be", "is", "are", "was", "were", "these", "this",
    "that", "such", "from", "as", "at", "it", "its", "their", "they", "have", "has",
}


def _content_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[a-zA-Z]{3,}", text.lower())
    norm: set[str] = set()
    for t in tokens:
        if t in STOPWORDS:
            continue
        if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
            norm.add(t[:-1])
        else:
            norm.add(t)
    return norm


def _to_source_ref(frag: RequirementFragment, attr: Optional[str] = None) -> SourceFragmentRef:
    return SourceFragmentRef(
        fragment_id=frag.fragment_id,
        text=frag.text,
        page=frag.page,
        section=frag.section_number or frag.section_id,
        section_title=frag.section_title,
        section_hierarchy=list(frag.section_hierarchy),
        document_id=frag.document_id,
        document_name=frag.document_name,
        block_id=frag.block_id,
        table_id=frag.table_id,
        row_index=frag.row_index,
        col_index=frag.col_index,
        attribute=attr or frag.primary_attribute.value,
    )


@dataclass
class AssociationCandidate:
    anchor_id: str
    fragment_id: str
    score: float
    reasons: List[str]
    relationship_type: FragmentRelationType = FragmentRelationType.SUPPORTS
    decision_category: AssociationDecisionCategory = AssociationDecisionCategory.CONTEXTUALLY_SUPPORTED
    contradictory_signals: List[str] = field(default_factory=list)
    review_required: bool = False


class CrossContextAssociator:
    """
    Stage D: Evaluates fragment-level relationships and associates supporting,
    qualifying, continuing, and exception fragments with anchor obligations using
    multi-dimensional compatibility guards.
    """

    def __init__(
        self,
        min_score: float = 0.38,
        embedding_provider: Optional[EmbeddingProvider] = None,
    ) -> None:
        self.min_score = min_score
        self.embedding_provider = embedding_provider
        self.last_relationships: List[FragmentRelationship] = []
        self.promoted_table_anchors: List[RequirementFragment] = []
        self.consolidated_anchor_ids: set[str] = set()

    def associate(
        self,
        fragments: List[RequirementFragment],
        graph: nx.DiGraph,
    ) -> Tuple[Dict[str, List[AssociationCandidate]], List[RequirementFragment]]:
        associations, unresolved, relationships, promoted = self.associate_detailed(fragments, graph)
        self.last_relationships = relationships
        self.promoted_table_anchors = promoted
        return associations, unresolved

    def associate_detailed(
        self,
        fragments: List[RequirementFragment],
        graph: nx.DiGraph,
    ) -> Tuple[
        Dict[str, List[AssociationCandidate]],
        List[RequirementFragment],
        List[FragmentRelationship],
        List[RequirementFragment],
    ]:
        raw_anchors = [f for f in fragments if f.is_anchor]
        raw_non_anchors = [f for f in fragments if not f.is_anchor]

        # Pass 1: Consolidate pure role-responsibility anchors (no frequency/deadline/retention)
        # into complementary modal anchors missing an actor on the same object/scope.
        consolidated_role_map: Dict[str, Tuple[RequirementFragment, List[str], AssociationDecisionCategory]] = {}
        uncertain_role_rels: List[FragmentRelationship] = []
        self.consolidated_anchor_ids = set()

        # Pre-check table-referencing role anchors (e.g. "The Compliance Officer is responsible for ... Table 1 ...")
        table_ref_role_anchors: Dict[str, RequirementFragment] = {}
        table_rows_all = [f for f in raw_non_anchors if f.block_type == BlockType.TABLE_ROW]
        for role_cand in raw_anchors:
            if not role_cand.attributes.get("actor"):
                continue
            m_tbl = re.search(r"\btable\s+(\d+)\b", role_cand.text, re.IGNORECASE)
            if m_tbl and table_rows_all:
                target_tbl_id = f"tbl-{m_tbl.group(1)}"
                matching_rows = [r for r in table_rows_all if r.table_id == target_tbl_id]
                if not matching_rows:
                    matching_rows = table_rows_all
                if matching_rows and self._is_pure_role_assignment_anchor(role_cand):
                    self.consolidated_anchor_ids.add(role_cand.fragment_id)
                    table_ref_role_anchors[target_tbl_id] = role_cand

        for role_cand in raw_anchors:
            if role_cand.fragment_id in self.consolidated_anchor_ids:
                continue
            if not self._is_pure_role_assignment_anchor(role_cand):
                continue
            rc_obj_tokens = _content_tokens(
                role_cand.attributes.get("object") or role_cand.attributes.get("scope") or ""
            )
            if not rc_obj_tokens:
                continue
            best_target: Optional[RequirementFragment] = None
            best_overlap = 0.0
            best_cat = AssociationDecisionCategory.CONTEXTUALLY_SUPPORTED
            for tgt in raw_anchors:
                if tgt.fragment_id == role_cand.fragment_id:
                    continue
                if tgt.attributes.get("actor"):
                    continue
                if not any(
                    tgt.attributes.get(k)
                    for k in ("frequency", "deadline", "retention_period", "approval_requirement", "evidence_requirement")
                ):
                    continue
                tgt_obj_tokens = _content_tokens(
                    tgt.attributes.get("object") or tgt.attributes.get("scope") or tgt.text
                )
                shared = rc_obj_tokens & tgt_obj_tokens
                overlap = len(shared) / max(min(len(rc_obj_tokens), len(tgt_obj_tokens)), 1)
                if len(shared) >= 2 and overlap >= 0.5:
                    compat_cat, compat_reason = self._evaluate_role_action_compatibility(role_cand, tgt)
                    if compat_cat == AssociationDecisionCategory.INSUFFICIENT_EVIDENCE:
                        uncertain_role_rels.append(
                            FragmentRelationship(
                                source_fragment_id=role_cand.fragment_id,
                                target_fragment_id=tgt.fragment_id,
                                relationship_type=FragmentRelationType.SUPPORTS,
                                decision_category=AssociationDecisionCategory.INSUFFICIENT_EVIDENCE,
                                supporting_signals=[f"shared object/scope ({', '.join(sorted(shared)[:4])})"],
                                contradictory_signals=[compat_reason],
                                confidence=round(min(0.45 * overlap, 0.49), 3),
                                source_document_id=role_cand.document_id,
                                target_document_id=tgt.document_id,
                                source_reference=_to_source_ref(role_cand),
                                target_reference=_to_source_ref(tgt),
                                review_required=True,
                                resolved=False,
                                explanation=(
                                    f"Uncertain cross-context role link {role_cand.fragment_id} -> {tgt.fragment_id}: "
                                    f"{compat_reason}; preserved for human review without assigning actor."
                                ),
                            )
                        )
                        continue
                    if overlap > best_overlap:
                        best_overlap = overlap
                        best_target = tgt
                        best_cat = compat_cat
            if best_target is not None:
                self.consolidated_anchor_ids.add(role_cand.fragment_id)
                consolidated_role_map[role_cand.fragment_id] = (
                    best_target,
                    [
                        "complementary actor role assignment",
                        f"shared object/scope ({', '.join(sorted(rc_obj_tokens & _content_tokens(best_target.attributes.get('object') or best_target.attributes.get('scope') or best_target.text))[:4])})",
                    ],
                    best_cat,
                )

        anchors = [f for f in raw_anchors if f.fragment_id not in self.consolidated_anchor_ids]
        non_anchors = list(raw_non_anchors)

        associations: Dict[str, List[AssociationCandidate]] = {a.fragment_id: [] for a in anchors}
        relationships: List[FragmentRelationship] = list(uncertain_role_rels)
        unresolved: List[RequirementFragment] = []
        promoted_table_anchors: List[RequirementFragment] = []

        for role_id, (tgt_anchor, role_reasons, role_cat) in consolidated_role_map.items():
            role_frag = next(f for f in raw_anchors if f.fragment_id == role_id)
            associations[tgt_anchor.fragment_id].append(
                AssociationCandidate(
                    anchor_id=tgt_anchor.fragment_id,
                    fragment_id=role_frag.fragment_id,
                    score=0.85,
                    reasons=role_reasons,
                    relationship_type=FragmentRelationType.SUPPORTS,
                    decision_category=role_cat,
                )
            )
            relationships.append(
                FragmentRelationship(
                    source_fragment_id=role_frag.fragment_id,
                    target_fragment_id=tgt_anchor.fragment_id,
                    relationship_type=FragmentRelationType.SUPPORTS,
                    decision_category=role_cat,
                    supporting_signals=role_reasons,
                    confidence=0.85,
                    source_document_id=role_frag.document_id,
                    target_document_id=tgt_anchor.document_id,
                    source_reference=_to_source_ref(role_frag),
                    target_reference=_to_source_ref(tgt_anchor),
                    review_required=False,
                    resolved=True,
                    explanation=f"{role_frag.fragment_id} supplies responsible actor '{role_frag.attributes.get('actor')}' for {tgt_anchor.fragment_id}.",
                )
            )

        if not anchors:
            # Promote self-contained structured table rows even when no prose anchors exist (Test B)
            for frag in non_anchors:
                if self._is_self_contained_table_row(frag):
                    promoted_table_anchors.append(frag)
                else:
                    unresolved.append(frag)
            return associations, unresolved, relationships, promoted_table_anchors

        if not non_anchors:
            return associations, unresolved, relationships, promoted_table_anchors

        # Compute TF-IDF similarity matrix between all fragments
        texts = [f.text for f in fragments]
        frag_idx_map = {f.fragment_id: i for i, f in enumerate(fragments)}
        try:
            vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
            tfidf = vec.fit_transform(texts)
            sim_matrix = cosine_similarity(tfidf)
        except Exception:
            sim_matrix = None

        for frag in non_anchors:
            if frag.block_type == BlockType.TABLE_ROW and self._is_self_contained_table_row(frag):
                role_for_tbl = table_ref_role_anchors.get(frag.table_id or "") or (
                    next(iter(table_ref_role_anchors.values()), None)
                )
                if role_for_tbl is not None:
                    promoted_table_anchors.append(frag)
                    associations.setdefault(frag.fragment_id, [])
                    associations[frag.fragment_id].append(
                        AssociationCandidate(
                            anchor_id=frag.fragment_id,
                            fragment_id=role_for_tbl.fragment_id,
                            score=0.90,
                            reasons=[f"explicit table reference to {frag.table_id or 'table'}"],
                            relationship_type=FragmentRelationType.REFERS_TO,
                            decision_category=AssociationDecisionCategory.EXPLICITLY_SUPPORTED,
                        )
                    )
                    continue
            best_anchor: Optional[RequirementFragment] = None
            best_score = 0.0
            best_reasons: List[str] = []
            best_contras: List[str] = []
            best_rel_type = FragmentRelationType.SUPPORTS

            frag_tokens = _content_tokens(frag.text)
            frag_obj_tokens = _content_tokens(
                frag.attributes.get("object") or frag.attributes.get("scope") or ""
            )
            f_idx = frag_idx_map[frag.fragment_id]

            for anchor in anchors:
                # Rule: Table row isolation — never merge one table row with another row in the same table
                if (
                    frag.block_type == BlockType.TABLE_ROW
                    and anchor.block_type == BlockType.TABLE_ROW
                    and frag.table_id
                    and frag.table_id == anchor.table_id
                    and frag.document_id == anchor.document_id
                ):
                    continue

                score = 0.0
                reasons: List[str] = []
                contras: List[str] = []
                a_idx = frag_idx_map[anchor.fragment_id]
                same_doc = frag.document_id == anchor.document_id

                # 1. TF-IDF lexical similarity (capped at 0.30 so similarity alone never forces association)
                lex_sim = 0.0
                if sim_matrix is not None:
                    lex_sim = float(sim_matrix[f_idx, a_idx])
                    if lex_sim > 0.05:
                        score += 0.30 * min(lex_sim * 2.0, 1.0)
                        reasons.append(f"lexical similarity ({lex_sim:.2f})")

                # 2. Optional dense embedding similarity
                if self.embedding_provider is not None:
                    emb_sim = float(self.embedding_provider.similarity(frag.text, anchor.text))
                    if emb_sim > 0.45:
                        score += 0.20 * min(emb_sim, 1.0)
                        reasons.append(f"semantic similarity ({emb_sim:.2f})")

                # 3. Shared content tokens / entities / object-scope overlap
                anchor_tokens = _content_tokens(anchor.text)
                anchor_obj_tokens = _content_tokens(
                    anchor.attributes.get("object") or anchor.attributes.get("scope") or ""
                )
                shared = frag_tokens & anchor_tokens
                shared_obj = frag_obj_tokens & anchor_obj_tokens
                frag_chunks_low = {nc.lower() for nc in frag.noun_chunks}
                anchor_chunks_low = {nc.lower() for nc in anchor.noun_chunks}
                shared_chunks = frag_chunks_low & anchor_chunks_low
                if shared:
                    overlap_ratio = len(shared) / max(len(frag_tokens | anchor_tokens), 1)
                    score += 0.30 * min(overlap_ratio * 3.0, 1.0)
                    reasons.append(f"shared terms: {', '.join(sorted(list(shared))[:4])}")
                if shared_obj:
                    score += 0.20
                    reasons.append(f"compatible object/scope: {', '.join(sorted(list(shared_obj))[:3])}")
                elif shared_chunks:
                    score += 0.20
                    reasons.append(f"shared phrase: {', '.join(sorted(list(shared_chunks))[:2])}")

                # 4. Coreference hint (prefer same-document antecedent)
                coref_matched = False
                if (
                    same_doc
                    and a_idx == f_idx - 1
                    and re.match(r"^(?:this\s+(?:requirement|rule|control)?\s*(?:applies|does\s+not\s+apply)\s+to|applies\s+to\s+)", frag.text.lower())
                ):
                    score += 0.45
                    reasons.append(f"anaphoric scope/condition qualifier for {anchor.fragment_id}")
                    coref_matched = True
                if frag.coref_hints and a_idx < f_idx:
                    anchor_stems = {w[:5] for w in anchor_tokens if len(w) >= 4}
                    for hint in frag.coref_hints:
                        hint_words = _content_tokens(hint)
                        hint_stems = {w[:5] for w in hint_words if len(w) >= 4}
                        if (hint_words & anchor_tokens) or (hint_stems & anchor_stems):
                            bonus = 0.40 if same_doc else 0.30
                            score += bonus
                            reasons.append(f"coreference '{hint}' -> '{anchor.fragment_id}'")
                            coref_matched = True
                            break

                # 5. Same section bonus (0.10 so section membership alone cannot force association)
                if same_doc and frag.section_id and frag.section_id == anchor.section_id:
                    score += 0.10
                    reasons.append(f"same section ({frag.section_number or frag.section_id})")

                # 6. Explicit graph reference (only REFERS_TO)
                explicit_ref = False
                if frag.section_id and anchor.section_id:
                    edge_data = graph.get_edge_data(frag.fragment_id, anchor.section_id)
                    if edge_data and edge_data.get("relation") == "REFERS_TO":
                        score += 0.40
                        reasons.append("explicit section reference")
                        explicit_ref = True

                # 7. Shared accepted taxonomy concepts (supporting signal ONLY, never sole or cross-doc-only reason)
                frag_concepts = {
                    m.taxonomy_concept_id
                    for m in frag.terminology_mappings
                    if m.mapping_status.value == "accepted"
                }
                anchor_concepts = {
                    m.taxonomy_concept_id
                    for m in anchor.terminology_mappings
                    if m.mapping_status.value == "accepted"
                }
                shared_concepts = frag_concepts & anchor_concepts
                has_non_tax_evidence = bool(shared or coref_matched or explicit_ref or shared_obj)
                if shared_concepts and (same_doc or has_non_tax_evidence):
                    score += 0.20 if not same_doc else 0.25
                    reasons.append(f"shared taxonomy concepts: {', '.join(sorted(shared_concepts))}")

                # 8. Proximity bonus & exception-context alignment
                dist = abs(frag.order_index - anchor.order_index)
                if same_doc and dist <= 3:
                    score += 0.05
                adjacent_same_sec_exc = False
                if frag.is_exception and same_doc:
                    if frag.section_id and frag.section_id == anchor.section_id and a_idx == f_idx - 1:
                        score += 0.35
                        reasons.append("adjacent exception qualifying preceding anchor in same section")
                        adjacent_same_sec_exc = True
                    elif len(shared) >= 2:
                        score += 0.20
                        reasons.append("exception shares domain context with anchor")

                # 9. Compatibility checks & contradictory signals
                f_actor = (frag.attributes.get("actor") or "").strip().lower()
                a_actor = (anchor.attributes.get("actor") or "").strip().lower()
                if f_actor and a_actor and f_actor not in a_actor and a_actor not in f_actor:
                    contras.append(f"actor mismatch ('{frag.attributes.get('actor')}' vs '{anchor.attributes.get('actor')}')")
                    score -= 0.25

                f_freq = (frag.attributes.get("frequency") or "").strip().lower()
                a_freq = (anchor.attributes.get("frequency") or "").strip().lower()
                if f_freq and a_freq and f_freq != a_freq and not frag.is_exception:
                    contras.append(f"conflicting frequency ('{frag.attributes.get('frequency')}' vs '{anchor.attributes.get('frequency')}')")
                    score -= 0.15

                # Compatibility guard: conditional/emergency anchor vs normal periodic frequency
                if frag.primary_attribute.value == "frequency" and anchor.attributes.get("condition"):
                    if "normal" not in anchor.text.lower() and "every" in frag.text.lower():
                        contras.append("normal frequency incompatible with conditional anchor")
                        score -= 0.35

                # Rule: Similarity alone must never establish a relationship without structural/compatibility anchor
                has_structural_anchor = bool(
                    coref_matched
                    or explicit_ref
                    or shared_obj
                    or shared_chunks
                    or adjacent_same_sec_exc
                    or len(shared) >= 2
                )
                if not has_structural_anchor:
                    score = min(score, self.min_score - 0.05)

                rel_type = self._classify_fragment_relationship(
                    frag=frag,
                    explicit_ref=explicit_ref,
                    coref_matched=coref_matched,
                    contras=contras,
                )

                if score > best_score:
                    best_score = score
                    best_anchor = anchor
                    best_reasons = reasons
                    best_contras = contras
                    best_rel_type = rel_type

            # For a structured TABLE_ROW without an explicit modal, do not force attachment if it has a
            # conflicting actor or weak match; let it be promoted as its own table-row requirement (Test B).
            is_table_row = frag.block_type == BlockType.TABLE_ROW
            if best_anchor is not None and best_score >= self.min_score:
                if is_table_row and any("actor mismatch" in c for c in best_contras):
                    promoted_table_anchors.append(frag)
                    continue

                review_req = bool(best_contras) or best_score < 0.50
                if best_contras:
                    decision_cat = AssociationDecisionCategory.CONTRADICTORY
                elif any("explicit" in r or "coreference" in r for r in best_reasons):
                    decision_cat = AssociationDecisionCategory.EXPLICITLY_SUPPORTED
                else:
                    decision_cat = AssociationDecisionCategory.CONTEXTUALLY_SUPPORTED

                associations[best_anchor.fragment_id].append(
                    AssociationCandidate(
                        anchor_id=best_anchor.fragment_id,
                        fragment_id=frag.fragment_id,
                        score=round(best_score, 3),
                        reasons=best_reasons,
                        relationship_type=best_rel_type,
                        decision_category=decision_cat,
                        contradictory_signals=best_contras,
                        review_required=review_req,
                    )
                )
                relationships.append(
                    FragmentRelationship(
                        source_fragment_id=frag.fragment_id,
                        target_fragment_id=best_anchor.fragment_id,
                        relationship_type=best_rel_type,
                        decision_category=decision_cat,
                        supporting_signals=best_reasons,
                        contradictory_signals=best_contras,
                        confidence=round(min(max(best_score, 0.0), 1.0), 3),
                        source_document_id=frag.document_id,
                        target_document_id=best_anchor.document_id,
                        source_reference=_to_source_ref(frag),
                        target_reference=_to_source_ref(best_anchor),
                        review_required=review_req,
                        resolved=True,
                        explanation=f"{frag.fragment_id} -[{best_rel_type.value}]-> {best_anchor.fragment_id}: {', '.join(best_reasons)}.",
                    )
                )
            else:
                if is_table_row and self._is_self_contained_table_row(frag):
                    promoted_table_anchors.append(frag)
                else:
                    # If fragment is a footnote/note tied to a table_id, attach to all promoted rows of that table
                    attached_to_table = False
                    if frag.table_id and promoted_table_anchors:
                        for p_row in promoted_table_anchors:
                            if p_row.table_id == frag.table_id:
                                associations.setdefault(p_row.fragment_id, []).append(
                                    AssociationCandidate(
                                        anchor_id=p_row.fragment_id,
                                        fragment_id=frag.fragment_id,
                                        score=0.90,
                                        reasons=[f"table footnote/note for {frag.table_id}"],
                                        relationship_type=FragmentRelationType.EXCEPTION_TO
                                        if (frag.is_exception or frag.primary_attribute == AttributeType.EXCEPTION)
                                        else FragmentRelationType.QUALIFIES,
                                        decision_category=AssociationDecisionCategory.EXPLICITLY_SUPPORTED,
                                    )
                                )
                                attached_to_table = True
                    if attached_to_table:
                        continue
                    unresolved.append(frag)
                    if best_anchor is not None and best_score >= 0.15:
                        relationships.append(
                            FragmentRelationship(
                                source_fragment_id=frag.fragment_id,
                                target_fragment_id=best_anchor.fragment_id,
                                relationship_type=best_rel_type,
                                decision_category=(
                                    AssociationDecisionCategory.CONTRADICTORY
                                    if best_contras
                                    else AssociationDecisionCategory.INSUFFICIENT_EVIDENCE
                                ),
                                supporting_signals=best_reasons,
                                contradictory_signals=best_contras or ["insufficient association evidence"],
                                confidence=round(max(best_score, 0.0), 3),
                                source_document_id=frag.document_id,
                                target_document_id=best_anchor.document_id,
                                source_reference=_to_source_ref(frag),
                                target_reference=_to_source_ref(best_anchor),
                                review_required=True,
                                resolved=False,
                                explanation=f"Unresolved candidate {frag.fragment_id} -> {best_anchor.fragment_id} (score {best_score:.2f} < {self.min_score}).",
                            )
                        )

        return associations, unresolved, relationships, promoted_table_anchors

    @staticmethod
    def _normalize_verb_stem(word: str) -> str:
        w = re.sub(r"[^a-z]", "", word.lower())
        for suffix in ("ing", "ed", "es", "s"):
            if len(w) > len(suffix) + 3 and w.endswith(suffix):
                w = w[: -len(suffix)]
                break
        if w.endswith("i"):
            w = w[:-1] + "y"
        return w

    @classmethod
    def _evaluate_role_action_compatibility(
        cls,
        role_frag: RequirementFragment,
        target_frag: RequirementFragment,
    ) -> Tuple[AssociationDecisionCategory, str]:
        """
        Evaluate whether a role-responsibility clause ('responsible for <verb> ...') supports
        the target obligation's action. Distinguishes explicit match, contextual operational
        stewardship match, and insufficient evidence (preserved for review without assuming independence).
        """
        role_act = (role_frag.attributes.get("action") or role_frag.text).lower()
        tgt_act = (target_frag.attributes.get("action") or "").lower()
        if not tgt_act:
            return AssociationDecisionCategory.CONTEXTUALLY_SUPPORTED, "target action unspecified; contextually supported"

        # Extract governed verb after 'responsible for <verb>' or last content verb
        m_resp = re.search(r"\bresponsible\s+for\s+([a-z]+)", role_act)
        if not m_resp:
            m_resp = re.search(r"\bresponsible\s+for\s+([a-z]+)", role_frag.text.lower())
        role_raw_verb = m_resp.group(1) if m_resp else (role_act.split()[-1] if role_act.split() else "responsible")
        tgt_tokens = [t for t in re.findall(r"[a-z]+", tgt_act) if t not in {"be", "must", "shall", "should", "may", "not"}]
        tgt_raw_verb = tgt_tokens[-1] if tgt_tokens else tgt_act

        role_stem = cls._normalize_verb_stem(role_raw_verb)
        tgt_stem = cls._normalize_verb_stem(tgt_raw_verb)

        operational_exec_stems = {"perform", "execut", "conduct", "run", "complet", "operat", "implement"}
        stewardship_stems = {"responsible", "manag", "overse", "administ", "handl", "ensur", "maintain", "operat"} | operational_exec_stems

        if role_stem == tgt_stem or (role_stem in operational_exec_stems and tgt_stem in operational_exec_stems):
            return (
                AssociationDecisionCategory.EXPLICITLY_SUPPORTED,
                f"role verb '{role_raw_verb}' directly aligns with target action '{tgt_raw_verb}'",
            )
        if role_stem in stewardship_stems and tgt_stem in (operational_exec_stems | {"maintain", "operat"}):
            return (
                AssociationDecisionCategory.CONTEXTUALLY_SUPPORTED,
                f"stewardship role '{role_raw_verb}' contextually supports operational execution '{tgt_raw_verb}'",
            )
        return (
            AssociationDecisionCategory.INSUFFICIENT_EVIDENCE,
            f"role responsibility '{role_raw_verb}' does not confirm ownership of distinct action '{tgt_raw_verb}'",
        )

    @staticmethod
    def _is_pure_role_assignment_anchor(frag: RequirementFragment) -> bool:
        if not frag.attributes.get("actor"):
            return False
        action_low = (frag.attributes.get("action") or "").lower()
        if "responsible" not in action_low and "responsible for" not in frag.text.lower():
            return False
        if any(
            frag.attributes.get(k)
            for k in ("frequency", "deadline", "retention_period")
        ):
            return False
        return True

    @staticmethod
    def _is_self_contained_table_row(frag: RequirementFragment) -> bool:
        if frag.block_type != BlockType.TABLE_ROW:
            return False
        has_core = bool(frag.attributes.get("action") or frag.attributes.get("scope") or frag.attributes.get("object"))
        has_detail = any(
            frag.attributes.get(k)
            for k in (
                "actor",
                "frequency",
                "retention_period",
                "deadline",
                "approval_requirement",
                "evidence_requirement",
            )
        )
        return has_core and has_detail

    @staticmethod
    def _classify_fragment_relationship(
        frag: RequirementFragment,
        explicit_ref: bool,
        coref_matched: bool,
        contras: List[str],
    ) -> FragmentRelationType:
        if any("conflicting frequency" in c for c in contras):
            return FragmentRelationType.CONFLICTS_WITH
        if frag.is_exception or frag.primary_attribute == AttributeType.EXCEPTION:
            return FragmentRelationType.EXCEPTION_TO
        if explicit_ref:
            return FragmentRelationType.REFERS_TO
        if coref_matched or frag.coref_hints:
            return FragmentRelationType.CONTINUES
        if frag.primary_attribute in (AttributeType.CONDITION, AttributeType.SCOPE) or "subject to" in frag.text.lower():
            return FragmentRelationType.QUALIFIES
        return FragmentRelationType.SUPPORTS
