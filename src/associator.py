from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .models import RequirementFragment

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "for", "on", "with", "by",
    "must", "shall", "should", "be", "is", "are", "was", "were", "these", "this",
    "that", "such", "from", "as", "at", "it", "its", "their", "they", "have", "has",
}


def _content_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[a-zA-Z]{3,}", text.lower())
    return {t for t in tokens if t not in STOPWORDS}


@dataclass
class AssociationCandidate:
    anchor_id: str
    fragment_id: str
    score: float
    reasons: List[str]


class CrossContextAssociator:
    """Stage D: Associates supporting/exception fragments with anchor fragments using weighted signals."""

    def __init__(self, min_score: float = 0.38) -> None:
        self.min_score = min_score

    def associate(
        self,
        fragments: List[RequirementFragment],
        graph: nx.DiGraph,
    ) -> Tuple[Dict[str, List[AssociationCandidate]], List[RequirementFragment]]:
        anchors = [f for f in fragments if f.is_anchor]
        non_anchors = [f for f in fragments if not f.is_anchor]

        associations: Dict[str, List[AssociationCandidate]] = {a.fragment_id: [] for a in anchors}
        unresolved: List[RequirementFragment] = []

        if not anchors or not non_anchors:
            return associations, non_anchors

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
            best_anchor: Optional[RequirementFragment] = None
            best_score = 0.0
            best_reasons: List[str] = []

            frag_tokens = _content_tokens(frag.text)
            f_idx = frag_idx_map[frag.fragment_id]

            for anchor in anchors:
                score = 0.0
                reasons: List[str] = []
                a_idx = frag_idx_map[anchor.fragment_id]

                # 1. TF-IDF lexical similarity (capped at 0.30 so keyword similarity alone cannot force association)
                if sim_matrix is not None:
                    lex_sim = float(sim_matrix[f_idx, a_idx])
                    if lex_sim > 0.05:
                        score += 0.30 * min(lex_sim * 2.0, 1.0)
                        reasons.append(f"lexical similarity ({lex_sim:.2f})")

                # 2. Shared content tokens / entities / noun chunks
                anchor_tokens = _content_tokens(anchor.text)
                shared = frag_tokens & anchor_tokens
                if shared:
                    overlap_ratio = len(shared) / max(len(frag_tokens | anchor_tokens), 1)
                    score += 0.30 * min(overlap_ratio * 3.0, 1.0)
                    reasons.append(f"shared terms: {', '.join(sorted(list(shared))[:4])}")

                # 3. Coreference hint (prefer same-document antecedent, allow cross-doc fallback)
                if frag.coref_hints and a_idx < f_idx:
                    anchor_stems = {w[:5] for w in anchor_tokens if len(w) >= 4}
                    for hint in frag.coref_hints:
                        hint_words = _content_tokens(hint)
                        hint_stems = {w[:5] for w in hint_words if len(w) >= 4}
                        if (hint_words & anchor_tokens) or (hint_stems & anchor_stems):
                            bonus = 0.40 if (frag.document_id == anchor.document_id) else 0.30
                            score += bonus
                            reasons.append(f"coreference '{hint}' -> '{anchor.fragment_id}'")
                            break

                # 4. Same section bonus (0.10 so same-section membership alone cannot force association)
                if frag.section_id and frag.section_id == anchor.section_id:
                    score += 0.10
                    reasons.append(f"same section ({frag.section_number or frag.section_id})")

                # 5. Explicit graph reference (only REFERS_TO, never BELONGS_TO_SECTION)
                if frag.section_id and anchor.section_id:
                    edge_data = graph.get_edge_data(frag.fragment_id, anchor.section_id)
                    if edge_data and edge_data.get("relation") == "REFERS_TO":
                        score += 0.40
                        reasons.append("explicit section reference")

                # 5b. Shared accepted taxonomy concepts (supporting signal only, never sole criterion)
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
                if shared_concepts:
                    score += 0.25
                    reasons.append(f"shared taxonomy concepts: {', '.join(sorted(shared_concepts))}")

                # 6. Proximity bonus only (never penalize distant semantically related fragments)
                dist = abs(frag.order_index - anchor.order_index)
                if dist <= 3:
                    score += 0.05

                # Compatibility guard: do not attach normal frequency to an event-triggered/conditional anchor
                # if the anchor itself already has a condition or is in a different exception context
                if frag.primary_attribute.value == "frequency" and anchor.attributes.get("condition"):
                    if "normal" not in anchor.text.lower() and "every" in frag.text.lower():
                        score -= 0.35

                if score > best_score:
                    best_score = score
                    best_anchor = anchor
                    best_reasons = reasons

            if best_anchor is not None and best_score >= self.min_score:
                associations[best_anchor.fragment_id].append(
                    AssociationCandidate(
                        anchor_id=best_anchor.fragment_id,
                        fragment_id=frag.fragment_id,
                        score=round(best_score, 3),
                        reasons=best_reasons,
                    )
                )
            else:
                unresolved.append(frag)

        return associations, unresolved
