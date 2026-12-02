from __future__ import annotations

import re
from typing import Any, Dict, List, Set, Tuple

import networkx as nx

from .models import (
    ControlRequirement,
    DependencyRelationType,
    DocumentSection,
    ModalityType,
    RequirementDependency,
)

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "for", "on", "with", "by",
    "must", "shall", "should", "may", "not", "be", "is", "are", "was", "were",
    "all", "any", "each", "that", "this", "these", "those", "from", "as", "at",
    "it", "its", "their", "they", "have", "has", "if", "when", "where", "until",
}

SEC_REF_RE = re.compile(
    r"\b(?:section|clause|article)\s+(\d+(?:\.\d+)*)\b",
    re.IGNORECASE,
)
PREREQ_CUE_RE = re.compile(
    r"\b(before|prior\s+to|only\s+after|once\s+.+?\s+is\s+completed|until|requires?\s+(?:written\s+)?approval)\b",
    re.IGNORECASE,
)
EXCEPTION_CUE_RE = re.compile(
    r"\b(exception\s+to|excluded\s+from|exempt\s+from|does\s+not\s+apply|not\s+applicable)\b",
    re.IGNORECASE,
)
LEGAL_HOLD_OR_CONSTRAINT_RE = re.compile(
    r"\b(legal\s+hold|must\s+not\s+be\s+deleted|prohibited\s+from|cannot\s+be\s+deleted|takes\s+effect)\b",
    re.IGNORECASE,
)
MODIFY_CUE_RE = re.compile(
    r"\b(extended\s+(?:to|for)|longer\s+(?:applicable\s+)?retention|overrides?|supersedes?|amends?)\b",
    re.IGNORECASE,
)


def _tokens(text: str) -> Set[str]:
    return {t for t in re.findall(r"[a-zA-Z0-9]{3,}", text.lower()) if t not in STOPWORDS}


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class RequirementDependencyBuilder:
    """Builds a separate Requirement Dependency Graph after reconstruction and validation."""

    def build(
        self,
        requirements: List[ControlRequirement],
        sections: List[DocumentSection] | None = None,
    ) -> Tuple[nx.DiGraph, List[RequirementDependency], Dict[str, Any]]:
        g = nx.DiGraph()
        dependencies: List[RequirementDependency] = []
        seen_edges: Set[Tuple[str, str, str]] = set()

        for req in requirements:
            g.add_node(
                req.requirement_id,
                modality=req.modality.value,
                action=req.action,
                scope=req.scope,
                sections=[s.section for s in req.source_fragments if s.section],
            )

        def add_dep(dep: RequirementDependency) -> None:
            key = (dep.source_requirement_id, dep.target_requirement_id, dep.relationship_type.value)
            if key in seen_edges or dep.source_requirement_id == dep.target_requirement_id:
                return
            seen_edges.add(key)
            if dep.confidence < 0.65 or dep.relationship_type == DependencyRelationType.CONFLICTS_WITH:
                dep.review_required = True
            dependencies.append(dep)
            g.add_edge(
                dep.source_requirement_id,
                dep.target_requirement_id,
                relation=dep.relationship_type.value,
                confidence=dep.confidence,
                review_required=dep.review_required,
            )

        for i, r1 in enumerate(requirements):
            t1_full = _tokens(r1.requirement_text)
            t1_scope = _tokens(r1.scope or "")
            r1_secs = {s.section for s in r1.source_fragments if s.section}
            r1_src_frag = r1.source_fragments[0].fragment_id if r1.source_fragments else None

            # Cross-section reference check (r1 explicitly references a section containing r2)
            ref_secs = set(SEC_REF_RE.findall(r1.requirement_text))

            for j, r2 in enumerate(requirements):
                if i == j:
                    continue
                t2_full = _tokens(r2.requirement_text)
                t2_scope = _tokens(r2.scope or "")
                r2_secs = {s.section for s in r2.source_fragments if s.section}

                full_sim = _jaccard(t1_full, t2_full)
                scope_sim = _jaccard(t1_scope, t2_scope) if (t1_scope and t2_scope) else 0.0
                shared_domain = t1_full & t2_full

                # 1. DUPLICATES (emit once for i < j)
                if i < j:
                    sig1 = (
                        r1.modality.value,
                        (r1.action or "").strip().lower(),
                        (r1.scope or "").strip().lower(),
                        (r1.frequency or "").strip().lower(),
                        (r1.condition or "").strip().lower(),
                        (r1.exception or "").strip().lower(),
                        (r1.approval_requirement or "").strip().lower(),
                    )
                    sig2 = (
                        r2.modality.value,
                        (r2.action or "").strip().lower(),
                        (r2.scope or "").strip().lower(),
                        (r2.frequency or "").strip().lower(),
                        (r2.condition or "").strip().lower(),
                        (r2.exception or "").strip().lower(),
                        (r2.approval_requirement or "").strip().lower(),
                    )
                    if any(sig1[1:]) and sig1 == sig2:
                        add_dep(
                            RequirementDependency(
                                source_requirement_id=r2.requirement_id,
                                target_requirement_id=r1.requirement_id,
                                relationship_type=DependencyRelationType.DUPLICATES,
                                evidence=r2.requirement_text,
                                source_fragment_id=r2.source_fragments[0].fragment_id if r2.source_fragments else None,
                                confidence=0.95,
                                review_required=True,
                                explanation=f"{r2.requirement_id} has identical modality, action, scope, and constraints as {r1.requirement_id}.",
                            )
                        )
                        continue

                # 2. CONFLICTS_WITH (emit once for i < j)
                if i < j and (scope_sim >= 0.45 or full_sim >= 0.45):
                    modality_conflict = (
                        (r1.modality == ModalityType.PROHIBITION and r2.modality == ModalityType.MANDATORY)
                        or (r2.modality == ModalityType.PROHIBITION and r1.modality == ModalityType.MANDATORY)
                    )
                    freq_conflict = (
                        r1.frequency
                        and r2.frequency
                        and r1.frequency.lower() != r2.frequency.lower()
                        and not r1.exception
                        and not r2.exception
                        and (r1.action or "").lower() == (r2.action or "").lower()
                        and scope_sim >= 0.6
                    )
                    if modality_conflict or freq_conflict:
                        reason = (
                            f"Conflicting modalities ({r1.modality.value} vs {r2.modality.value}) on overlapping scope."
                            if modality_conflict
                            else f"Conflicting frequencies ('{r1.frequency}' vs '{r2.frequency}') for same action and scope."
                        )
                        add_dep(
                            RequirementDependency(
                                source_requirement_id=r1.requirement_id,
                                target_requirement_id=r2.requirement_id,
                                relationship_type=DependencyRelationType.CONFLICTS_WITH,
                                evidence=f"{r1.requirement_text} | {r2.requirement_text}",
                                source_fragment_id=r1_src_frag,
                                confidence=0.82,
                                review_required=True,
                                explanation=reason,
                            )
                        )
                        continue

                # 3. EXCEPTION_TO: r1 expresses an exception/exclusion relating to r2's domain
                if (r1.exception or EXCEPTION_CUE_RE.search(r1.requirement_text)) and len(shared_domain) >= 2:
                    if not (r2.exception or EXCEPTION_CUE_RE.search(r2.requirement_text)):
                        conf = round(min(0.55 + 0.1 * len(shared_domain), 0.92), 3)
                        add_dep(
                            RequirementDependency(
                                source_requirement_id=r1.requirement_id,
                                target_requirement_id=r2.requirement_id,
                                relationship_type=DependencyRelationType.EXCEPTION_TO,
                                evidence=r1.requirement_text,
                                source_fragment_id=r1_src_frag,
                                confidence=conf,
                                review_required=conf < 0.65,
                                explanation=f"{r1.requirement_id} states an exception/exclusion sharing domain terms ({', '.join(sorted(list(shared_domain))[:4])}) with {r2.requirement_id}.",
                            )
                        )

                # 4. CONSTRAINS: r1 is a legal hold / prohibition / approval gate constraining r2
                if LEGAL_HOLD_OR_CONSTRAINT_RE.search(r1.requirement_text) and len(shared_domain) >= 2:
                    if not LEGAL_HOLD_OR_CONSTRAINT_RE.search(r2.requirement_text):
                        conf = round(min(0.55 + 0.1 * len(shared_domain), 0.90), 3)
                        add_dep(
                            RequirementDependency(
                                source_requirement_id=r1.requirement_id,
                                target_requirement_id=r2.requirement_id,
                                relationship_type=DependencyRelationType.CONSTRAINS,
                                evidence=r1.requirement_text,
                                source_fragment_id=r1_src_frag,
                                confidence=conf,
                                review_required=conf < 0.65,
                                explanation=f"{r1.requirement_id} imposes a hold/constraint affecting {r2.requirement_id} ({', '.join(sorted(list(shared_domain))[:4])}).",
                            )
                        )

                # 5. MODIFIES: r1 extends/modifies retention or parameters of r2
                if MODIFY_CUE_RE.search(r1.requirement_text) and len(shared_domain) >= 2:
                    if not MODIFY_CUE_RE.search(r2.requirement_text):
                        conf = round(min(0.55 + 0.1 * len(shared_domain), 0.88), 3)
                        add_dep(
                            RequirementDependency(
                                source_requirement_id=r1.requirement_id,
                                target_requirement_id=r2.requirement_id,
                                relationship_type=DependencyRelationType.MODIFIES,
                                evidence=r1.requirement_text,
                                source_fragment_id=r1_src_frag,
                                confidence=conf,
                                review_required=conf < 0.65,
                                explanation=f"{r1.requirement_id} extends/modifies terms applicable to {r2.requirement_id}.",
                            )
                        )

                # 6. DEPENDS_ON / PREREQUISITE_OF via explicit section reference or prerequisite cue
                if ref_secs and (ref_secs & r2_secs):
                    add_dep(
                        RequirementDependency(
                            source_requirement_id=r1.requirement_id,
                            target_requirement_id=r2.requirement_id,
                            relationship_type=DependencyRelationType.DEPENDS_ON,
                            evidence=r1.requirement_text,
                            source_fragment_id=r1_src_frag,
                            confidence=0.85,
                            review_required=False,
                            explanation=f"{r1.requirement_id} explicitly references section(s) {', '.join(sorted(ref_secs & r2_secs))} containing {r2.requirement_id}.",
                        )
                    )
                    add_dep(
                        RequirementDependency(
                            source_requirement_id=r2.requirement_id,
                            target_requirement_id=r1.requirement_id,
                            relationship_type=DependencyRelationType.PREREQUISITE_OF,
                            evidence=r1.requirement_text,
                            source_fragment_id=r1_src_frag,
                            confidence=0.85,
                            review_required=False,
                            explanation=f"{r2.requirement_id} is referenced as a prerequisite by {r1.requirement_id}.",
                        )
                    )
                elif (r1.dependency or PREREQ_CUE_RE.search(r1.requirement_text)) and len(shared_domain) >= 2:
                    # Check if r2's action or approval satisfies r1's dependency/prerequisite text
                    dep_text = (r1.dependency or r1.requirement_text).lower()
                    r2_action_tokens = _tokens(r2.action or "")
                    if r2_action_tokens and (r2_action_tokens & _tokens(dep_text)):
                        conf = round(min(0.60 + 0.08 * len(shared_domain), 0.90), 3)
                        add_dep(
                            RequirementDependency(
                                source_requirement_id=r1.requirement_id,
                                target_requirement_id=r2.requirement_id,
                                relationship_type=DependencyRelationType.DEPENDS_ON,
                                evidence=r1.requirement_text,
                                source_fragment_id=r1_src_frag,
                                confidence=conf,
                                review_required=conf < 0.65,
                                explanation=f"{r1.requirement_id} has a prerequisite/dependency satisfied by {r2.requirement_id} ({', '.join(sorted(r2_action_tokens & _tokens(dep_text)))}).",
                            )
                        )
                        add_dep(
                            RequirementDependency(
                                source_requirement_id=r2.requirement_id,
                                target_requirement_id=r1.requirement_id,
                                relationship_type=DependencyRelationType.PREREQUISITE_OF,
                                evidence=r1.requirement_text,
                                source_fragment_id=r1_src_frag,
                                confidence=conf,
                                review_required=conf < 0.65,
                                explanation=f"{r2.requirement_id} is a prerequisite of {r1.requirement_id}.",
                            )
                        )

        rel_counts: Dict[str, int] = {}
        for d in dependencies:
            rel_counts[d.relationship_type.value] = rel_counts.get(d.relationship_type.value, 0) + 1

        stats = {
            "total_requirement_nodes": g.number_of_nodes(),
            "total_dependency_edges": g.number_of_edges(),
            "relationship_counts": rel_counts,
            "review_required_dependencies": sum(1 for d in dependencies if d.review_required),
        }
        return g, dependencies, stats
