from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx
from .linguistics import content_stems, concept_stem

from .models import (
    ControlRequirement,
    DependencyRelationType,
    DocumentSection,
    DocumentStatus,
    ModalityType,
    PolicyDocumentMetadata,
    RelatedRequirementRef,
    RequirementDependency,
)

ACTION_SYNONYM_GROUPS = (
    {"classify", "classified", "categorize", "categorized", "label", "labeled"},
    {"remediate", "remediated", "resolve", "resolved", "fix", "fixed", "mitigate", "mitigated", "patch", "patched"},
    {"review", "reviewed", "recertify", "recertified", "verify", "verified", "audit", "audited", "examine", "examined"},
    {"retain", "retained", "archive", "archived", "store", "stored", "keep", "kept"},
    {"encrypt", "encrypted", "protect", "protected"},
    {"log", "logged", "record", "recorded"},
    {"perform", "performed", "execute", "executed", "conduct", "conducted", "run"},
    {"approve", "approved", "authorize", "authorized"},
    {"backup", "backed", "back"},
)


def _actions_equivalent(a1: Optional[str], a2: Optional[str]) -> bool:
    s1 = (a1 or "").strip().lower()
    s2 = (a2 or "").strip().lower()
    if not s1 or not s2:
        return False
    if s1 == s2:
        return True
    t1 = set(re.findall(r"[a-z]{3,}", s1))
    t2 = set(re.findall(r"[a-z]{3,}", s2))
    if t1 & t2:
        return True
    for grp in ACTION_SYNONYM_GROUPS:
        if (t1 & grp) and (t2 & grp):
            return True
    return False


def _different_populations(left: Optional[str], right: Optional[str]) -> bool:
    """Recognize a common scope qualified by an explicit residual group."""
    a, b = (re.split(r"\s+(?:for|to)\s+", (s or "").casefold()) for s in (left, right))
    return (len(a) == len(b) and len(a) > 1 and a[:-1] == b[:-1]
            and a[-1].startswith("other ") != b[-1].startswith("other "))


def _normalized_scope_tokens(req: ControlRequirement) -> Set[str]:
    text = (req.normalized_requirement_text or req.scope or req.object or "").lower()
    scope_part = (req.scope or req.object or "").lower()
    for m in req.terminology_mappings:
        if m.mapping_status.value == "accepted" and m.original_term and m.suggested_canonical_term:
            scope_part = re.sub(
                rf"\b{re.escape(m.original_term.lower())}\b",
                m.suggested_canonical_term.lower(),
                scope_part,
            )
    return {t for t in re.findall(r"[a-zA-Z0-9]{3,}", scope_part or text) if t not in STOPWORDS}

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "for", "on", "with", "by",
    "must", "shall", "should", "may", "not", "be", "is", "are", "was", "were",
    "all", "any", "each", "that", "this", "these", "those", "from", "as", "at",
    "it", "its", "their", "they", "have", "has", "if", "when", "where", "until",
    "pol", "exc", "req", "001", "002", "003", "004", "005", "006",
}

GENERIC_POLICY_TOKENS = {
    "access", "exception", "exceptions", "requirement", "requirements", "policy",
    "policies", "control", "controls", "data", "system", "systems", "record", "records",
    "account", "accounts", "retained", "retain", "years", "months", "days",
}

EXCEPTION_META_TERMS = {
    "exception", "exceptions", "approved", "approve", "emergency", "bypass",
    "excluded", "exempt", "temporarily", "normal", "cycle",
}

APPROVAL_ACTION_RE = re.compile(r"\b(approv(?:e|ed|al))\b", re.IGNORECASE)

SEC_REF_RE = re.compile(
    r"\b(?:section|clause|article)\s+(\d+(?:\.\d+)*)\b",
    re.IGNORECASE,
)
PREREQ_CUE_RE = re.compile(
    r"\b(before|prior\s+to|only\s+after|once\s+.+?\s+is\s+completed|until|requires?\s+(?:written\s+)?approval)\b",
    re.IGNORECASE,
)
EXCEPTION_CUE_RE = re.compile(
    r"\b(exception\s+to|excluded\s+from|exempt\s+from|does\s+not\s+apply|not\s+applicable|"
    r"may\s+(?:temporarily\s+)?bypass|(?:approved|emergency|policy)\s+exceptions?\b)",
    re.IGNORECASE,
)
# Cues that waive or redirect another rule, as opposed to a bare "approved exception".
STRONG_EXCEPTION_CUE_RE = re.compile(
    r"\b(exception\s+to|excluded\s+from|exempt\s+from|does\s+not\s+apply|not\s+applicable|"
    r"may\s+(?:temporarily\s+)?bypass)",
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


def _passive_prerequisite(dependency: str, candidate: ControlRequirement) -> bool:
    """Match a complete passive gate to the same action and object."""
    match = re.fullmatch(
        r"(?:only )?(?:after|following) (.+?) (?:is|are|was|were|has been|have been) ([a-z]+)[.]?",
        dependency.casefold().strip(),
    )
    verb = (candidate.action_lemma or "").casefold()
    if not match or not re.fullmatch("[a-z]+", verb):
        return False
    subject, participle = match.groups()
    scope = (candidate.scope or "").casefold().strip()
    if subject != scope or not (_tokens(scope) - GENERIC_POLICY_TOKENS):
        return False
    if re.search("[^aeiou]y$", verb):
        return participle == verb[:-1] + "ied"
    return participle == verb + ("d" if verb.endswith("e") else "ed")


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class RequirementDependencyBuilder:
    """Builds a separate Requirement Dependency Graph after reconstruction and validation."""

    def __init__(self, embedding_provider=None):
        self.embedding_provider = embedding_provider

    def _conditional_candidates(self, rules):
        """Only propose a link for an explicit trigger and a matching action branch."""
        if self.embedding_provider is None:
            return
        for rule in rules:
            if len(rule.document_ids) != 1 or not rule.source_fragments:
                continue
            exclusion = re.search(
                r"\b(?:excluded|exempt) from ([\w -]+?)(?= until | unless |[.,;]|$)",
                rule.requirement_text, re.I)
            after = re.fullmatch(r"(?:only )?after ([a-z]+)", rule.dependency or "", re.I)
            if exclusion and rule.action_lemma in {"exclude", "exempt"}:
                cue = exclusion.group(1)
                kind = DependencyRelationType.EXCEPTION_TO
                condition = rule.requirement_text
            elif after:
                cue = after.group(1)
                kind = DependencyRelationType.PREREQUISITE_OF
                condition = rule.dependency
            else:
                continue
            subject = re.split(r"\s+(?:subject to|under|marked for|with)\s+", rule.scope or "",
                               maxsplit=1, flags=re.I)[0] if exclusion else rule.scope
            scope = content_stems(subject or "", GENERIC_POLICY_TOKENS | EXCEPTION_META_TERMS)
            for other in rules:
                if (other is rule or other.document_ids != rule.document_ids
                        or not other.source_fragments or other.modality != ModalityType.MANDATORY):
                    continue
                other_scope = content_stems(other.scope or "", GENERIC_POLICY_TOKENS | EXCEPTION_META_TERMS)
                if not scope or not other_scope or not (scope <= other_scope or other_scope <= scope):
                    continue
                branches = re.split(r"\s+(?:or|and)\s+", other.action_lemma or "")
                matches = [v for v in branches if v and concept_stem(v) in content_stems(cue)]
                if len(matches) != 1:
                    continue
                src, dst = (rule, other) if exclusion else (other, rule)
                a, b = src.source_fragments[0], dst.source_fragments[0]
                if not a.document_id or a.document_id != b.document_id or a.document_id != rule.document_ids[0]:
                    continue
                try:
                    similarity = self.embedding_provider.similarity(src.requirement_text, dst.requirement_text)
                except Exception:
                    continue
                if not 0.5 <= similarity <= 1:
                    continue
                yield RequirementDependency(
                    source_requirement_id=src.requirement_id, target_requirement_id=dst.requirement_id,
                    relationship_type=kind, source_fragment_id=a.fragment_id, target_fragment_id=b.fragment_id,
                    evidence=f"{a.text}\n{b.text}", applicability=condition,
                    applicable_action=matches[0], applicable_requirement_id=other.requirement_id,
                    semantic_similarity=round(similarity, 4), review_required=True, review_only=True,
                    explanation=f"Review only. '{condition}' matches the '{matches[0]}' action "
                                f"of {other.requirement_id}. Other alternatives are outside this link.")

    def build(
        self,
        requirements: List[ControlRequirement],
        sections: List[DocumentSection] | None = None,
        policy_metadata_list: List[PolicyDocumentMetadata] | None = None,
        structural_links: List[Tuple[str, str, str, str]] | None = None,
    ) -> Tuple[nx.DiGraph, List[RequirementDependency], Dict[str, Any]]:
        g = nx.DiGraph()
        dependencies: List[RequirementDependency] = []
        seen_edges: Set[Tuple[str, str, str]] = set()
        meta_by_doc: Dict[str, PolicyDocumentMetadata] = {
            m.document_id: m for m in (policy_metadata_list or [])
        }

        for req in requirements:
            g.add_node(
                req.requirement_id,
                modality=req.modality.value,
                action=req.action,
                scope=req.scope,
                sections=[s.section for s in req.source_fragments if s.section],
            )

        req_map = {r.requirement_id: r for r in requirements}

        def add_dep(dep: RequirementDependency) -> None:
            key = (dep.source_requirement_id, dep.target_requirement_id, dep.relationship_type.value)
            if key in seen_edges or dep.source_requirement_id == dep.target_requirement_id:
                return
            seen_edges.add(key)
            src_req = req_map.get(dep.source_requirement_id)
            tgt_req = req_map.get(dep.target_requirement_id)
            if src_req and src_req.source_fragments:
                dep.source_document_id = src_req.source_fragments[0].document_id
                dep.source_document_name = src_req.source_fragments[0].document_name
            if tgt_req and tgt_req.source_fragments:
                dep.target_document_id = tgt_req.source_fragments[0].document_id
                dep.target_document_name = tgt_req.source_fragments[0].document_name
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
                    r1_actor = (r1.actor or "").strip().lower()
                    r2_actor = (r2.actor or "").strip().lower()
                    sig1 = (
                        r1.modality.value,
                        r1_actor,
                        (r1.action or "").strip().lower(),
                        (r1.scope or "").strip().lower(),
                        (r1.frequency or "").strip().lower(),
                        (r1.condition or "").strip().lower(),
                        (r1.exception or "").strip().lower(),
                        (r1.approval_requirement or "").strip().lower(),
                    )
                    sig2 = (
                        r2.modality.value,
                        r2_actor,
                        (r2.action or "").strip().lower(),
                        (r2.scope or "").strip().lower(),
                        (r2.frequency or "").strip().lower(),
                        (r2.condition or "").strip().lower(),
                        (r2.exception or "").strip().lower(),
                        (r2.approval_requirement or "").strip().lower(),
                    )
                    exact_dup = any(sig1[1:]) and sig1 == sig2

                    # Semantic / terminology-normalized duplicate (e.g. different phrasing across documents)
                    norm_t1 = _normalized_scope_tokens(r1)
                    norm_t2 = _normalized_scope_tokens(r2)
                    norm_scope_sim = _jaccard(norm_t1, norm_t2)
                    r1_concepts = {m.taxonomy_concept_id for m in r1.terminology_mappings if m.mapping_status.value == "accepted"}
                    r2_concepts = {m.taxonomy_concept_id for m in r2.terminology_mappings if m.mapping_status.value == "accepted"}
                    constraints_match = (
                        r1_actor == r2_actor
                        and all(getattr(r1, field) == getattr(r2, field) for field in (
                            "approval_requirement", "method", "purpose", "evidence_requirement",
                            "evidence_items", "conditions", "exceptions", "dependency", "deadlines",
                            "retention_periods", "retention_start_point", "time_period",
                            "normalized_retention_period", "normalized_deadline", "normalized_frequency"))
                        and r1.modality == r2.modality
                        and (r1.frequency or "").lower() == (r2.frequency or "").lower()
                        and (r1.deadline or "").lower() == (r2.deadline or "").lower()
                        and (r1.retention_period or "").lower() == (r2.retention_period or "").lower()
                        and (r1.condition or "").lower() == (r2.condition or "").lower()
                        and (r1.exception or "").lower() == (r2.exception or "").lower()
                    )
                    semantic_dup = (
                        constraints_match
                        and _actions_equivalent(r1.action, r2.action)
                        and norm_scope_sim >= 0.55
                        and (bool(r1_concepts & r2_concepts) or norm_scope_sim >= 0.75)
                        and ("exception" in norm_t1) == ("exception" in norm_t2)
                    )

                    if constraints_match and (exact_dup or semantic_dup):
                        add_dep(
                            RequirementDependency(
                                source_requirement_id=r2.requirement_id,
                                target_requirement_id=r1.requirement_id,
                                relationship_type=DependencyRelationType.DUPLICATES,
                                evidence=f"{r1.original_requirement_text or r1.requirement_text} | {r2.original_requirement_text or r2.requirement_text}",
                                source_fragment_id=r2.source_fragments[0].fragment_id if r2.source_fragments else None,
                                confidence=0.95 if exact_dup else 0.86,
                                review_required=True,
                                explanation=(
                                    f"{r2.requirement_id} has identical modality, actor, action, scope, and constraints as {r1.requirement_id}."
                                    if exact_dup
                                    else f"{r2.requirement_id} expresses the same obligation as {r1.requirement_id} using normalized terminology."
                                ),
                            )
                        )
                        continue

                # 2. CONFLICTS_WITH (emit once for i < j, respecting superseded status & applicable_scope)
                norm_scope_sim = _jaccard(_normalized_scope_tokens(r1), _normalized_scope_tokens(r2))
                effective_scope_sim = max(scope_sim, norm_scope_sim)
                sib_rows = bool(
                    r1.source_fragments and r2.source_fragments
                    and r1.source_fragments[0].table_id and r1.source_fragments[0].table_id == r2.source_fragments[0].table_id
                    and r1.source_fragments[0].document_id == r2.source_fragments[0].document_id
                )  # sibling rows of one table (Tier 1 vs Tier 2) are parallel instances, never contradictory
                if i < j and not sib_rows and (effective_scope_sim >= 0.45 or full_sim >= 0.45):
                    r1_conditions = {c.strip().casefold() for c in ([r1.condition] + r1.conditions) if c and c.strip()}
                    r2_conditions = {c.strip().casefold() for c in ([r2.condition] + r2.conditions) if c and c.strip()}
                    conditions_compatible = not r1_conditions or not r2_conditions or bool(r1_conditions & r2_conditions)
                    same_action = (
                        r1.action_lemma == r2.action_lemma
                        if r1.action_lemma and r2.action_lemma
                        else (r1.action or "").strip().casefold() == (r2.action or "").strip().casefold()
                    )
                    modality_conflict = conditions_compatible and same_action and (
                        (r1.modality == ModalityType.PROHIBITION and r2.modality == ModalityType.MANDATORY)
                        or (r2.modality == ModalityType.PROHIBITION and r1.modality == ModalityType.MANDATORY)
                    )
                    r1_exc_topic = bool(re.search(r"\bexceptions?\b", (r1.scope or r1.requirement_text).lower()))
                    r2_exc_topic = bool(re.search(r"\bexceptions?\b", (r2.scope or r2.requirement_text).lower()))
                    freq_conflict = (
                        r1.frequency
                        and r2.frequency
                        and conditions_compatible
                        and (r1.normalized_frequency or r1.frequency).lower() != (r2.normalized_frequency or r2.frequency).lower()
                        and not _different_populations(r1.scope, r2.scope)
                        and not r1.exception
                        and not r2.exception
                        and (r1_exc_topic == r2_exc_topic)
                        and _actions_equivalent(r1.action, r2.action)
                        and effective_scope_sim >= 0.55
                    )
                    if modality_conflict or freq_conflict:
                        d1_id = r1.document_ids[0] if r1.document_ids else (r1.source_fragments[0].document_id if r1.source_fragments else None)
                        d2_id = r2.document_ids[0] if r2.document_ids else (r2.source_fragments[0].document_id if r2.source_fragments else None)
                        m1 = meta_by_doc.get(d1_id or "")
                        m2 = meta_by_doc.get(d2_id or "")

                        # Check disjoint applicable scopes (e.g. Retail Banking vs Investment Banking)
                        if m1 and m2 and m1.applicable_scope and m2.applicable_scope:
                            generic_scope_nouns = {
                                "banking", "division", "unit", "team", "department",
                                "services", "operations", "systems", "environment", "segment", "all",
                            }
                            s1_toks = _tokens(m1.applicable_scope)
                            s2_toks = _tokens(m2.applicable_scope)
                            s1_spec = s1_toks - generic_scope_nouns
                            s2_spec = s2_toks - generic_scope_nouns
                            if s1_spec and s2_spec:
                                if not (s1_spec & s2_spec):
                                    continue
                            elif s1_toks and s2_toks and not (s1_toks & s2_toks):
                                continue

                        # Check Active vs Superseded/Archived precedence
                        if m1 and m2 and d1_id != d2_id:
                            m1_inactive = m1.document_status in (DocumentStatus.SUPERSEDED, DocumentStatus.ARCHIVED)
                            m2_inactive = m2.document_status in (DocumentStatus.SUPERSEDED, DocumentStatus.ARCHIVED)
                            if m1_inactive != m2_inactive:
                                active_req = r2 if m1_inactive else r1
                                old_req = r1 if m1_inactive else r2
                                add_dep(
                                    RequirementDependency(
                                        source_requirement_id=active_req.requirement_id,
                                        target_requirement_id=old_req.requirement_id,
                                        relationship_type=DependencyRelationType.MODIFIES,
                                        evidence=f"{active_req.requirement_text} | {old_req.requirement_text}",
                                        source_fragment_id=active_req.source_fragments[0].fragment_id if active_req.source_fragments else None,
                                        confidence=0.88,
                                        review_required=False,
                                        explanation=(
                                            f"{active_req.requirement_id} (active) supersedes {old_req.requirement_id} "
                                            f"({(m1 if m1_inactive else m2).document_status.value})."
                                        ),
                                    )
                                )
                                continue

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

                # 3. EXCEPTION_TO: r1 expresses an exception/bypass modifying a base obligation r2
                # Exclude rules whose own subject/scope is governing exceptions (e.g. approval/review of exceptions)
                # and exclude restoration/return-to-normal rules.
                r1_is_restoration = bool(
                    re.search(r"\b(return\s+to\s+standard|normal\s+operations\s+are\s+restored|once\s+restored)\b", r1.requirement_text.lower())
                )
                r1_is_exc = bool(EXCEPTION_CUE_RE.search(r1.original_requirement_text or r1.requirement_text)) and not r1_is_restoration
                # An inline "unless approved" qualifies its own duty. It
                # does not waive other controls mentioning the same objects.
                if r1.exception and not re.search(r"\b(?:exception to|exempt from|excluded from|bypass)\b", r1.original_requirement_text or "", re.I):
                    r1_is_exc = False
                # A duty met "by remediation or an approved exception" names its own
                # alternative; it does not waive sibling duties (VM-01: critical vs
                # high/medium/low deadlines). Only a bare "approved exception" cue in a
                # must/must-not rule is treated this way.
                r1_raw = r1.original_requirement_text or r1.requirement_text
                if (r1_is_exc and r1.modality in (ModalityType.MANDATORY, ModalityType.PROHIBITION)
                        and not STRONG_EXCEPTION_CUE_RE.search(r1_raw)):
                    r1_is_exc = False
                r2_is_exc = bool(EXCEPTION_CUE_RE.search(r2.original_requirement_text or r2.requirement_text))
                r2_governs_exceptions = bool(
                    re.search(r"\bexceptions?\b", (r2.scope or "").lower())
                    or re.search(r"\bexceptions?\s+(?:must|shall|should)\b", r2.requirement_text.lower())
                )
                non_meta_shared = shared_domain - EXCEPTION_META_TERMS
                if r1_is_restoration and not r2_is_exc and not r2_governs_exceptions and len(non_meta_shared) >= 1:
                    if any(w in non_meta_shared for w in ("authentication", "mfa", "standard", "access", "backup")):
                        conf = round(min(0.65 + 0.1 * len(non_meta_shared), 0.90), 3)
                        add_dep(
                            RequirementDependency(
                                source_requirement_id=r1.requirement_id,
                                target_requirement_id=r2.requirement_id,
                                relationship_type=DependencyRelationType.RESTORES_TO,
                                evidence=r1.requirement_text,
                                source_fragment_id=r1_src_frag,
                                confidence=conf,
                                review_required=conf < 0.65,
                                explanation=f"{r1.requirement_id} restores normal operation of {r2.requirement_id} after temporary deviation.",
                            )
                        )
                elif (r1_is_exc and not r2_is_exc and not r2_governs_exceptions
                      and len(non_meta_shared - {"legal", "requirements", "regulatory"}) >= 2
                      and not re.search(r"\b(?:excluded|exempt) from\b", r1.original_requirement_text or "", re.I)):
                    conf = round(min(0.55 + 0.1 * len(non_meta_shared), 0.92), 3)
                    add_dep(
                        RequirementDependency(
                            source_requirement_id=r1.requirement_id,
                            target_requirement_id=r2.requirement_id,
                            relationship_type=DependencyRelationType.EXCEPTION_TO,
                            evidence=r1.requirement_text,
                            source_fragment_id=r1_src_frag,
                            confidence=conf,
                            review_required=conf < 0.65,
                            explanation=f"{r1.requirement_id} states an exception/bypass modifying {r2.requirement_id} on shared domain terms ({', '.join(sorted(list(non_meta_shared))[:4])}).",
                        )
                    )

                # 4. CONSTRAINS: r1 is a legal hold / prohibition / approval gate constraining r2
                # Require >= 2 specific non-generic shared domain tokens AND shared object/scope or actor
                r1_obj_actor = (_tokens(r1.object or r1.scope or "") | _tokens(r1.actor or "")) - GENERIC_POLICY_TOKENS
                r2_obj_actor = (_tokens(r2.object or r2.scope or "") | _tokens(r2.actor or "")) - GENERIC_POLICY_TOKENS
                specific_shared = shared_domain - GENERIC_POLICY_TOKENS
                has_entity_link = bool(r1_obj_actor & r2_obj_actor)
                same_doc_sec = bool(
                    {(s.document_id, s.section) for s in r1.source_fragments if s.section}
                    & {(s.document_id, s.section) for s in r2.source_fragments if s.section}
                )
                if LEGAL_HOLD_OR_CONSTRAINT_RE.search(r1.requirement_text) and len(specific_shared) >= 2 and (has_entity_link or same_doc_sec):
                    if not LEGAL_HOLD_OR_CONSTRAINT_RE.search(r2.requirement_text):
                        conf = round(min(0.55 + 0.1 * len(specific_shared), 0.90), 3)
                        if not has_entity_link:
                            conf = min(conf, 0.55)
                        add_dep(
                            RequirementDependency(
                                source_requirement_id=r1.requirement_id,
                                target_requirement_id=r2.requirement_id,
                                relationship_type=DependencyRelationType.CONSTRAINS,
                                evidence=r1.requirement_text,
                                source_fragment_id=r1_src_frag,
                                confidence=conf,
                                review_required=conf < 0.65,
                                explanation=f"{r1.requirement_id} imposes a hold/constraint affecting {r2.requirement_id} ({', '.join(sorted(list(specific_shared))[:4])}).",
                            )
                        )

                # 5. MODIFIES: r1 extends/modifies retention or specializes a general requirement r2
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
                elif (
                    r1.modality == r2.modality
                    and _actions_equivalent(r1.action, r2.action)
                    and t1_scope
                    and t2_scope
                    and t2_scope < t1_scope
                    and ("all " in (r2.scope or "").lower() or "general" in (r2.scope or "").lower() or len(t1_scope) > len(t2_scope))
                    and ((r1.deadline and r2.deadline and r1.deadline.lower() != r2.deadline.lower())
                         or (r1.frequency and r2.frequency and r1.frequency.lower() != r2.frequency.lower()))
                ):
                    add_dep(
                        RequirementDependency(
                            source_requirement_id=r1.requirement_id,
                            target_requirement_id=r2.requirement_id,
                            relationship_type=DependencyRelationType.MODIFIES,
                            evidence=f"{r1.requirement_text} -> specializes {r2.requirement_text}",
                            source_fragment_id=r1_src_frag,
                            confidence=0.82,
                            review_required=False,
                            explanation=f"{r1.requirement_id} is a specialized requirement refining general rule {r2.requirement_id}.",
                        )
                    )

                # 6. Canonical PREREQUISITE_OF via explicit section reference or prerequisite cue
                if (ref_secs & r2_secs and r2.modality == ModalityType.MANDATORY
                        and re.search(r"\b(?:after|following|requires?|in accordance with|subject to|"
                                      r"dependent on|conditional on)\b[^.;]*\b(?:section|clause|article)\s+\d",
                                      r1.requirement_text, re.I)):
                    add_dep(
                        RequirementDependency(
                            source_requirement_id=r2.requirement_id,
                            target_requirement_id=r1.requirement_id,
                            relationship_type=DependencyRelationType.PREREQUISITE_OF,
                            evidence=r1.requirement_text,
                            source_fragment_id=r1_src_frag,
                            confidence=0.85,
                            review_required=False,
                            explanation=f"{r2.requirement_id} is referenced as a prerequisite by {r1.requirement_id} (Section {', '.join(sorted(ref_secs & r2_secs))}).",
                        )
                    )
                elif (r1.dependency and re.match(r"^(?:only )?(?:after|following|upon completion of)\b", r1.dependency, re.I)
                      and r2.modality == ModalityType.MANDATORY and len(shared_domain) >= 2):
                    # Check if r2's action or approval satisfies r1's dependency/prerequisite text
                    dep_text = (r1.dependency or r1.requirement_text).lower()
                    r2_action_tokens = _tokens(r2.action or "")
                    action_hits = r2_action_tokens & _tokens(dep_text)
                    if not action_hits and _passive_prerequisite(dep_text, r2):
                        action_hits = {r2.action_lemma}
                    if (action_hits and t2_scope - GENERIC_POLICY_TOKENS
                            and t2_scope <= _tokens(dep_text)
                            and not re.search(r"\b(?:or|and)\b", r2.action_lemma or "", re.I)):
                        conf = round(min(0.60 + 0.08 * len(shared_domain), 0.90), 3)
                        add_dep(
                            RequirementDependency(
                                source_requirement_id=r2.requirement_id,
                                target_requirement_id=r1.requirement_id,
                                relationship_type=DependencyRelationType.PREREQUISITE_OF,
                                evidence=r1.requirement_text,
                                source_fragment_id=r1_src_frag,
                                confidence=conf,
                                review_required=conf < 0.65,
                                explanation=f"{r2.requirement_id} is a prerequisite of {r1.requirement_id} ({', '.join(sorted(action_hits))}).",
                            )
                        )
                elif (r2.modality == ModalityType.MANDATORY
                      and APPROVAL_ACTION_RE.search(r2.action or "")
                      and APPROVAL_ACTION_RE.search(r1.requirement_text)
                      and not APPROVAL_ACTION_RE.search(r1.action or "")):
                    # r2 is an approval obligation for a target (e.g. emergency access exceptions)
                    # that r1 requires to be in an "approved" state before exercising.
                    r2_scope_tokens = _tokens(r2.scope or "")
                    if len(r2_scope_tokens) >= 2 and r2_scope_tokens <= t1_full:
                        conf = round(min(0.65 + 0.08 * len(r2_scope_tokens & t1_full), 0.90), 3)
                        add_dep(
                            RequirementDependency(
                                source_requirement_id=r2.requirement_id,
                                target_requirement_id=r1.requirement_id,
                                relationship_type=DependencyRelationType.PREREQUISITE_OF,
                                evidence=f"{r2.requirement_text} -> enables {r1.requirement_text}",
                                source_fragment_id=r2.source_fragments[0].fragment_id if r2.source_fragments else None,
                                confidence=conf,
                                review_required=False,
                                explanation=f"{r2.requirement_id} provides the required approval prerequisite for {r1.requirement_id} ({', '.join(sorted(r2_scope_tokens & t1_full))}).",
                            )
                        )

        # Edges established by Stage D structure (explicit references, derived objects) - high confidence,
        # independent of any word overlap between requirement texts.
        for src_id, tgt_id, kind, why in structural_links or []:
            if src_id in req_map and tgt_id in req_map:
                src_r = req_map[src_id]
                add_dep(RequirementDependency(
                    source_requirement_id=src_id, target_requirement_id=tgt_id,
                    relationship_type=DependencyRelationType(kind),
                    evidence=src_r.original_requirement_text or src_r.requirement_text,
                    source_fragment_id=src_r.source_fragments[0].fragment_id if src_r.source_fragments else None,
                    confidence=0.9, review_required=False, explanation=why))

        for candidate in self._conditional_candidates(requirements):
            add_dep(candidate)

        rel_counts: Dict[str, int] = {}
        for d in dependencies:
            rel_counts[d.relationship_type.value] = rel_counts.get(d.relationship_type.value, 0) + 1
            src_r = req_map.get(d.source_requirement_id)
            tgt_r = req_map.get(d.target_requirement_id)
            if src_r is not None:
                src_r.related_requirements.append(
                    RelatedRequirementRef(
                        requirement_id=d.target_requirement_id,
                        relationship_type=d.relationship_type,
                        document_id=d.target_document_id,
                        document_name=d.target_document_name,
                        confidence=d.confidence,
                        explanation=d.explanation,
                    )
                )
            if tgt_r is not None:
                tgt_r.related_requirements.append(
                    RelatedRequirementRef(
                        requirement_id=d.source_requirement_id,
                        relationship_type=d.relationship_type,
                        document_id=d.source_document_id,
                        document_name=d.source_document_name,
                        confidence=d.confidence,
                        explanation=d.explanation,
                    )
                )

        stats = {
            "total_requirement_nodes": g.number_of_nodes(),
            "total_dependency_edges": g.number_of_edges(),
            "relationship_counts": rel_counts,
            "review_required_dependencies": sum(1 for d in dependencies if d.review_required),
        }
        return g, dependencies, stats
