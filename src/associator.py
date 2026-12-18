"""Stage D - cross-context association (fragment -> requirement assembly).

Instead of scoring every fragment pair with TF-IDF similarity, fragments are joined by **explicit,
explainable resolution rules**, applied in order of evidential strength:

1. *Explicit references*   "within the timelines in Table 1", "retained as per Section 8"
2. *Declared scope*        "The requirements in Sections 3 and 5 do not apply to ..."
3. *Table structure*       rows that instantiate an obligation, rows that supply parameters, notes under a table
4. *Anaphora*              "These reviews ...", "It must ...", "Break-glass accounts are exempt from this approval"
5. *Derived objects*       "The results / Access review records ... must be retained" -> the review activity
6. *Role assignment*       "The DBA is responsible for maintaining database backups" -> actor of the backup rule
7. *Definitions*           glossary terms used inside a requirement

The context graph produced by Stage C is used for section containment / table membership / reading order
(see :class:`ContextIndex`), so structure - not word overlap - decides what can be joined.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx

from .linguistics import concept_stem, content_stems, verb_lemma
from .models import (
    AssociationDecisionCategory as Cat,
    FragmentRelationship,
    FragmentRelationType as Rel,
    RequirementFragment,
    SourceFragmentRef,
)
from .taxonomy import DomainTaxonomy, EmbeddingProvider, default_banking_taxonomy

PARAM_KEYS = (
    "frequency", "deadline", "time_period", "retention_period", "retention_start_point", "approval_requirement",
    "evidence_requirement", "dependency", "purpose", "condition", "exception",
)
GENERIC_ACTIONS = {"maintain", "perform", "ensure", "manage", "operate", "execute", "conduct", "implement", "own", "oversee", "run", "carry out"}
CONTINUATION_WINDOW = 8
# Association rules in the order associate_detailed applies them. Each can be switched off for ablation.
RULES = (
    "table_donor", "table_lead", "activity_restatement", "checklist_summary", "table_row_host",
    "evidence_list", "named_exemption", "qualifier", "anaphora", "derived_object",
    "section_reference", "role_assignment", "definition", "semantic_relationship", "semantic_schedule",
)


def _to_source_ref(frag: RequirementFragment, attr: Optional[str] = None) -> SourceFragmentRef:
    return SourceFragmentRef(
        fragment_id=frag.fragment_id, text=frag.text, page=frag.page, section=frag.section_number or frag.section_id,
        section_title=frag.section_title, section_hierarchy=list(frag.section_hierarchy), document_id=frag.document_id,
        document_name=frag.document_name, block_id=frag.block_id, table_id=frag.table_id, row_index=frag.row_index,
        col_index=frag.col_index, attribute=attr or frag.primary_attribute.value,
    )


@dataclass
class AssociationCandidate:
    anchor_id: str
    fragment_id: str
    score: float
    reasons: List[str]
    relationship_type: Rel = Rel.SUPPORTS
    decision_category: Cat = Cat.CONTEXTUALLY_SUPPORTED
    evidence_type: Optional[str] = None
    semantic_relationship: Optional[str] = None
    guard_result: Optional[str] = None
    contradictory_signals: List[str] = field(default_factory=list)
    review_required: bool = False
    attrs: Optional[List[str]] = None  # whitelist of attributes the reconstructor may copy from this fragment
    inherit: List[str] = field(default_factory=list)  # attributes the *anchor* inherits from a context donor fragment
    flags: List[str] = field(default_factory=list)  # table_instance | derived_object | actor_inherited | role_assignment


def stems_of(f: RequirementFragment) -> Set[str]:
    a = f.attributes
    parts = [a.get("action", ""), a.get("object", ""), a.get("scope", "")]
    st = content_stems(" ".join(parts))
    if f.action_lemma:
        st.add(concept_stem(f.action_lemma))
    if a.get("approval_requirement"):
        st.add(concept_stem("approve"))
    if a.get("retention_period") or a.get("retention_reference"):
        st.add(concept_stem("retain"))
    if a.get("evidence_requirement"):
        st |= {concept_stem("evidence"), concept_stem("record")}
    return st


def _num(sec: Optional[str]) -> str:
    return (sec or "").strip().rstrip(".").lower()


class ContextIndex:
    """Structural lookups answered from the context graph (+ fragment metadata)."""

    def __init__(self, fragments: List[RequirementFragment], graph: Optional[nx.DiGraph]) -> None:
        self.frags = fragments
        self.by_id = {f.fragment_id: f for f in fragments}
        self.pos = {f.fragment_id: i for i, f in enumerate(fragments)}
        self.graph = graph

    def in_section(self, doc_id: Optional[str], sec: str) -> List[RequirementFragment]:
        """Fragments of section ``sec`` and all its sub-sections (3 -> 3, 3.1, 3.2 ...)."""
        sec = _num(sec)
        out = []
        for f in self.frags:
            if f.document_id != doc_id:
                continue
            n = _num(f.section_number)
            c = _num(f.clause_id)
            if n == sec or n.startswith(sec + ".") or c == sec or c.startswith(sec + "."):
                out.append(f)
        return out

    def clause(self, doc_id: Optional[str], cid: str) -> List[RequirementFragment]:
        cid = _num(cid)
        return [f for f in self.frags if f.document_id == doc_id and _num(f.clause_id) == cid]

    def table_rows(self, doc_id: Optional[str], num: str) -> List[RequirementFragment]:
        tid = f"tbl-{num}"
        return [f for f in self.frags if f.document_id == doc_id and f.table_id == tid and f.fragment_kind == "table_row"]


class CrossContextAssociator:
    def __init__(
        self,
        min_score: float = 0.38,
        embedding_provider: Optional[EmbeddingProvider] = None,
        enable_semantic_evidence: bool = True,
        enable_general_semantic: bool = True,
        taxonomy: Optional[DomainTaxonomy] = None,
        disabled_rules: Optional[Set[str]] = None,
    ) -> None:
        unknown = set(disabled_rules or ()) - set(RULES)
        if unknown:
            raise ValueError(f"Unknown association rules: {sorted(unknown)}")
        # Ablation only: every rule is on unless named here (see bench/rule_ablation.py).
        self.disabled_rules: Set[str] = set(disabled_rules or ())
        self.min_score = min_score
        self.embedding_provider = embedding_provider
        self.enable_semantic_evidence = enable_semantic_evidence
        self.enable_general_semantic = enable_general_semantic
        self.taxonomy = taxonomy or default_banking_taxonomy()
        self.last_relationships: List[FragmentRelationship] = []
        self.promoted_table_anchors: List[RequirementFragment] = []
        self.consolidated_anchor_ids: Set[str] = set()
        self.fragment_links: List[Tuple[str, str, str, str]] = []  # (source, target, kind, explanation)

    # ---------------------------------------------------------------- API
    def associate(self, fragments, graph):
        a, u, rels, promoted = self.associate_detailed(fragments, graph)
        self.last_relationships = rels
        self.promoted_table_anchors = promoted
        return a, u

    def associate_detailed(self, fragments: List[RequirementFragment], graph: Optional[nx.DiGraph] = None):
        if len({f.document_id for f in fragments}) > 1:
            raise ValueError("Fragment association requires a single document.")
        idx = ContextIndex(fragments, graph)
        self.consolidated_anchor_ids = set()
        self.fragment_links = []
        rels: List[FragmentRelationship] = []
        used: Set[str] = set()  # non-anchor fragments that found a home
        promoted: List[RequirementFragment] = []
        assoc: Dict[str, List[AssociationCandidate]] = {}

        anchors = [f for f in fragments if f.is_anchor]
        rows = [f for f in fragments if f.fragment_kind == "table_row"]
        off = self.disabled_rules

        def add(target: RequirementFragment, src: RequirementFragment, cand: AssociationCandidate, rel_review: bool = False, expl: str = "") -> None:
            assoc.setdefault(target.fragment_id, []).append(cand)
            rels.append(FragmentRelationship(
                source_fragment_id=src.fragment_id, target_fragment_id=target.fragment_id, relationship_type=cand.relationship_type,
                decision_category=cand.decision_category,
                evidence_type=cand.evidence_type,
                semantic_relationship=cand.semantic_relationship,
                guard_result=cand.guard_result,
                supporting_signals=list(cand.reasons),
                contradictory_signals=list(cand.contradictory_signals), confidence=round(cand.score, 3),
                source_document_id=src.document_id, target_document_id=target.document_id,
                source_reference=_to_source_ref(src), target_reference=_to_source_ref(target),
                review_required=cand.review_required or rel_review, resolved=cand.decision_category != Cat.INSUFFICIENT_EVIDENCE,
                explanation=expl or f"{src.fragment_id} -> {target.fragment_id}: {'; '.join(cand.reasons)}"))

        # ---- 1. table donors: obligations that point at a table and expect its rows as instances ----------
        promoted_ids: Set[str] = set()
        table_owner: Dict[Tuple[Optional[str], str], RequirementFragment] = {}
        for a in ([] if "table_donor" in off else anchors):
            for t in a.ref_targets:
                if not t.startswith("table:"):
                    continue
                num = t.split(":", 1)[1]
                trs = idx.table_rows(a.document_id, num)
                if not trs:
                    continue
                if self._is_table_donor(a, num):
                    self.consolidated_anchor_ids.add(a.fragment_id)
                    for r in trs:
                        if r.fragment_id in promoted_ids:
                            continue
                        promoted_ids.add(r.fragment_id)
                        promoted.append(r)
                        cand = AssociationCandidate(
                            anchor_id=r.fragment_id, fragment_id=a.fragment_id, score=0.92,
                            reasons=[f"explicit reference to Table {num}", "table row instantiates referenced obligation"],
                            relationship_type=Rel.REFERS_TO, decision_category=Cat.EXPLICITLY_SUPPORTED,
                            attrs=["actor", "modality", "condition", "exception", "dependency", "purpose", "approval_requirement", "evidence_requirement"],
                            inherit=["actor", "modality", "action", "object", "scope"], flags=["table_instance"])
                        add(r, a, cand)
                    table_owner[(a.document_id, num)] = a
                else:
                    # plain reference (e.g. "request an exception to Table 1"): keep as a typed link only
                    for r in trs:
                        self.fragment_links.append((a.fragment_id, r.fragment_id, "REFERS_TO", f"{a.fragment_id} refers to Table {num}"))

        # The lead supplies obligation strength only. Row values remain cell-sourced.
        leads = {(f.document_id, f.block_id): f for f in fragments if f.fragment_kind == "table_lead"}
        for row in ([] if "table_lead" in off else rows):
            lead = leads.get((row.document_id, row.lead_in_block_id))
            if not lead:
                continue
            used.add(lead.fragment_id)
            if row.attributes.get("modality", "unknown") != "unknown" or row.fragment_id in promoted_ids:
                continue
            promoted.append(row)
            promoted_ids.add(row.fragment_id)
            add(row, lead, AssociationCandidate(
                anchor_id=row.fragment_id, fragment_id=lead.fragment_id, score=0.95,
                reasons=["mandatory schedule introduced directly above this table"],
                relationship_type=Rel.SUPPORTS, decision_category=Cat.EXPLICITLY_SUPPORTED,
                evidence_type="STRUCTURAL", attrs=[], inherit=["modality"], flags=["table_lead"]))

            if row.attributes.get("matrix_kind") == "activity" and "activity_restatement" not in off:
                self._link_activity_restatements(row, anchors, assoc, add)

        # A checklist may summarize the policy in compact imperatives. Only
        # collapse unique, same-document matches in both directions.
        summaries = {}
        for row in ([] if "checklist_summary" in off else rows):
            if row.fragment_id not in promoted_ids:
                host = self._summary_host(row, anchors)
                if host:
                    summaries.setdefault(host.fragment_id, []).append(row)
        for host_id, matches in summaries.items():
            if len(matches) != 1:
                continue
            row = matches[0]
            host = idx.by_id[host_id]
            add(host, row, AssociationCandidate(
                anchor_id=host_id, fragment_id=row.fragment_id, score=0.9,
                reasons=["unique policy clause matching the control expectation and its qualifiers"],
                relationship_type=Rel.SUPPORTS, decision_category=Cat.CONTEXTUALLY_SUPPORTED,
                attrs=["source_identifier", "evidence_requirement"], flags=["control_summary"]))
            used.add(row.fragment_id)

        # ---- 2. remaining table rows: merge into a matching prose anchor, or stand alone -----------------
        for r in rows:
            if r.fragment_id in promoted_ids or r.fragment_id in used:
                continue
            if (not r.attributes.get("action") and not r.attributes.get("requirement_text")
                    and not any(r.attributes.get(k) for k in PARAM_KEYS)):
                continue
            # A separately identified control cannot be consumed as a parameter.
            standalone = r.attributes.get("source_identifier") or (
                r.attributes.get("retention_period") and r.attributes.get("retention_start_point")
                and r.attributes.get("object")
            )
            host = None if standalone or "table_row_host" in off else self._row_host(r, anchors, idx)
            if host is None and not standalone and not r.attributes.get("action") and not r.attributes.get("requirement_text"):
                # An unlinked parameter is not a control. Keep the source row available for review.
                r.review_reasons = list(dict.fromkeys(r.review_reasons + ["No governing obligation for table parameters."]))
                continue
            if host is not None:
                cand = AssociationCandidate(
                    anchor_id=host.fragment_id, fragment_id=r.fragment_id, score=0.88,
                    reasons=["table row describes the same control object", f"shared terms: {self._shared(r, host)}"],
                    relationship_type=Rel.SUPPORTS, decision_category=Cat.CONTEXTUALLY_SUPPORTED,
                    attrs=[k for k in PARAM_KEYS + ("actor",) if r.attributes.get(k)])
                add(host, r, cand)
                used.add(r.fragment_id)
            else:
                promoted_ids.add(r.fragment_id)
                promoted.append(r)

        # ---- 3. qualifiers / exceptions / notes ----------------------------------------------------------
        # Evidence bullets attach only to the obligation in their explicit list lead-in block.
        for item in fragments:
            if item.fragment_kind != "evidence_item" or not item.lead_in_block_id or "evidence_list" in off:
                continue
            hosts = [
                a for a in anchors
                if a.document_id == item.document_id and a.block_id == item.lead_in_block_id
                and a.evidence_list_parent
            ]
            for host in hosts:
                cand = AssociationCandidate(
                    anchor_id=host.fragment_id, fragment_id=item.fragment_id, score=1.0,
                    reasons=[f"evidence item explicitly belongs to list lead-in {item.lead_in_block_id}"],
                    relationship_type=Rel.SUPPORTS, decision_category=Cat.EXPLICITLY_SUPPORTED,
                    attrs=["evidence_items"],
                )
                add(host, item, cand)
                used.add(item.fragment_id)

        for f in fragments:
            # A separately numbered exemption remains an obligation of its
            # own. Link each named activity only when its target is unique.
            if f.is_anchor and f.is_exception and f.exempt_from:
                if "named_exemption" in off:
                    continue
                for activity in re.split(r"\s+(?:and|or)\s+|,\s*", f.exempt_from.rstrip("."), flags=re.I):
                    targets = [a for a in anchors if a is not f and not a.is_exception
                               and a.fragment_id not in self.consolidated_anchor_ids
                               and self._matches_exemption(activity, a)]
                    if len(targets) != 1:
                        f.review_reasons.append(f"Check exemption scope for '{activity}' ({len(targets)} targets).")
                        continue
                    target = targets[0]
                    why = f"Named exemption for {activity} matches one activity in this document"
                    add(target, f, AssociationCandidate(
                        anchor_id=target.fragment_id, fragment_id=f.fragment_id, score=0.87,
                        reasons=[why], relationship_type=Rel.EXCEPTION_TO,
                        decision_category=Cat.CONTEXTUALLY_SUPPORTED, attrs=["exception"],
                        flags=["named_exemption"]))
                    self.fragment_links.append((f.fragment_id, target.fragment_id, "EXCEPTION_TO", why))
                continue
            if f.is_anchor or f.fragment_kind not in ("exception", "qualifier") or "qualifier" in off:
                continue
            if f.attributes.get("schedule_activity"):
                # A named activity can refer to an entirely different section.
                # Do not attach its frequency by proximity.
                continue
            targets, reasons, cat = self._resolve_qualifier(f, anchors, rows, idx, promoted_ids, assoc)
            attr = "exception" if f.fragment_kind == "exception" else "condition"
            allowed = [k for k in PARAM_KEYS if f.attributes.get(k)] or [attr]
            for t in targets:
                weak = "lexical" in " ".join(reasons)
                ev_t = "WORD_OVERLAP" if weak else ("EXPLICIT_REFERENCE" if cat == Cat.EXPLICITLY_SUPPORTED else "STRUCTURAL")
                cand = AssociationCandidate(
                    anchor_id=t.fragment_id, fragment_id=f.fragment_id, score=0.9 if cat == Cat.EXPLICITLY_SUPPORTED else (0.49 if weak else 0.75),
                    reasons=reasons, relationship_type=Rel.EXCEPTION_TO if attr == "exception" else Rel.QUALIFIES,
                    decision_category=cat, evidence_type=ev_t, attrs=allowed,
                    contradictory_signals=["weak lexical association (shared terms only); verify"] if weak else [])
                add(t, f, cand)
                used.add(f.fragment_id)

        # ---- 4. continuations (anaphora) ------------------------------------------------------------------
        for f in fragments:
            if f.fragment_kind != "continuation" or "anaphora" in off:
                continue
            host, score, why = self._resolve_anaphor(f, anchors, idx)
            if host is None:
                continue
            cand = AssociationCandidate(
                anchor_id=host.fragment_id, fragment_id=f.fragment_id, score=score, reasons=why,
                relationship_type=Rel.CONTINUES, decision_category=Cat.CONTEXTUALLY_SUPPORTED,
                flags=["supporting_clause"] if f.action_lemma in {"include", "specify", "contain", "explain", "describe"} else [],
                attrs=[k for k in PARAM_KEYS if f.attributes.get(k)])
            add(host, f, cand)
            used.add(f.fragment_id)

        # ---- 5. derived objects (results / records / approvals of an activity) ------------------------------
        for f in ([] if "derived_object" in off else anchors):
            if f.fragment_id in self.consolidated_anchor_ids or f.fragment_id in used:
                continue
            if f.evidence_list_parent:
                continue
            if f.action_class not in ("retention", "evidence", "disposal", "notification") or f.attributes.get("actor"):
                continue
            host, score, why = self._resolve_derived(f, anchors, idx)
            if host is None:
                continue
            inherit = [] if f.derived_stems else ["actor", "scope"]
            cand = AssociationCandidate(
                anchor_id=f.fragment_id, fragment_id=host.fragment_id, score=score, reasons=why,
                relationship_type=Rel.CONTINUES, decision_category=Cat.CONTEXTUALLY_SUPPORTED,
                contradictory_signals=[], review_required=bool(inherit and host.attributes.get("actor")),
                attrs=[], inherit=inherit, flags=["derived_object", "actor_inherited"] if (inherit and host.attributes.get("actor")) else ["derived_object"])
            add(f, host, cand)
            self.fragment_links.append((f.fragment_id, host.fragment_id, "DERIVED_FROM", "; ".join(why)))

        # ---- 6. explicit references to other sections (retention "as per Section 8", deadlines "per Section 5") ----
        for f in anchors:
            if f.fragment_id in self.consolidated_anchor_ids:
                continue
            for t in f.ref_targets:
                if not t.startswith("section:"):
                    continue
                sec = t.split(":", 1)[1]
                needs_ret = (bool(f.attributes.get("retention_reference")) and not f.attributes.get("retention_period")
                             and "section_reference" not in off)
                if not needs_ret:
                    self.fragment_links.append((f.fragment_id, "section:" + sec, "REFERS_TO", f"{f.fragment_id} cites Section {sec}"))
                    continue
                cands = [g for g in idx.in_section(f.document_id, sec) if g.action_class == "retention" and g.attributes.get("retention_period") and g.fragment_id != f.fragment_id]
                best, why = self._pick_specific(f, cands)
                if best is None:
                    continue
                for tgt in ([f] if f.fragment_id not in assoc or True else []):
                    cand = AssociationCandidate(
                        anchor_id=f.fragment_id, fragment_id=best.fragment_id, score=0.85, reasons=[f"explicit reference to Section {sec}"] + why,
                        relationship_type=Rel.REFERS_TO, decision_category=Cat.EXPLICITLY_SUPPORTED,
                        attrs=["retention_period", "retention_start_point"], flags=["reference_parameter"])
                    add(f, best, cand)

        # ---- 7. role assignments (actor stated in another sentence / document) ---------------------------------
        if "role_assignment" not in off:
            self._role_assignments(anchors, assoc, rels, add, idx)

        # ---- 8. definitions ------------------------------------------------------------------------------------
        defs = [f for f in fragments if f.fragment_kind == "definition"]
        for d in defs:
            term = (d.definition_term or "").lower()
            if not term:
                continue
            for a in ([] if "definition" in off else anchors):
                if a.document_id != d.document_id or a.fragment_id in self.consolidated_anchor_ids:
                    continue
                hay = " ".join([a.text] + [str(v) for v in a.attributes.values()]).lower()
                if term in hay:
                    add(a, d, AssociationCandidate(anchor_id=a.fragment_id, fragment_id=d.fragment_id, score=0.9, reasons=[f"term '{d.definition_term}' defined in {d.clause_id or d.section_number}"],
                                                   relationship_type=Rel.SUPPORTS, decision_category=Cat.EXPLICITLY_SUPPORTED, attrs=["definition"]))
                    used.add(d.fragment_id)
            used.add(d.fragment_id)  # definitions are reference material, never "unresolved"

        # ---- 9. semantic relationship evidence (below defined-term/structural, above word-overlap <0.5) ----
        if self.enable_semantic_evidence and "semantic_relationship" not in off:
            linked_pairs = {(r.source_fragment_id, r.target_fragment_id) for r in rels}
            linked_pairs |= {(r.target_fragment_id, r.source_fragment_id) for r in rels}
            for f in fragments:
                if f.attributes.get("schedule_activity") or (f.exempt_from and not f.is_anchor):
                    continue
                if f.fragment_kind in ("table_row", "definition") or f.evidence_list_parent:
                    continue
                if not f.is_anchor and f.fragment_id in used:
                    continue
                if f.fragment_id in self.consolidated_anchor_ids:
                    continue
                if f.is_anchor and any(f.fragment_id in p for p in linked_pairs):
                    continue
                host, sem_score, sem_rel, sem_reasons, guard_res = self._resolve_semantic_relationship(f, anchors)
                if host is None:
                    continue
                if (f.fragment_id, host.fragment_id) in linked_pairs:
                    continue
                cand = AssociationCandidate(
                    anchor_id=host.fragment_id,
                    fragment_id=f.fragment_id,
                    score=sem_score,
                    reasons=sem_reasons,
                    relationship_type=Rel.SUPPORTS,
                    decision_category=Cat.CONTEXTUALLY_SUPPORTED,
                    evidence_type="SEMANTIC_RELATIONSHIP",
                    semantic_relationship=sem_rel,
                    guard_result=guard_res,
                    attrs=[k for k in PARAM_KEYS if f.attributes.get(k)] if not f.is_anchor else [],
                    flags=["semantic_relationship"],
                )
                expl_txt = f"Semantic relationship ({sem_rel}): {f.fragment_id} -> {host.fragment_id}; guard={guard_res}"
                if f.is_anchor:
                    rels.append(FragmentRelationship(
                        source_fragment_id=f.fragment_id,
                        target_fragment_id=host.fragment_id,
                        relationship_type=cand.relationship_type,
                        decision_category=cand.decision_category,
                        evidence_type="SEMANTIC_RELATIONSHIP",
                        semantic_relationship=sem_rel,
                        guard_result=guard_res,
                        supporting_signals=list(cand.reasons),
                        contradictory_signals=[],
                        confidence=round(cand.score, 3),
                        source_document_id=f.document_id,
                        target_document_id=host.document_id,
                        source_reference=_to_source_ref(f),
                        target_reference=_to_source_ref(host),
                        review_required=False,
                        resolved=True,
                        explanation=expl_txt,
                    ))
                else:
                    add(host, f, cand, expl=expl_txt)
                    used.add(f.fragment_id)
                self.fragment_links.append((f.fragment_id, host.fragment_id, "SEMANTIC_RELATIONSHIP", f"{sem_rel}: {'; '.join(sem_reasons)}"))

        # a continuation that found no antecedent still states an obligation: keep it as a (review-flagged) requirement
        for f in fragments:
            if f.fragment_kind == "continuation" and f.fragment_id not in used and f.fragment_id not in promoted_ids:
                promoted_ids.add(f.fragment_id)
                promoted.append(f)
                used.add(f.fragment_id)

        # ---- unresolved: dependent fragments nobody claimed ------------------------------------------------------
        unresolved: List[RequirementFragment] = []
        pending = []
        for f in fragments:
            if f.is_anchor or f.fragment_kind == "definition":
                continue
            if f.fragment_kind == "table_row" and f.fragment_id in promoted_ids:
                continue
            if f.fragment_id in used:
                continue
            pending.append((f, self._retrieve_support(f, anchors)))

        # Resolve competing schedules together, independent of source order.
        claims = Counter(ps[0].target_fragment_id for f, ps in pending
                         if ps and f.attributes.get("frequency"))
        for f, proposals in pending:
            if proposals and f.attributes.get("schedule_activity") and "semantic_schedule" not in off:
                top = proposals[0]
                host = idx.by_id[top.target_fragment_id]
                if claims[host.fragment_id] > 1:
                    top.contradictory_signals.append("Multiple schedules target this obligation")
                if (len(proposals) == 1 and not top.contradictory_signals
                        and top.semantic_similarity >= 0.55
                        and not assoc.get(host.fragment_id)
                        and self._same_activity(f, host)):
                    top.resolved = True
                    top.review_required = False
                    top.decision_category = Cat.CONTEXTUALLY_SUPPORTED
                    top.evidence_type = "SEMANTIC_SCHEDULE"
                    top.confidence = top.semantic_similarity
                    top.explanation = (f"Applied {f.attributes['frequency']} from {f.fragment_id}. "
                                       "One compatible activity matched both action and object.")
                    assoc.setdefault(host.fragment_id, []).append(AssociationCandidate(
                        anchor_id=host.fragment_id, fragment_id=f.fragment_id, score=top.confidence,
                        reasons=[top.explanation], relationship_type=Rel.QUALIFIES,
                        attrs=["frequency"], flags=["semantic_schedule"]))
                    rels.append(top)
                    continue
            unresolved.append(f)
            if proposals:
                rels.extend(proposals)
                continue
            rels.append(FragmentRelationship(
                source_fragment_id=f.fragment_id, target_fragment_id=f.fragment_id, relationship_type=Rel.INDEPENDENT_OF,
                decision_category=Cat.INSUFFICIENT_EVIDENCE, supporting_signals=[], contradictory_signals=["no antecedent could be resolved"],
                confidence=0.0, source_document_id=f.document_id, target_document_id=f.document_id, source_reference=_to_source_ref(f),
                review_required=True, resolved=False, explanation=f"{f.fragment_id} ({f.fragment_kind}) has no resolvable antecedent."))

        for a in anchors:
            assoc.setdefault(a.fragment_id, assoc.get(a.fragment_id, []))
        for r in promoted:
            assoc.setdefault(r.fragment_id, [])
        return assoc, unresolved, rels, promoted

    @staticmethod
    def _same_activity(fragment, anchor):
        """Require an unqualified mandatory duty and exact normalized activity."""
        attrs = anchor.attributes
        if attrs.get("modality") != "must" or any(attrs.get(k) for k in PARAM_KEYS):
            return False
        if not re.search(r"\b(?:schedule|calendar|frequencies)\b", fragment.section_title or "", re.I):
            return False
        aliases = {"assessment": "evaluate", "assess": "evaluate", "evaluation": "evaluate",
                   "vendor": "supplier", "testing": "test", "inspection": "inspect",
                   "verification": "verify", "reconciliation": "reconcile"}

        def terms(text):
            words = re.findall(r"[\w-]+", text.casefold())
            tokens = []
            for word in words:
                if word in {"the", "a", "an"}:
                    continue
                if word.endswith("s") and not word.endswith("ss"):
                    word = word[:-1]
                tokens.append(aliases.get(word, word))
            return tokens

        action = terms(anchor.action_lemma or "")
        obj = terms(attrs.get("object", ""))
        topic = terms(fragment.attributes["schedule_activity"])
        if len(action) != 1 or not obj or not topic:
            return False
        if topic[-1] == action[0]:
            topic.pop()
        elif topic[0] == action[0]:
            topic.pop(0)
        else:
            return False
        if obj == ["third-party", "supplier"] and topic == ["supplier"]:
            return True
        return obj == topic

    def _retrieve_support(self, fragment, anchors):
        """Search the whole document for unclaimed qualifiers, outside lexical rules.

        Keep suggestions out of assoc, fragment_links and the resolved graph.
        Similarity alone cannot establish which obligation a qualifier governs.
        """
        if (not self.enable_semantic_evidence or not self.embedding_provider or not fragment.document_id
                or fragment.fragment_kind not in {"qualifier", "exception"}
                or fragment.table_id or fragment.ref_targets or fragment.scope_ref_targets
                or fragment.lead_in_block_id or fragment.evidence_list_parent):
            return []
        fields = [k for k in PARAM_KEYS if fragment.attributes.get(k)]
        if not fields:
            return []
        query = fragment.attributes.get("schedule_activity") or fragment.text
        if len(content_stems(query, {"days", "months", "years", "within", "every"})) < 2:
            return []
        ranked = []
        for anchor in anchors:
            if (anchor.document_id != fragment.document_id or anchor.fragment_kind != "obligation"
                    or anchor.fragment_id in self.consolidated_anchor_ids or anchor.is_exception
                    or anchor.evidence_list_parent or anchor.table_id
                    or not self._consistency_guard(fragment, anchor)[0]):
                continue
            try:
                score = self.embedding_provider.similarity(query, anchor.text)
                basis = "anchor sentence"
                # The responsible role can dominate short schedule descriptions.
                # Also compare a multi-word object while preserving the full citation.
                obj = anchor.attributes.get("object", "")
                if fragment.attributes.get("schedule_activity") and len(content_stems(obj)) >= 2:
                    object_score = self.embedding_provider.similarity(query, obj)
                    if object_score > score:
                        # A weak noun-only match may connect different activities
                        # in a common domain. Require the predicate to agree too.
                        if object_score < 0.40 and score < 0.35:
                            action = anchor.action_lemma or anchor.attributes.get("action")
                            if not action or self.embedding_provider.similarity(query, f"{action} {obj}") < 0.35:
                                continue
                        score, basis = object_score, f"anchor object '{obj}'"
            except Exception:
                return []
            if 0.35 <= score <= 1:
                ranked.append((score, anchor, basis))
        ranked.sort(key=lambda item: (-item[0], item[1].fragment_id))
        proposals = []
        for rank, (score, anchor, basis) in enumerate(ranked[:3], 1):
            warnings = []
            if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.08:
                warnings.append("Similar scores for multiple anchors")
            if score < 0.5:
                warnings.append("Weak semantic match")
            for key in fields:
                if anchor.attributes.get(key):
                    warnings.append(f"Anchor already states {key}")
            proposals.append(FragmentRelationship(
                source_fragment_id=fragment.fragment_id, target_fragment_id=anchor.fragment_id,
                source_document_id=fragment.document_id, target_document_id=anchor.document_id,
                source_reference=_to_source_ref(fragment), target_reference=_to_source_ref(anchor),
                relationship_type=Rel.EXCEPTION_TO if fragment.is_exception else Rel.QUALIFIES,
                evidence_type="SEMANTIC_RETRIEVAL", decision_category=Cat.INSUFFICIENT_EVIDENCE,
                retrieval_rank=rank, semantic_similarity=round(score, 4), guard_result="passed",
                supporting_signals=fields, contradictory_signals=warnings,
                review_required=True, resolved=False,
                explanation=f"Compared '{query}' with the {basis}. Confirm the action and scope."))
        return proposals

    def requirement_links(self, frag_to_req: Dict[str, str], fragments: List[RequirementFragment]) -> List[Tuple[str, str, str, str]]:
        """Translate fragment-level structural links into requirement-level (source, target, type, explanation)."""
        by_id = {f.fragment_id: f for f in fragments}
        out: List[Tuple[str, str, str, str]] = []
        for src, tgt, kind, why in self.fragment_links:
            s_req, t_req = frag_to_req.get(src), frag_to_req.get(tgt)
            if not s_req or not t_req or s_req == t_req:
                continue
            sf = by_id.get(src)
            if kind == "EXCEPTION_TO":
                out.append((s_req, t_req, kind, why))
            elif kind == "DERIVED_FROM":
                # Shared topics alone do not establish an ordering constraint.
                parent = by_id[tgt]
                explicit = not sf.derived_stems or concept_stem(parent.action_lemma or "") in sf.derived_stems
                out.append((t_req, s_req, "PREREQUISITE_OF" if explicit else "RELATED_TO", why))
            elif kind == "REFERS_TO":
                is_exc = bool(sf and (concept_stem("exception") in stems_of(sf) or (sf.action_lemma or "") == "request" and "except" in " ".join(stems_of(sf))))
                out.append((s_req, t_req, "EXCEPTION_TO" if is_exc else "RELATED_TO", why))
            elif kind == "SEMANTIC_RELATIONSHIP":
                out.append((t_req, s_req, "RELATED_TO", f"semantic relationship: {why}"))
        return out

    # ---------------------------------------------------------------- rules
    @staticmethod
    def _matches_exemption(activity, anchor):
        action = (anchor.action_lemma or "").casefold()
        term = activity.casefold().strip()
        named = re.fullmatch(r"(\w+) of (?:the )?(.+)", term)
        if named:
            obj = re.sub(r"^the ", "", anchor.attributes.get("object", "").casefold())
            return concept_stem(named[1]) == concept_stem(action) and named[2] == obj
        if term in {"archive", "archival", "archiving"}:
            return action == "archive" or (action in {"move", "transfer"} and
                bool(re.search(r"\b(?:to|into)\b[^.;]*\barchiv(?:e|al)\b", anchor.text, re.I)))
        if term in {"deletion", "source deletion"}:
            return action == "delete" and (term == "deletion" or
                bool(re.search(r"\bsource\b", anchor.attributes.get("object", ""), re.I)))
        return bool(action and concept_stem(term) == concept_stem(action))

    @staticmethod
    def _is_table_donor(a: RequirementFragment, num: str) -> bool:
        pat = re.compile(rf"\btable\s+{num}\b", re.I)
        if a.wrapper_donor:
            return True
        for k in ("deadline", "frequency", "retention_period", "time_period", "object", "scope", "condition"):
            if pat.search(a.attributes.get(k, "")):
                return True
        return False

    @staticmethod
    def _shared(a: RequirementFragment, b: RequirementFragment) -> str:
        return ", ".join(sorted(stems_of(a) & stems_of(b))[:4])

    def _link_activity_restatements(self, row, anchors, assoc, add):
        """Absorb a prose schedule only when its activity, scope and timing are covered."""
        def cadence(value):
            value = re.sub(r"^(?:at least )?(?:once )?", "", value.casefold())
            return re.sub(r"^every (?:calendar )?(month|year|quarter)$",
                          lambda m: {"month": "monthly", "year": "annually", "quarter": "quarterly"}[m[1]], value)

        attrs = row.attributes
        extra = attrs.get("condition", "")
        for a in anchors:
            fields = a.attributes
            if (a.document_id != row.document_id or a.section_id != row.section_id
                    or a.fragment_id in self.consolidated_anchor_ids or assoc.get(a.fragment_id)
                    or fields.get("actor") != attrs.get("actor") or fields.get("modality") != "must"
                    or a.clause_id or any(fields.get(k) for k in ("exception", "deadline", "approval_requirement",
                                                                  "evidence_requirement", "retention_period"))):
                continue
            obj = fields.get("object", "")
            freq = cadence(fields.get("frequency", ""))
            same = (a.action_lemma in {"perform", "conduct", "execute"}
                    and content_stems(obj) == content_stems(attrs["object"])
                    and freq == cadence(attrs["frequency"]) and not fields.get("condition"))
            # A narrower schedule is supported only by an explicit conditional interval
            # in this row, never by a match on the interval alone.
            scope = content_stems(obj)
            scope -= {"asset", "servic", "bank", "support", "supporting", "banking"}
            extra_terms = content_stems(extra.replace("-service", " service"))
            narrower = (a.action_lemma and concept_stem(a.action_lemma) in content_stems(attrs["object"])
                        and freq and extra.casefold().startswith(freq + " for ")
                        and scope and scope <= extra_terms and not fields.get("condition"))
            if same or narrower:
                self.consolidated_anchor_ids.add(a.fragment_id)
                add(row, a, AssociationCandidate(
                    anchor_id=row.fragment_id, fragment_id=a.fragment_id, score=0.94,
                    reasons=["same activity and covered schedule in this section"],
                    relationship_type=Rel.SUPPORTS, decision_category=Cat.CONTEXTUALLY_SUPPORTED,
                    attrs=[], flags=["schedule_condition" if narrower else "schedule_frequency"]))

    def _summary_host(self, row, anchors):
        attrs = row.attributes
        if not all(attrs.get(k) for k in ("source_identifier", "requirement_text", "evidence_requirement")):
            return None
        if attrs.get("modality") != "unknown" or any(attrs.get(k) for k in (
                "condition", "exception", "actor", "frequency", "deadline", "retention_start_point")):
            return None

        def terms(text):
            numbers = "zero one two three four five six seven eight nine ten eleven twelve".split()
            text = re.sub(r"\b\d+\b", lambda m: numbers[int(m[0])] if len(m[0]) <= 2 and int(m[0]) < len(numbers)
                          else m[0], text.casefold())
            return content_stems(text) | set(re.findall(r"\d+", text))

        wanted = terms(attrs["requirement_text"])
        if len(wanted) < 3:
            return None
        matches = []
        for anchor in anchors:
            if (anchor.document_id != row.document_id or anchor.fragment_kind != "obligation"
                    or anchor.attributes.get("source_identifier") or anchor.attributes.get("modality") != "must"
                    or anchor.sentence_group):
                continue
            text = anchor.attributes.get("clause_text", anchor.text)
            actual = terms(text)
            if attrs.get("retention_period") and terms(attrs["retention_period"]) != terms(
                    anchor.attributes.get("retention_period", "")):
                continue
            # Eligibility may be stated as reaching a threshold in the detailed clause.
            if re.search(r"\breach(?:ing|ed|es)?\b[^.;]*\bthreshold\b", text, re.I):
                actual.add(concept_stem("eligible"))
            if wanted <= actual and anchor.fragment_id not in self.consolidated_anchor_ids:
                matches.append(anchor)
        return matches[0] if len(matches) == 1 else None

    def _row_host(self, row: RequirementFragment, anchors: List[RequirementFragment], idx: ContextIndex) -> Optional[RequirementFragment]:
        """A prose obligation in the same section whose object is the thing the row parameterises."""
        row_terms = content_stems(" ".join([row.attributes.get("object", ""), row.attributes.get("action", "")]))
        if not row_terms:
            return None
        best, best_score = None, 0.0
        for a in anchors:
            if a.document_id != row.document_id or a.section_id != row.section_id or a.fragment_kind == "table_row":
                continue
            if a.fragment_id in self.consolidated_anchor_ids:
                continue
            obj_terms = content_stems(" ".join([a.attributes.get("object", ""), a.attributes.get("scope", "")]))
            if not obj_terms:
                continue
            shared = row_terms & obj_terms
            score = len(shared) / max(min(len(row_terms), len(obj_terms)), 1)
            if shared and score >= 0.99 and (len(shared) >= 2 or len(row_terms) == 1 or len(obj_terms) == 1):
                if score > best_score:
                    best, best_score = a, score
        return best

    def _nearest_anchor(self, f: RequirementFragment, anchors: List[RequirementFragment], idx: ContextIndex, same_section: bool = True) -> Optional[RequirementFragment]:
        fp = idx.pos[f.fragment_id]
        cands = [a for a in anchors if idx.pos[a.fragment_id] < fp and a.document_id == f.document_id and a.fragment_kind != "table_row"
                 and (not same_section or a.section_id == f.section_id)]
        # table-instantiating donors count as anchors for adjacency purposes
        return max(cands, key=lambda a: idx.pos[a.fragment_id]) if cands else None

    def _resolve_qualifier(self, f, anchors, rows, idx, promoted_ids, assoc) -> Tuple[List[RequirementFragment], List[str], Cat]:
        # (a) explicit scope: "The requirements in Sections 3 and 5 do not apply to ..."
        if f.scope_ref_targets:
            tg: List[RequirementFragment] = []
            for t in f.scope_ref_targets:
                kind, ident = t.split(":", 1)
                if kind == "section":
                    tg += [a for a in anchors if a in idx.in_section(f.document_id, ident)]
                    tg += [r for r in rows if r.fragment_id in promoted_ids and r in idx.in_section(f.document_id, ident)]
            # donors consolidated into rows: qualify the rows they spawned
            tg = [t for t in tg if t.fragment_id not in self.consolidated_anchor_ids]
            tg = list({t.fragment_id: t for t in tg}.values())
            if tg:
                return tg, [f"declared scope: {', '.join(f.scope_ref_targets)}"], Cat.EXPLICITLY_SUPPORTED
        # (b) note under a table / qualifier inside a table section
        if f.table_id:
            tg = [r for r in rows if r.table_id == f.table_id and r.document_id == f.document_id]
            hosts = []
            for r in tg:
                if r.fragment_id in promoted_ids:
                    hosts.append(r)
                else:
                    for aid, cl in assoc.items():
                        if any(c.fragment_id == r.fragment_id for c in cl):
                            hosts.append(idx.by_id[aid])
            hosts = list({h.fragment_id: h for h in hosts}.values())
            if hosts:
                return hosts, [f"note attached to {f.table_id}"], Cat.EXPLICITLY_SUPPORTED
        # (b2) a supporting statement names what it qualifies ("never eligible for disposition",
        #      "No exception can ..."): the host is the rule whose object is that thing.
        term = f.attributes.get("qualifies_term")
        if term:
            hosts = self._object_head_matches(term, f, anchors)
            if hosts:
                return hosts, [f"qualifies the rule about '{term}'"], Cat.CONTEXTUALLY_SUPPORTED
            return [], [], Cat.INSUFFICIENT_EVIDENCE
        # (c) anaphoric: "exempt from this approval" -> activity whose stems match
        nouns = [a.split(":", 1)[1] for a in f.anaphors if a.startswith("demonstrative:") and a.split(":", 1)[1]]
        if nouns:
            host = self._match_noun(nouns[0], f, anchors, idx)
            if host is not None:
                return [host], [f"anaphor '{nouns[0]}' resolved to {host.fragment_id}"], Cat.CONTEXTUALLY_SUPPORTED
        # (d) content-based: exemption target ("excluded from deletion") named in an anchor of this section
        if f.exempt_from:
            st = content_stems(f.exempt_from)
            # A fully named exemption can span sections. Prefer the single
            # parameterized rule to a repeated statement of responsibility.
            exact = [a for a in anchors if a.document_id == f.document_id
                     and a.fragment_id not in self.consolidated_anchor_ids
                     and a.attributes.get("object", "").casefold() == f.exempt_from.casefold()]
            named_action = re.fullmatch(r"(\w+)\s+of\s+(?:the\s+)?(.+)", f.exempt_from, re.I)
            if named_action:
                exact = [a for a in anchors if a.document_id == f.document_id
                         and a.fragment_id not in self.consolidated_anchor_ids
                         and self._matches_exemption(f.exempt_from, a)]
                if not exact or len({a.attributes.get("actor") for a in exact if a.attributes.get("actor")}) > 1:
                    return [], [], Cat.INSUFFICIENT_EVIDENCE
            if len(st) >= 2 and exact:
                scheduled = [a for a in exact if a.attributes.get("frequency") or a.attributes.get("deadline")]
                if len(scheduled) == 1 and len({a.action_lemma for a in exact}) == 1:
                    exact = scheduled
                if len(exact) == 1:
                    return exact, [f"exact exemption target '{f.exempt_from}'"], Cat.CONTEXTUALLY_SUPPORTED
            if named_action:
                return [], [], Cat.INSUFFICIENT_EVIDENCE
            hosts = [a for a in anchors if a.document_id == f.document_id and a.section_id == f.section_id and st & stems_of(a) and a.fragment_id not in self.consolidated_anchor_ids]
            if hosts:
                return hosts, [f"exemption refers to '{f.exempt_from}'"], Cat.CONTEXTUALLY_SUPPORTED
        # (e) nearest preceding obligation in the same section (pronoun / adjacency)
        host = self._nearest_anchor(f, anchors, idx)
        if host is None and f.fragment_kind == "exception":
            # (f) last resort for exceptions kept in an "Exceptions" section: >=2 shared content terms
            fs = content_stems(f.text) - {"approv", "except", "exception"}
            best, bs = None, 0
            for a in anchors:
                if a.document_id != f.document_id or a.fragment_id in self.consolidated_anchor_ids or a.fragment_kind == "table_row":
                    continue
                shared = fs & content_stems(" ".join([a.text] + [str(v) for v in a.attributes.values()]))
                if len(shared) >= 2 and len(shared) > bs:
                    best, bs = a, len(shared)
            if best is not None:
                return [best], [f"lexical overlap ({bs} shared terms) with {best.fragment_id}"], Cat.CONTEXTUALLY_SUPPORTED
        if host is not None:
            # a qualifier after a table-instantiating donor qualifies the spawned rows
            if host.fragment_id in self.consolidated_anchor_ids:
                spawned = [idx.by_id[aid] for aid, cl in assoc.items() if any(c.fragment_id == host.fragment_id for c in cl)]
                if spawned:
                    return spawned, [f"adjacent to {host.fragment_id}"], Cat.CONTEXTUALLY_SUPPORTED
            return [host], [f"adjacent to preceding obligation {host.fragment_id}"], Cat.CONTEXTUALLY_SUPPORTED
        return [], [], Cat.INSUFFICIENT_EVIDENCE

    def _object_head_matches(self, term: str, f: RequirementFragment, anchors) -> List[RequirementFragment]:
        """Anchors whose object's head noun is ``term``; same section first, then the document."""
        want = concept_stem(term.split()[-1])

        def head(obj: str) -> str:
            phrase = re.split(r",|\s+(?:of|to|for|in|with|from|under|on|against)\s+", obj.strip(), maxsplit=1, flags=re.I)[0]
            words = re.findall(r"[A-Za-z][\w'-]*", phrase)
            return concept_stem(words[-1]) if words else ""

        found = [a for a in anchors if a.document_id == f.document_id and a is not f
                 and a.fragment_id not in self.consolidated_anchor_ids and a.fragment_kind != "table_row"
                 and head(str(a.attributes.get("object") or "")) == want]
        same = [a for a in found if a.section_id == f.section_id]
        return same or found

    def _match_noun(self, noun: str, f: RequirementFragment, anchors, idx, window: int = CONTINUATION_WINDOW) -> Optional[RequirementFragment]:
        ns = concept_stem(noun)
        fp = idx.pos[f.fragment_id]
        cands = [a for a in anchors if idx.pos[a.fragment_id] < fp and a.document_id == f.document_id and a.fragment_kind != "table_row"]
        cands = sorted(cands, key=lambda a: -idx.pos[a.fragment_id])[:window]
        for a in cands:  # nearest first
            if ns in stems_of(a):
                return a
        return None

    def _resolve_anaphor(self, f: RequirementFragment, anchors, idx) -> Tuple[Optional[RequirementFragment], float, List[str]]:
        nouns = [a.split(":", 1)[1] for a in f.anaphors if a.startswith("demonstrative:") and a.split(":", 1)[1]]
        # A short demonstrative noun can be shared by unrelated activities.
        # Prefer the entire named subject before falling back to recency.
        subject = f.attributes.get("object", "").casefold()
        if nouns and len(subject.split()) >= 2:
            exact = [a for a in anchors if a.document_id == f.document_id
                     and idx.pos[a.fragment_id] < idx.pos[f.fragment_id]
                     and a.fragment_id not in self.consolidated_anchor_ids
                     and a.attributes.get("object", "").casefold() == subject
                     and a.action_lemma == f.action_lemma]
            if len(exact) == 1:
                return exact[0], 0.92, [f"full subject and action match in {exact[0].fragment_id}"]
            if len(exact) > 1 and len({a.text.casefold() for a in exact}) > 1:
                return None, 0.0, []
        for n in nouns:
            host = self._match_noun(n, f, anchors, idx)
            if host is not None:
                same = host.section_id == f.section_id
                return host, 0.8 if same else 0.72, [f"demonstrative '{n}' matches antecedent concept in {host.fragment_id}", "same section" if same else "earlier section"]
        # pronoun: nearest preceding obligation in the same section
        host = self._nearest_anchor(f, anchors, idx)
        if host is not None and any(a.startswith("pronoun:") for a in f.anaphors):
            return host, 0.6, [f"pronoun resolved to nearest preceding obligation {host.fragment_id}"]
        return None, 0.0, []
    def _resolve_derived(self, f: RequirementFragment, anchors, idx) -> Tuple[Optional[RequirementFragment], float, List[str]]:
        fp = idx.pos[f.fragment_id]
        # A change to a retention period is not the activity that created the records.
        prior = [a for a in anchors if not re.search(r"\bretention\b", a.attributes.get("object", ""), re.I)
                 and a.document_id == f.document_id and a is not f and a.fragment_kind != "table_row"
                 and a.action_class not in ("retention", "disposal") and a.fragment_id not in self.consolidated_anchor_ids]
        if f.derived_stems:
            want = set(f.derived_stems)
            best, bs = None, 0.0
            for a in prior:
                ov = len(want & stems_of(a)) / len(want)
                if ov <= 0:
                    continue
                d = abs(idx.pos[a.fragment_id] - fp)
                s = ov + (0.15 if a.section_id == f.section_id else 0) - 0.01 * min(d, 20)
                if s > bs:
                    best, bs = a, s
            if best is not None and bs >= 0.5:
                return best, round(min(0.95, 0.55 + 0.4 * bs), 3), [f"by-product of '{'/'.join(sorted(want))}' activity in {best.fragment_id}"]
            return None, 0.0, []
        # bare definite noun: "The results must be retained ..." -> nearest preceding activity in the same section
        txt = re.sub(r"^\d+(?:\.\d+)*\.?\s+", "", f.text)
        if f.derived_head and re.match(r"^(?:the|these|such)\s+(?:results?|outcomes?|findings?|output|evidence|records?)\b(?!\s+(?:of|from|produced|generated))", txt, re.I):
            host = self._nearest_anchor(f, prior, idx)
            if host is not None:
                return host, 0.7, [f"'{f.derived_head}' resolved to the preceding activity {host.fragment_id}"]
        return None, 0.0, []

    # ---------------------------------------------------------------- semantic relationship & guard
    _TIER_PATTERNS = {
        "production": re.compile(r"\b(?:production|prod|tier[- ]?1|live)\b", re.I),
        "staging": re.compile(r"\b(?:staging|stage|pre[- ]?prod|uat)\b", re.I),
        "development": re.compile(r"\b(?:development|dev|sandbox|non[- ]?prod(?:uction)?|test(?:ing)?|qa)\b", re.I),
    }
    _SYSTEM_PATTERNS = {
        "database": re.compile(r"\b(?:database|databases|db|sql|postgres|oracle|mysql)\b", re.I),
        "firewall": re.compile(r"\b(?:firewall|waf|network\s+gateway)\b", re.I),
        "workstation": re.compile(r"\b(?:workstation|laptop|endpoint|desktop)\b", re.I),
        "application": re.compile(r"\b(?:application|web\s+app|portal|api)\b", re.I),
    }
    _CONFLICT_ACTION_PAIRS = (
        ({"encrypt", "protect"}, {"delete", "purge", "erase", "destroy"}),
        ({"backup", "archive", "retain", "store"}, {"delete", "purge", "erase", "destroy"}),
        ({"grant", "enable", "allow"}, {"revoke", "disable", "block", "deny"}),
    )
    _SUPPORT_ARTIFACTS = {
        "log", "logs", "record", "records", "trail", "report", "reports",
        "evidence", "plan", "checklist", "assessment", "certificate",
        "custody", "attestation", "receipt", "proof", "notice", "notification",
    }
    _SUPPORT_GOVERNANCE_VERBS = {
        "retain", "archive", "verify", "validate", "confirm", "review",
        "audit", "approve", "authorize", "escalate", "report", "notify",
        "submit", "document", "remediate", "mitigate", "test", "rehearse",
        "conduct", "complete",
    }

    @classmethod
    def _extract_tiers(cls, text: str) -> Set[str]:
        return {k for k, pat in cls._TIER_PATTERNS.items() if pat.search(text)}

    @classmethod
    def _extract_systems(cls, text: str) -> Set[str]:
        return {k for k, pat in cls._SYSTEM_PATTERNS.items() if pat.search(text)}

    @classmethod
    def _consistency_guard(cls, frag: RequirementFragment, anchor: RequirementFragment) -> Tuple[bool, str]:
        """Gamma(g, a) consistency guard across document boundary, modality, tier, system, actor, action, scope."""
        # Cross-document restriction: semantic similarity alone never links across documents
        if frag.document_id != anchor.document_id:
            return False, "blocked:cross_document_requires_explicit_ref_or_definition"

        # Modality check (when both carry an explicit non-unknown modality)
        raw_mf = frag.attributes.get("modality") or getattr(frag, "modality", None)
        raw_ma = anchor.attributes.get("modality") or getattr(anchor, "modality", None)
        m_f = raw_mf.value if hasattr(raw_mf, "value") else raw_mf
        m_a = raw_ma.value if hasattr(raw_ma, "value") else raw_ma
        if m_f and m_a and m_f != "unknown" and m_a != "unknown" and m_f != m_a:
            return False, f"blocked:modality_conflict({m_f}!={m_a})"

        f_text = f"{frag.text} {' '.join(str(v) for v in frag.attributes.values())}"
        a_text = f"{anchor.text} {' '.join(str(v) for v in anchor.attributes.values())}"

        # Environment tier check
        f_tiers = cls._extract_tiers(f_text)
        a_tiers = cls._extract_tiers(a_text)
        if f_tiers and a_tiers and not (f_tiers & a_tiers):
            return False, f"blocked:tier_conflict({sorted(f_tiers)}!={sorted(a_tiers)})"

        # Target system check (allow evidence/log fragments that omit system name, block disjoint systems)
        f_sys = cls._extract_systems(f_text)
        a_sys = cls._extract_systems(a_text)
        if f_sys and a_sys and not (f_sys & a_sys):
            return False, f"blocked:system_conflict({sorted(f_sys)}!={sorted(a_sys)})"

        # Responsible actor / role check
        act_f = (frag.attributes.get("actor") or "").strip().lower()
        act_a = (anchor.attributes.get("actor") or "").strip().lower()
        if act_f and act_a and act_f != act_a:
            f_toks = set(act_f.split()) - {"the", "team", "department"}
            a_toks = set(act_a.split()) - {"the", "team", "department"}
            if not (f_toks & a_toks):
                return False, f"blocked:actor_conflict({act_f}!={act_a})"

        # Applicable scope check
        sc_f = (frag.attributes.get("applicable_scope") or "").strip().lower()
        sc_a = (anchor.attributes.get("applicable_scope") or "").strip().lower()
        if sc_f and sc_a and sc_f != sc_a:
            return False, f"blocked:scope_conflict({sc_f}!={sc_a})"

        # Conflicting actions check
        al_f = verb_lemma(frag.action_lemma or frag.attributes.get("action") or "")
        al_a = verb_lemma(anchor.action_lemma or anchor.attributes.get("action") or "")
        if al_f and al_a:
            for g1, g2 in cls._CONFLICT_ACTION_PAIRS:
                if (al_f in g1 and al_a in g2) or (al_f in g2 and al_a in g1):
                    return False, f"blocked:action_conflict({al_f}!={al_a})"

        return True, "passed"

    @staticmethod
    def _detect_semantic_pair(frag: RequirementFragment, anchor: RequirementFragment) -> Optional[Tuple[str, float, str]]:
        """Detect meaningful conceptual relationship pairs; returns (rel_name, base_score, reason) or None."""
        f_low = f"{frag.text} {' '.join(str(v) for v in frag.attributes.values())}".lower()
        a_low = f"{anchor.text} {' '.join(str(v) for v in anchor.attributes.values())}".lower()

        def has_any(txt: str, words: Tuple[str, ...]) -> bool:
            return any(re.search(rf"\b{re.escape(w)}\b", txt) for w in words)

        # 1. Backup operations <-> backup-log retention
        if (has_any(a_low, ("backup", "backups", "backed up")) and has_any(f_low, ("backup log", "backup logs", "backups")) and has_any(f_low, ("retain", "retained", "retention"))):
            return "backup_to_log_retention", 0.62, "backup operation connected to backup-log retention requirement"

        # 2. Vulnerability identification <-> remediation
        if has_any(a_low, ("vulnerability", "vulnerabilities", "cve", "scan", "scanning")) and has_any(f_low, ("remediate", "remediated", "remediation", "patch", "patched", "mitigate")):
            return "vulnerability_to_remediation", 0.60, "vulnerability identification connected to remediation requirement"

        # 3. Access management <-> access reviews
        if has_any(a_low, ("access", "privileged access", "accounts")) and has_any(f_low, ("access review", "review", "recertify", "recertification", "audit")) and has_any(f_low, ("access", "accounts", "privileges")):
            return "access_management_to_review", 0.60, "access management connected to access review requirement"

        # 4. Data archival <-> retention / disposition
        if has_any(a_low, ("archive", "archived", "archival")) and has_any(f_low, ("retain", "retained", "retention", "disposition", "years", "months")):
            return "archival_to_retention", 0.60, "data archival connected to retention requirement"

        # 5. Process <-> verification / validation
        # Both sides must *do* it: the fragment's action is a check and the anchor's
        # action is the process. Matching words anywhere in the sentence linked
        # "archived records must retain ids" to unrelated checks (0/5 on real PDFs).
        f_act = {verb_lemma(w) for w in re.findall(r"[a-z]+", (frag.action_lemma or "").lower())}
        a_act = {verb_lemma(w) for w in re.findall(r"[a-z]+", (anchor.action_lemma or "").lower())}
        if (a_act & {"remediate", "deploy", "configure", "backup", "back", "archive", "patch", "transfer"}
                and f_act & {"verify", "validate", "confirm"}):
            return "process_to_verification", 0.58, "operational process connected to verification requirement"

        # 6. Activity <-> associated evidence / audit logs
        if has_any(a_low, ("review", "reviewed", "remediate", "approve", "approved", "backup", "backed up", "encrypt", "encrypted", "patch", "patched")) and has_any(f_low, ("evidence", "audit log", "audit logs", "audit trail", "log", "logs", "records")) and has_any(f_low, ("retain", "retained", "retention", "maintain", "maintained", "store", "stored")):
            return "activity_to_evidence", 0.57, "control activity connected to associated evidence retention"

        return None

    def _detect_taxonomy_relation(
        self, frag: RequirementFragment, anchor: RequirementFragment
    ) -> Optional[Tuple[str, float, str]]:
        """Check DomainTaxonomy related_concepts graph between anchor and fragment."""
        f_txt = f"{frag.text} {' '.join(str(v) for v in frag.attributes.values())}".lower()
        a_txt = f"{anchor.text} {' '.join(str(v) for v in anchor.attributes.values())}".lower()
        by_id = {c.concept_id: c for c in self.taxonomy.concepts}

        def _matched_concepts(txt: str) -> Set[str]:
            hits: Set[str] = set()
            for c in self.taxonomy.concepts:
                if any(ex in txt for ex in c.excluded_context_keywords):
                    continue
                terms = [c.canonical_term.lower()] + [s.lower() for s in c.synonyms]
                if any(t in txt for t in terms):
                    hits.add(c.concept_id)
            return hits

        a_hits = _matched_concepts(a_txt)
        f_hits = _matched_concepts(f_txt)
        for ac in a_hits:
            c_obj = by_id.get(ac)
            if not c_obj:
                continue
            for rel_id in c_obj.related_concepts:
                if rel_id in f_hits and rel_id != ac:
                    return f"taxonomy:{ac}->{rel_id}", 0.59, f"taxonomy graph link {ac} -> {rel_id}"
        return None

    @classmethod
    def _detect_general_support_relation(
        cls, frag: RequirementFragment, anchor: RequirementFragment
    ) -> Optional[Tuple[str, float, str]]:
        """
        Generalizable detector for unseen control domains:
        Requires BOTH domain/concept linkage AND a supporting governance/artifact role
        (rejecting topical-only parallel obligations such as 'monitored continuously').
        """
        f_txt = f"{frag.text} {' '.join(str(v) for v in frag.attributes.values())}".lower()
        a_txt = f"{anchor.text} {' '.join(str(v) for v in anchor.attributes.values())}".lower()
        f_words = set(re.findall(r"[a-z]{3,}", f_txt))
        a_words = set(re.findall(r"[a-z]{3,}", a_txt))

        has_artifact = bool(f_words & cls._SUPPORT_ARTIFACTS)
        f_verb = verb_lemma(frag.action_lemma or frag.attributes.get("action") or "")
        a_verb = verb_lemma(anchor.action_lemma or anchor.attributes.get("action") or "")
        has_gov_verb = (f_verb in cls._SUPPORT_GOVERNANCE_VERBS) or bool(f_words & cls._SUPPORT_GOVERNANCE_VERBS)

        # Reject reverse direction: downstream retention/verification/submission hosts do not get supported by upstream operations
        if a_verb in ("retain", "verify", "validate", "submit") and f_verb not in ("retain", "verify", "validate", "submit"):
            return None

        # Reject parallel non-supporting obligations sharing only topical nouns (e.g., 'monitored continuously')
        if not has_artifact and not has_gov_verb:
            return None
        if f_verb and a_verb and f_verb == a_verb and not has_artifact:
            return None
        # One action over a list ("scan output, ticket history and approvals must be
        # retained") splits into sibling pieces of one sentence; they do not support
        # each other. Different actions in one sentence ("assigned a severity and
        # triaged") are process steps and are kept.
        if (f_verb and f_verb == a_verb and frag.document_id == anchor.document_id
                and frag.text.strip() == anchor.text.strip()):
            return None

        # Check domain linkage via shared content stems (excluding generic boilerplate and time units)
        generic = {
            "must", "shall", "should", "within", "day", "days", "month", "months",
            "year", "years", "hour", "hours", "week", "weeks", "quarter",
            "system", "systems", "production", "staging", "control", "data",
        }
        f_stems = content_stems(f_txt) - generic
        a_stems = content_stems(a_txt) - generic
        shared = f_stems & a_stems
        if not shared:
            return None
        # If shared stems are ONLY target-system nouns (e.g. 'databas') without an artifact or verb-derived link, reject as topical-only
        sys_stems = {concept_stem(s) for s in ("database", "databases", "server", "servers", "application", "workstation", "firewall")}
        non_sys_shared = shared - sys_stems
        if not non_sys_shared and not has_artifact:
            return None
        if not non_sys_shared and has_artifact and not has_gov_verb:
            return None
        # Require at least one non-system shared concept or artifact derived from anchor activity
        if not non_sys_shared:
            return None

        role_tag = "artifact_support" if has_artifact else "governance_followup"
        return f"general:{role_tag}", 0.56, f"general supporting role ({role_tag}) over shared concept(s) {sorted(non_sys_shared)[:3]}"

    def _resolve_semantic_relationship(
        self,
        frag: RequirementFragment,
        anchors: List[RequirementFragment],
    ) -> Tuple[Optional[RequirementFragment], float, Optional[str], List[str], str]:
        best_host: Optional[RequirementFragment] = None
        best_score = 0.0
        best_rel: Optional[str] = None
        best_reasons: List[str] = []
        last_guard = "no_semantic_candidate"

        for a in anchors:
            if a is frag or a.fragment_id in self.consolidated_anchor_ids or a.fragment_kind == "table_row" or a.evidence_list_parent:
                continue
            ok_guard, guard_res = self._consistency_guard(frag, a)
            last_guard = guard_res
            if not ok_guard:
                continue

            is_typed = True
            pair = self._detect_semantic_pair(frag, a)
            if pair is None:
                pair = self._detect_taxonomy_relation(frag, a)
            if pair is None and self.enable_general_semantic:
                pair = self._detect_general_support_relation(frag, a)
                is_typed = False
            if pair is None:
                continue
            rel_name, base_score, rel_reason = pair

            # Separate confidence calibration: typed/taxonomy [0.58, 0.68] vs general [0.55, 0.63]
            shared = stems_of(frag) & stems_of(a)
            bonus = min(0.05, 0.025 * len(shared))
            cos = None
            if self.embedding_provider is not None:
                try:
                    cos = self.embedding_provider.similarity(frag.text, a.text)
                    bonus = max(bonus, min(0.06, 0.08 * cos))
                except Exception:
                    cos = None

            cap = 0.68 if is_typed else 0.63
            score = round(min(cap, base_score + bonus), 3)
            if score < max(self.min_score, 0.55):
                last_guard = f"blocked:insufficient_confidence({score})"
                continue
            if score > best_score:
                best_score = score
                best_host = a
                best_rel = rel_name
                best_reasons = [rel_reason, f"semantic_relationship={rel_name}"]
                if cos is not None:
                    best_reasons.append(f"embedding_similarity={cos:.3f}")
                last_guard = guard_res

        return best_host, best_score, best_rel, best_reasons, last_guard

    def _pick_specific(self, f, cands) -> Tuple[Optional[RequirementFragment], List[str]]:
        """Among retention rules in a referenced section prefer the one whose subject matches this requirement."""
        want = stems_of(f) | set(f.derived_stems)
        scored = []
        for g in cands:
            ov = len(want & (set(g.derived_stems) | stems_of(g)))
            generic = not g.derived_stems
            scored.append((ov, 0 if generic else 1, g))
        scored = [s for s in scored if s[0] > 0 and s[1] == 1] or [s for s in scored if s[1] == 0]
        if not scored:
            return None, []
        scored.sort(key=lambda s: (-s[0], -s[1], -idx_key(s[2])))
        best = scored[0][2]
        why = ["specific subject match" if scored[0][1] else "generic default rule of the referenced section"]
        return best, why

    @staticmethod
    def _actions_compatible(donor: RequirementFragment, target: RequirementFragment) -> bool:
        """A role assignment ("responsible for maintaining backups") can only supply the actor of a rule whose
        action is the same activity or a generic operational verb (perform/run/maintain ...)."""
        dl, tl = donor.action_lemma or "", target.action_lemma or ""
        if concept_stem(dl) == concept_stem(tl):
            return True
        return tl in GENERIC_ACTIONS or (dl in GENERIC_ACTIONS and tl in GENERIC_ACTIONS)

    def _role_assignments(self, anchors, assoc, rels, add, idx) -> None:
        donors = [a for a in anchors if a.attributes.get("actor") and not any(a.attributes.get(k) for k in PARAM_KEYS)
                  and a.fragment_id not in self.consolidated_anchor_ids and not a.table_id
                  and a.fragment_kind == "obligation"]
        for d in donors:
            d_obj = content_stems(d.attributes.get("object", "") or d.attributes.get("scope", ""))
            if len(d_obj) < 1:
                continue
            best, bo = None, 0.0
            tied = False
            for t in anchors:
                if t is d or t.attributes.get("actor") or t.fragment_id in self.consolidated_anchor_ids or t.fragment_kind == "table_row":
                    continue
                if not any(t.attributes.get(k) for k in PARAM_KEYS):
                    continue
                t_obj = content_stems(t.attributes.get("object", "") or t.attributes.get("scope", ""))
                if d.action_lemma not in GENERIC_ACTIONS and not d.wrapper_donor:
                    # Specific actions need an exact local active/passive pair.
                    if (not d.action_lemma or d.action_lemma != t.action_lemma
                            or d.document_id != t.document_id or d.clause_id or t.clause_id
                            or d.attributes.get("object", "").casefold() != t.attributes.get("object", "").casefold()
                            or not any(t.attributes.get(k) for k in ("frequency", "deadline", "retention_period"))):
                        continue
                shared = d_obj & t_obj
                ov = len(shared) / max(min(len(d_obj), len(t_obj)), 1) if t_obj else 0
                if d_obj == t_obj and d.document_id == t.document_id:
                    ov += 1  # Full subject match outranks a subset.
                if len(shared) >= 2 and ov >= 0.5 and ov >= bo:
                    if d.attributes.get("modality") != t.attributes.get("modality") and not d.wrapper_donor:
                        continue
                    if not self._actions_compatible(d, t):
                        if not any(r.source_fragment_id == d.fragment_id and r.target_fragment_id == t.fragment_id for r in rels):
                            add(t, d, AssociationCandidate(
                                anchor_id=t.fragment_id, fragment_id=d.fragment_id, score=round(min(0.45 * ov, 0.49), 3),
                                reasons=[f"shared object/scope ({self._shared(d, t)})"], relationship_type=Rel.SUPPORTS,
                                decision_category=Cat.INSUFFICIENT_EVIDENCE,
                                contradictory_signals=[f"role action '{d.attributes.get('action')}' is not compatible with '{t.attributes.get('action')}'"],
                                review_required=True), rel_review=True,
                                expl=f"Uncertain cross-context role link {d.fragment_id} -> {t.fragment_id}: incompatible actions; preserved for human review without assigning actor.")
                            assoc[t.fragment_id] = [c for c in assoc[t.fragment_id] if c.decision_category != Cat.INSUFFICIENT_EVIDENCE]
                        continue
                    tied = ov == bo
                    best, bo = t, ov
            if best is not None and not tied:
                assigned = [idx.by_id[c.fragment_id].attributes.get("actor")
                            for c in assoc.get(best.fragment_id, []) if "role_assignment" in c.flags]
                if assigned and d.attributes["actor"] not in assigned:
                    continue
                self.consolidated_anchor_ids.add(d.fragment_id)
                add(best, d, AssociationCandidate(
                    anchor_id=best.fragment_id, fragment_id=d.fragment_id, score=0.85,
                    reasons=["complementary actor role assignment", f"shared object/scope ({self._shared(d, best)})"],
                    relationship_type=Rel.SUPPORTS, decision_category=Cat.EXPLICITLY_SUPPORTED, attrs=[], inherit=["actor"], flags=["role_assignment"]))
                # The donor disappears from reconstruction. Carry its previously resolved
                # qualifiers to the surviving anchor, with the original fragment as source.
                attached = {c.fragment_id for c in assoc[best.fragment_id]}
                for support in assoc.get(d.fragment_id, []):
                    if support.fragment_id in attached or support.fragment_id == best.fragment_id:
                        continue
                    if support.decision_category == Cat.INSUFFICIENT_EVIDENCE:
                        continue
                    add(best, idx.by_id[support.fragment_id], replace(
                        support, anchor_id=best.fragment_id,
                        reasons=[*support.reasons, f"via role assignment {d.fragment_id}"]))
                    attached.add(support.fragment_id)



def idx_key(f: RequirementFragment) -> int:
    try:
        return int(f.fragment_id.split("-")[-1])
    except Exception:
        return 0
