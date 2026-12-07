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
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx

from .linguistics import concept_stem, content_stems, verb_lemma
from .models import (
    AssociationDecisionCategory as Cat,
    AttributeType,
    BlockType,
    FragmentRelationship,
    FragmentRelationType as Rel,
    RequirementFragment,
    SourceFragmentRef,
)
from .taxonomy import EmbeddingProvider

PARAM_KEYS = (
    "frequency", "deadline", "time_period", "retention_period", "retention_start_point", "approval_requirement",
    "evidence_requirement", "dependency", "purpose", "condition", "exception",
)
GENERIC_ACTIONS = {"maintain", "perform", "ensure", "manage", "operate", "execute", "conduct", "implement", "own", "oversee", "run", "carry out"}
CONTINUATION_WINDOW = 8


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
    def __init__(self, min_score: float = 0.38, embedding_provider: Optional[EmbeddingProvider] = None) -> None:
        self.min_score = min_score
        self.embedding_provider = embedding_provider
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
        idx = ContextIndex(fragments, graph)
        self.consolidated_anchor_ids = set()
        self.fragment_links = []
        rels: List[FragmentRelationship] = []
        used: Set[str] = set()  # non-anchor fragments that found a home
        promoted: List[RequirementFragment] = []
        assoc: Dict[str, List[AssociationCandidate]] = {}

        anchors = [f for f in fragments if f.is_anchor]
        rows = [f for f in fragments if f.fragment_kind == "table_row"]

        def add(target: RequirementFragment, src: RequirementFragment, cand: AssociationCandidate, rel_review: bool = False, expl: str = "") -> None:
            assoc.setdefault(target.fragment_id, []).append(cand)
            rels.append(FragmentRelationship(
                source_fragment_id=src.fragment_id, target_fragment_id=target.fragment_id, relationship_type=cand.relationship_type,
                decision_category=cand.decision_category, supporting_signals=list(cand.reasons),
                contradictory_signals=list(cand.contradictory_signals), confidence=round(cand.score, 3),
                source_document_id=src.document_id, target_document_id=target.document_id,
                source_reference=_to_source_ref(src), target_reference=_to_source_ref(target),
                review_required=cand.review_required or rel_review, resolved=cand.decision_category != Cat.INSUFFICIENT_EVIDENCE,
                explanation=expl or f"{src.fragment_id} -> {target.fragment_id}: {'; '.join(cand.reasons)}"))

        # ---- 1. table donors: obligations that point at a table and expect its rows as instances ----------
        promoted_ids: Set[str] = set()
        table_owner: Dict[Tuple[Optional[str], str], RequirementFragment] = {}
        for a in anchors:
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

        # ---- 2. remaining table rows: merge into a matching prose anchor, or stand alone -----------------
        for r in rows:
            if r.fragment_id in promoted_ids:
                continue
            host = self._row_host(r, anchors, idx)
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
            if item.fragment_kind != "evidence_item" or not item.lead_in_block_id:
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
            if f.fragment_kind not in ("exception", "qualifier"):
                continue
            targets, reasons, cat = self._resolve_qualifier(f, anchors, rows, idx, promoted_ids, assoc)
            attr = "exception" if f.fragment_kind == "exception" else "condition"
            allowed = [k for k in PARAM_KEYS if f.attributes.get(k)] or [attr]
            for t in targets:
                weak = "lexical" in " ".join(reasons)
                cand = AssociationCandidate(
                    anchor_id=t.fragment_id, fragment_id=f.fragment_id, score=0.9 if cat == Cat.EXPLICITLY_SUPPORTED else (0.5 if weak else 0.75),
                    reasons=reasons, relationship_type=Rel.EXCEPTION_TO if attr == "exception" else Rel.QUALIFIES,
                    decision_category=cat, attrs=allowed,
                    contradictory_signals=["weak lexical association (shared terms only); verify"] if weak else [])
                add(t, f, cand)
                used.add(f.fragment_id)

        # ---- 4. continuations (anaphora) ------------------------------------------------------------------
        for f in fragments:
            if f.fragment_kind != "continuation":
                continue
            host, score, why = self._resolve_anaphor(f, anchors, idx)
            if host is None:
                continue
            cand = AssociationCandidate(
                anchor_id=host.fragment_id, fragment_id=f.fragment_id, score=score, reasons=why,
                relationship_type=Rel.CONTINUES, decision_category=Cat.CONTEXTUALLY_SUPPORTED,
                attrs=[k for k in PARAM_KEYS if f.attributes.get(k)])
            add(host, f, cand)
            used.add(f.fragment_id)

        # ---- 5. derived objects (results / records / approvals of an activity) ------------------------------
        for f in anchors:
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
                needs_ret = bool(f.attributes.get("retention_reference")) and not f.attributes.get("retention_period")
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
        self._role_assignments(anchors, assoc, rels, add)

        # ---- 8. definitions ------------------------------------------------------------------------------------
        defs = [f for f in fragments if f.fragment_kind == "definition"]
        for d in defs:
            term = (d.definition_term or "").lower()
            if not term:
                continue
            for a in anchors:
                if a.document_id != d.document_id or a.fragment_id in self.consolidated_anchor_ids:
                    continue
                hay = " ".join([a.text] + [str(v) for v in a.attributes.values()]).lower()
                if term in hay:
                    add(a, d, AssociationCandidate(anchor_id=a.fragment_id, fragment_id=d.fragment_id, score=0.9, reasons=[f"term '{d.definition_term}' defined in {d.clause_id or d.section_number}"],
                                                   relationship_type=Rel.SUPPORTS, decision_category=Cat.EXPLICITLY_SUPPORTED, attrs=["definition"]))
                    used.add(d.fragment_id)
            used.add(d.fragment_id)  # definitions are reference material, never "unresolved"

        # a continuation that found no antecedent still states an obligation: keep it as a (review-flagged) requirement
        for f in fragments:
            if f.fragment_kind == "continuation" and f.fragment_id not in used and f.fragment_id not in promoted_ids:
                promoted_ids.add(f.fragment_id)
                promoted.append(f)
                used.add(f.fragment_id)

        # ---- unresolved: dependent fragments nobody claimed ------------------------------------------------------
        unresolved: List[RequirementFragment] = []
        for f in fragments:
            if f.is_anchor or f.fragment_kind in ("table_row", "definition"):
                continue
            if f.fragment_id in used:
                continue
            unresolved.append(f)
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

    def requirement_links(self, frag_to_req: Dict[str, str], fragments: List[RequirementFragment]) -> List[Tuple[str, str, str, str]]:
        """Translate fragment-level structural links into requirement-level (source, target, type, explanation)."""
        by_id = {f.fragment_id: f for f in fragments}
        out: List[Tuple[str, str, str, str]] = []
        for src, tgt, kind, why in self.fragment_links:
            s_req, t_req = frag_to_req.get(src), frag_to_req.get(tgt)
            if not s_req or not t_req or s_req == t_req:
                continue
            sf = by_id.get(src)
            if kind == "DERIVED_FROM":
                out.append((t_req, s_req, "PREREQUISITE_OF", f"{s_req} operates on a by-product of {t_req}: {why}"))
            elif kind == "REFERS_TO":
                is_exc = bool(sf and (concept_stem("exception") in stems_of(sf) or (sf.action_lemma or "") == "request" and "except" in " ".join(stems_of(sf))))
                out.append((s_req, t_req, "EXCEPTION_TO" if is_exc else "RELATED_TO", why))
        return out

    # ---------------------------------------------------------------- rules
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
        # (c) anaphoric: "exempt from this approval" -> activity whose stems match
        nouns = [a.split(":", 1)[1] for a in f.anaphors if a.startswith("demonstrative:") and a.split(":", 1)[1]]
        if nouns:
            host = self._match_noun(nouns[0], f, anchors, idx)
            if host is not None:
                return [host], [f"anaphor '{nouns[0]}' resolved to {host.fragment_id}"], Cat.CONTEXTUALLY_SUPPORTED
        # (d) content-based: exemption target ("excluded from deletion") named in an anchor of this section
        if f.exempt_from:
            st = content_stems(f.exempt_from)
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

    def _match_noun(self, noun: str, f: RequirementFragment, anchors, idx, window: int = CONTINUATION_WINDOW) -> Optional[RequirementFragment]:
        ns = concept_stem(noun)
        fp = idx.pos[f.fragment_id]
        cands = [a for a in anchors if idx.pos[a.fragment_id] < fp and a.document_id == f.document_id and a.fragment_kind != "table_row"]
        cands = sorted(cands, key=lambda a: -idx.pos[a.fragment_id])[:window]
        for a in cands:  # nearest first
            if ns in stems_of(a):
                return a
        # cross-document fallback: the antecedent lives in another document of the batch
        others = [a for a in anchors if a.document_id != f.document_id and a.fragment_kind != "table_row"]
        for a in sorted(others, key=lambda a: -idx.pos[a.fragment_id]):
            if ns in stems_of(a):
                return a
        return None

    def _resolve_anaphor(self, f: RequirementFragment, anchors, idx) -> Tuple[Optional[RequirementFragment], float, List[str]]:
        nouns = [a.split(":", 1)[1] for a in f.anaphors if a.startswith("demonstrative:") and a.split(":", 1)[1]]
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
        prior = [a for a in anchors if idx.pos[a.fragment_id] < fp or True]
        prior = [a for a in prior if a.document_id == f.document_id and a is not f and a.fragment_kind != "table_row"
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

    def _role_assignments(self, anchors, assoc, rels, add) -> None:
        donors = [a for a in anchors if a.attributes.get("actor") and not any(a.attributes.get(k) for k in PARAM_KEYS)
                  and a.fragment_id not in self.consolidated_anchor_ids and not a.table_id
                  and (a.action_lemma in GENERIC_ACTIONS or a.wrapper_donor)]
        for d in donors:
            d_obj = content_stems(d.attributes.get("object", "") or d.attributes.get("scope", ""))
            if len(d_obj) < 1:
                continue
            best, bo = None, 0.0
            for t in anchors:
                if t is d or t.attributes.get("actor") or t.fragment_id in self.consolidated_anchor_ids or t.fragment_kind == "table_row":
                    continue
                if not any(t.attributes.get(k) for k in PARAM_KEYS):
                    continue
                t_obj = content_stems(t.attributes.get("object", "") or t.attributes.get("scope", ""))
                shared = d_obj & t_obj
                ov = len(shared) / max(min(len(d_obj), len(t_obj)), 1) if t_obj else 0
                if len(shared) >= 2 and ov >= 0.5 and ov > bo:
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
                    best, bo = t, ov
            if best is not None:
                self.consolidated_anchor_ids.add(d.fragment_id)
                add(best, d, AssociationCandidate(
                    anchor_id=best.fragment_id, fragment_id=d.fragment_id, score=0.85,
                    reasons=["complementary actor role assignment", f"shared object/scope ({self._shared(d, best)})"],
                    relationship_type=Rel.SUPPORTS, decision_category=Cat.EXPLICITLY_SUPPORTED, attrs=[], inherit=["actor"], flags=["role_assignment"]))


def idx_key(f: RequirementFragment) -> int:
    try:
        return int(f.fragment_id.split("-")[-1])
    except Exception:
        return 0
