"""Stage H: cross-section requirement assembly.

Stages A-G produce mostly atomic requirements: one obligation per sentence,
list item or table row, plus a separate dependency graph. Policies spread one
control over many sections, so the pieces a tester needs (who acts, the
exceptions, the approvals, the closure test, the evidence) end up in other
requirements or in non-modal sentences that never became requirements.

This pass runs after extraction and, within each document:

1. builds "units" from requirements, evidence-list items and unclassified
   statements (non-modal sentences such as "An exception does not ... reset the
   remediation clock");
2. infers a missing actor from the Roles and Responsibilities section (and from
   "X is responsible for ..." sentences), flagged for review;
3. resolves explicit "Section N" references, then scores every (requirement,
   fragment) pair with the relation-aware model in src/association.py (sentence
   frames from a dependency parse, relation type, topic/action/qualifier
   agreement, semantic similarity, competition between obligations) and keeps
   pairs that clear the trained threshold and are close to the fragment's best
   obligation. Evidence-list items are scored the same way. Without a weights
   file the earlier shared-term rules are used;
5. marks Roles-section restatements of an existing requirement as duplicates.

Links go into ``ControlRequirement.cross_section_context`` with role, source
location, shared terms and basis. The anchor's own extracted fields (exceptions,
conditions, deadlines) are left unchanged so that downstream evaluation can
decide how to use the linked text. Only an empty actor is filled, with
provenance and a review flag.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple

from .linguistics import content_stems
from .obligation_recovery import ObligationRecovery
from .models import (
    ControlRequirement,
    CrossSectionLink,
    ExtractionResult,
    ModalityType,
    SourceFragmentRef,
)

# --------------------------------------------------------------------------------------
# Term normalisation
# --------------------------------------------------------------------------------------
# Control-domain concept classes. Words a policy uses interchangeably for the same
# control concept map to one key, so that "logs" can meet "evidence inventory" and
# "terminated users" can meet "leaver notifications". The table is generic to
# banking control policies, not tuned to any one document.
_SYNONYM_PREFIXES: List[Tuple[Tuple[str, ...], str]] = [
    (("delet", "destro", "dispos", "purg", "erase"), "dispos"),
    (("remedi",), "remedi"),
    (("verif", "valida"), "verif"),
    (("approv", "authoriz", "authoris", "sign-of"), "approv"),
    (("except", "exempt", "waiv", "deviat"), "except"),
    (("archiv",), "archiv"),
    (("revok", "revoca", "disabl", "deprov", "remov"), "revoke"),
    (("closur", "close", "closed"), "close"),
    (("evidenc", "documentat", "inventor", "chain-of", "custod", "artifact", "artefact"), "evidence"),
    (("severit", "classif", "criticalit", "priorit", "rating"), "severit"),
    (("terminat", "leaver", "departur", "joiner", "mover", "starter"), "jml"),
    (("notif", "inform", "communicat"), "notify"),
    (("retain", "retent", "preserv"), "retain"),
    (("emergenc", "urgent", "break-gl"), "emerg"),
    (("incident", "breach"), "incid"),
]
_GENERIC = {
    "requir", "polic", "bank", "applic", "relev", "approp", "ensur", "includ", "perform", "use", "used",
    "made", "make", "provid", "within", "least", "where", "when", "before", "after", "process", "activi",
    "respon", "accoun", "complet", "requir", "followi", "follow", "manner", "relevant", "specif", "maint",
    "maintai", "subjec", "identi", "includ", "consid", "materi", "standa", "approved",
    "befor", "after", "until", "during", "prior", "whethe", "solely", "alread", "furthe",
}
_STOP_EXTRA = {"must", "shall", "should", "may", "not", "can", "cannot", "will", "does", "do", "also", "only", "being", "been"}


def _norm_token(stem: str) -> str:
    for prefixes, canon in _SYNONYM_PREFIXES:
        if stem.startswith(prefixes):
            return canon
    if stem.startswith("log") and len(stem) <= 7:
        return "log"
    if stem.startswith("re") and stem[2:4] in ("as", "ca", "va", "sc", "ev"):
        stem = stem[2:]  # reassess/recalculate/revalidate/rescan -> base activity
    return stem[:7]


def terms(text: Optional[str]) -> Set[str]:
    if not text:
        return set()
    out = set()
    for s in content_stems(text, _STOP_EXTRA):
        t = _norm_token(s)
        if len(t) >= 3 and t not in _GENERIC:
            out.add(t)
    return out


def _clean(s: Optional[str]) -> str:
    s = (s or "").replace("", " ").replace("•", " ").replace("�", " ")
    return re.sub(r"\s+", " ", s).strip()


_SUBJECT_CUT = re.compile(
    r"\b(?:must|shall|should|may|cannot|can|will|does|do|is|are|has|have|requires?|remain|overrides?)\b", re.I)
_PREP_CUT = re.compile(r"\b(?:for|of|to|with|in|on|that|which|by|from|subject)\b", re.I)


def _subject_text(text: str, grammatical_subject: Optional[str] = None) -> str:
    if grammatical_subject:
        return grammatical_subject
    m = _SUBJECT_CUT.search(text)
    return text[: m.start()] if m else ""


def subject_head_terms(text: str, grammatical_subject: Optional[str] = None) -> Set[str]:
    """Head of the subject: 'Exceptions for Critical findings' -> {except}."""
    return terms(_PREP_CUT.split(_subject_text(text, grammatical_subject), maxsplit=1)[0])


def subject_terms(text: str, grammatical_subject: Optional[str] = None) -> Set[str]:
    """Whole subject phrase, modifiers included: 'Exceptions for Critical findings' -> {except, critical, finding}."""
    return terms(_subject_text(text, grammatical_subject))


# --------------------------------------------------------------------------------------
# Units
# --------------------------------------------------------------------------------------
ROLE_SECTION_RE = re.compile(r"\brole|responsib", re.I)
EVIDENCE_SECTION_RE = re.compile(r"evidence|record|monitor|lessons", re.I)
BACKGROUND_SECTION_RE = re.compile(r"^\s*(purpose|scope|introduction|background|definitions?)\b", re.I)
RESPONSIBLE_RE = re.compile(r"\b(?:is|are)\s+(?:accountable|responsible)\s+for\b", re.I)
SECTION_REF_RE = re.compile(r"\b(?:section|clause|§)\s*(\d+(?:\.\d+)*)", re.I)
EVIDENCE_NOUN_RE = re.compile(
    r"\b(records?|reports?|logs?|results?|evidence|assessments?|tracking|approvals?|notifications?|tickets?|inventory)\.?$", re.I)
MODAL_RE = re.compile(r"\b(must|shall|should|may|required|requires|prohibited|cannot)\b", re.I)


@dataclass
class Unit:
    uid: str
    doc: Optional[str]
    text: str
    kind: str  # requirement | evidence | statement | role
    section: Optional[str]
    section_title: Optional[str]
    page: Optional[int] = None
    req: Optional[ControlRequirement] = None
    fragment_id: Optional[str] = None
    block_id: Optional[str] = None
    frag_ids: Set[str] = field(default_factory=set)
    parent_uid: Optional[str] = None
    terms: Set[str] = field(default_factory=set)
    head: Set[str] = field(default_factory=set)
    core: Set[str] = field(default_factory=set)  # terms naming the activity and its object
    role_name: Optional[str] = None


def _object_head_terms(obj: Optional[str]) -> Set[str]:
    if not obj:
        return set()
    head = _PREP_CUT.split(obj, maxsplit=1)[0]
    return terms(" ".join(head.split()[:4]))


def _predicate_terms(text: str) -> Set[str]:
    m = _SUBJECT_CUT.search(text)
    if not m:
        return set()
    rest = re.sub(r"^(?:not|be|been|is|are|also)\s+", "", text[m.end():].strip(), flags=re.I)
    return terms(" ".join(_PREP_CUT.split(rest, maxsplit=1)[0].split()[:4]))


OVERSIGHT_VERBS = {"defin", "approv", "review", "monitor", "challen", "advis", "support", "oversee", "escalat", "verif"}


def _duty_verb_terms(text: str) -> Set[str]:
    """Verb of a role duty: 'Executes disposal ...' or '... is responsible for executing ...'."""
    m = RESPONSIBLE_RE.search(text)
    rest = text[m.end():] if m else text
    words = re.findall(r"[A-Za-z]+", rest)
    return terms(words[0]) if words else set()


def _section_key(sec: Optional[str]) -> str:
    return (sec or "").strip().rstrip(".")


def _in_section(sec: Optional[str], target: str) -> bool:
    s = _section_key(sec)
    return bool(s) and (s == target or s.startswith(target + "."))


def _split_role_line(text: str) -> Optional[Tuple[str, str]]:
    """'Security Operations Detects, triages ...' -> ('Security Operations', 'Detects, triages ...')."""
    toks = text.split()
    for i in range(1, len(toks)):
        tok = toks[i]
        word = tok.rstrip(",.;:")
        if not word[:1].isupper() or not word.lower().endswith("s") or len(word) < 4:
            continue
        nxt = toks[i + 1] if i + 1 < len(toks) else ""
        if tok.endswith(",") or (nxt and nxt[:1].islower()):
            role = " ".join(toks[:i]).strip(" /")
            if role and len(role.split()) <= 6:
                return role, " ".join(toks[i:])
    return None


class CrossSectionAssembler:
    def __init__(
        self,
        *,
        link_threshold: float = 4.5,
        modifier_threshold: float = 2.75,
        same_section_threshold: float = 4.0,
        evidence_threshold: float = 2.0,
        actor_threshold: float = 2.5,
        actor_margin: float = 1.25,
        max_links: int = 6,
        recover_obligations: bool = True,
        association: str = "learned",
        model=None,
        capture=None,
    ) -> None:
        # association: "learned" = relation-aware scorer (src/association.py) with trained weights;
        # "lexical" = the earlier shared-term rules (also used when no weights file exists).
        from .association import AssociationModel
        from .association import weights_path
        self.model = model
        self._models = {}
        if model is None and association == "learned":
            # One weights file per similarity backend (MiniLM when installed, else character n-grams).
            self._models = {k: AssociationModel.load(weights_path(k)) for k in ("minilm", "char_ngram")}
        self.association = ("learned" if model is not None or capture is not None or any(self._models.values())
                            else "lexical")
        self.capture = capture  # training hook: called with (doc, anchors, pairs, by_uid)
        self.similarity_kind = None
        self.recovery = ObligationRecovery() if recover_obligations else None
        self.link_threshold = link_threshold
        self.modifier_threshold = modifier_threshold
        self.same_section_threshold = same_section_threshold
        self.evidence_threshold = evidence_threshold
        self.actor_threshold = actor_threshold
        self.actor_margin = actor_margin
        self.max_links = max_links

    # ----------------------------------------------------------------------------------
    def assemble(self, result: ExtractionResult) -> ExtractionResult:
        if self.recovery is not None:
            self.recovery.recover(result)
        by_doc: Dict[Optional[str], List[ControlRequirement]] = defaultdict(list)
        for r in result.requirements:
            doc = r.source_fragments[0].document_id if r.source_fragments else None
            by_doc[doc].append(r)
        title_to_num = {}
        for s in result.sections:
            if s.number:
                title_to_num.setdefault(_clean(s.title).casefold(), s.number)
        for doc, reqs in by_doc.items():
            stmts = [u for u in result.unclassified_statements if getattr(u, "document_id", None) in (doc, None)]
            self._assemble_document(doc, reqs, stmts, title_to_num)
        return result

    # ----------------------------------------------------------------------------------
    def _build_units(self, doc, reqs, stmts, title_to_num) -> List[Unit]:
        units: List[Unit] = []
        for r in reqs:
            sf = r.source_fragments[0] if r.source_fragments else None
            text = _clean(r.original_requirement_text or r.requirement_text)
            title = sf.section_title if sf else None
            u = Unit(uid=r.requirement_id, doc=doc, text=text, kind="requirement",
                     section=sf.section if sf else None, section_title=title, page=sf.page if sf else None,
                     req=r, fragment_id=sf.fragment_id if sf else None, block_id=sf.block_id if sf else None,
                     frag_ids={f.fragment_id for f in r.source_fragments})
            in_roles = any(ROLE_SECTION_RE.search(h) for h in ([title or ""] + list(sf.section_hierarchy if sf else [])))
            if in_roles and r.actor:
                u.kind = "role"
                u.role_name = r.actor
                u.text = re.sub(r"\s*Actor:.*$", "", text)
            elif (title and EVIDENCE_SECTION_RE.search(title) and len(text.split()) <= 12
                  and not MODAL_RE.search(text) and EVIDENCE_NOUN_RE.search(text)
                  and any("imperative" in rr for rr in r.review_reasons)):
                u.kind = "evidence"  # a bare evidence-list item misread as an imperative
            u.terms = terms(" ".join([u.text] + [f.text for f in r.source_fragments if f.attribute != "reference"]))
            u.head = subject_head_terms(u.text, r.grammatical_subject)
            u.core = (subject_terms(u.text, r.grammatical_subject) | terms(r.action) | terms(r.action_lemma)
                      | _object_head_terms(r.object))
            units.append(u)
            for i, item in enumerate(r.evidence_items or []):
                ref = next((f for f in r.source_fragments if _clean(item).casefold() in _clean(f.text).casefold()), None)
                units.append(Unit(uid=f"{r.requirement_id}#ev{i + 1}", doc=doc, text=_clean(item), kind="evidence",
                                  section=u.section, section_title=title, page=ref.page if ref else u.page,
                                  fragment_id=ref.fragment_id if ref else None, block_id=ref.block_id if ref else None,
                                  parent_uid=r.requirement_id, terms=terms(item), core=terms(item)))
        for i, s in enumerate(stmts):
            title = getattr(s, "section_title", None)
            text = _clean(getattr(s, "text", ""))
            if not title or not text or BACKGROUND_SECTION_RE.search(title):
                continue
            sec = title_to_num.get(_clean(title).casefold())
            u = Unit(uid=f"STMT-{i + 1}", doc=doc, text=text, kind="statement", section=sec, section_title=title,
                     page=getattr(s, "page", None), block_id=getattr(s, "block_id", None))
            if ROLE_SECTION_RE.search(title):
                split = _split_role_line(text)
                if not split:
                    continue
                u.kind, u.role_name, u.text = "role", split[0], split[1]
            elif EVIDENCE_SECTION_RE.search(title) and len(text.split()) <= 12 and not MODAL_RE.search(text):
                u.kind = "evidence"
            u.terms = terms(u.text)
            u.head = subject_head_terms(u.text)
            u.core = u.terms if u.kind == "evidence" else subject_terms(u.text) | _predicate_terms(u.text)
            units.append(u)
        return units

    # ----------------------------------------------------------------------------------
    def _learned_links(self, doc, anchors, targets, units, idf, add, by_uid) -> None:
        from .association import build_pairs, select_links
        pairs, frames, self.similarity_kind = build_pairs(anchors, targets, units, idf)
        if self.capture is not None:
            self.capture(doc, anchors, pairs, by_uid)
        model = self.model or self._models.get(self.similarity_kind)
        if model is None:
            return
        probs = {k: model.prob(f) for k, f in pairs.items()}
        for a_uid, chosen in select_links(probs, model).items():
            a = by_uid[a_uid]
            for t_uid, p in chosen:
                f = pairs[(a_uid, t_uid)]
                why = [n for n in ("topic_align", "action_align", "qual_match", "agent_align") if f[n]]
                basis = (f"association p={p:.2f} ({self.similarity_kind}); relation {f['_rel']}"
                         + (f"; {', '.join(why)}" if why else "")
                         + (f"; shared {', '.join(f['_shared'][:6])}" if f["_shared"] else ""))
                add(a, by_uid[t_uid], f["_rel"], basis, p, f["_shared"])

    # ----------------------------------------------------------------------------------
    @staticmethod
    def _classify(u: Unit) -> str:
        t = u.text.casefold()
        r = u.req
        # An exception rule is about an exception (its subject), or overrides/excludes/waives
        # something; a sentence that merely mentions "exceptions" in passing is not one.
        if (r is not None and r.exceptions) or (u.head & {"except", "hold"}) or re.search(
                r"\b(unless|overrid|legal hold|excluded from|exempt|does not remove|not apply|waiv)", t):
            return "exception"
        if re.search(r"\b(approval (from|by|of)|requires? (\w+ )?approval|approved by|be approved|approve|approvals? (must|are|is))\b", t):
            return "approval"
        if re.search(r"\b(clos(e|ed|ure)|marked remediated)\b", t):
            return "closure"
        if re.search(r"\b(escalat|reported to|report(ed)? to the|notif)", t):
            return "escalation"
        if (r is not None and r.modality == ModalityType.PROHIBITION) or re.search(
                r"\b(must not|may not|cannot|not sufficient|no \w+ may)\b", t):
            return "constraint"
        if re.match(r"(if|where|when|for)\b", t) or "calculated from" in t:
            return "condition"
        return "related"

    def _score(self, a: Unit, b: Unit, idf: Dict[str, float]) -> Tuple[float, Set[str]]:
        """Shared-term weight. Topic words of a policy (e.g. 'disposal' in a disposal
        policy) are frequent but decisive, so IDF is floored at 1 and terms naming the
        anchor's own activity or object count 1.5x. A link must share at least one
        activity/object term on each side; otherwise it is only topical overlap."""
        shared = a.terms & b.terms
        if not (shared & a.core) or not (shared & b.core):
            return 0.0, shared
        return sum(max(idf.get(t, 0.0), 1.0) * (1.5 if t in a.core else 1.0) for t in shared), shared

    def _overlap(self, a: Unit, b: Unit, idf: Dict[str, float]) -> Tuple[float, Set[str]]:
        """Ungated shared-term weight, used for actor and evidence matching."""
        shared = a.terms & b.terms
        return sum(max(idf.get(t, 0.0), 1.0) * (1.5 if t in a.core else 1.0) for t in shared), shared

    # ----------------------------------------------------------------------------------
    def _assemble_document(self, doc, reqs, stmts, title_to_num) -> None:
        units = self._build_units(doc, reqs, stmts, title_to_num)
        df = Counter(t for u in units for t in u.terms)
        n = len(units) or 1
        idf = {t: math.log((n + 1) / (c + 0.5)) for t, c in df.items()}

        anchors = [u for u in units if u.kind == "requirement"]
        roles = [u for u in units if u.kind == "role"]
        duties = roles + [u for u in anchors if u.req and u.req.actor and RESPONSIBLE_RE.search(u.text)]
        # A list lead-in ("The following records must be retained:") is represented by its items.
        targets = [u for u in units if u.kind in ("requirement", "statement")
                   and not (u.req is not None and u.req.evidence_items)]
        evidence = [u for u in units if u.kind == "evidence"]
        by_uid = {u.uid: u for u in units}

        links: Dict[str, Dict[str, CrossSectionLink]] = defaultdict(dict)

        def add(anchor: Unit, target: Unit, role: str, basis: str, score: float, shared: Iterable[str]) -> None:
            if target.uid == anchor.uid or target.uid in links[anchor.uid]:
                return
            if any(l.text == target.text for l in links[anchor.uid].values()):
                return  # one sentence split into several requirements is linked once
            if target.parent_uid == anchor.uid or (anchor.frag_ids & target.frag_ids):
                return
            links[anchor.uid][target.uid] = CrossSectionLink(
                role=role, text=target.text,
                requirement_id=target.req.requirement_id if target.req else None,
                section=target.section, section_title=target.section_title, page=target.page,
                fragment_id=target.fragment_id, block_id=target.block_id, basis=basis,
                shared_terms=sorted(shared), score=round(score, 3))

        # 1. Explicit section references.
        for a in anchors:
            for num in {m.group(1) for m in SECTION_REF_RE.finditer(a.text)}:
                if _in_section(a.section, num):
                    continue
                for t in targets:
                    if t.section and _in_section(t.section, num) and not ROLE_SECTION_RE.search(t.section_title or ""):
                        add(a, t, "reference", f"explicit reference to Section {num}", 10.0, a.terms & t.terms)

        if self.association == "learned":
            self._learned_links(doc, anchors, targets + evidence, units, idf, add, by_uid)
        else:
            # 2. Shared rare terms, any section.
            for a in anchors:
                scored = []
                for t in targets:
                    if t.uid == a.uid:
                        continue
                    s, shared = self._score(a, t, idf)
                    if len(shared) < 2:
                        continue
                    role = self._classify(t)
                    same = _section_key(t.section) == _section_key(a.section)
                    if same and role == "related":
                        continue  # same-section neighbours are only useful when they qualify the anchor
                    if same:
                        floor = self.same_section_threshold
                    else:
                        floor = self.link_threshold if role == "related" else self.modifier_threshold
                    if s < floor:
                        continue
                    scored.append((s, t, role, shared))
                scored.sort(key=lambda x: -x[0])
                for s, t, role, shared in scored[: self.max_links]:
                    add(a, t, role, "shared terms " + ", ".join(sorted(shared)), s, shared)

            # 3. Follow a linked exception/approval/constraint rule to sibling rules on the same subject.
            for a in anchors:
                for lk in list(links[a.uid].values()):
                    if lk.role not in ("exception", "approval") or lk.score < self.link_threshold:
                        continue
                    src = next((u for u in targets if (u.req and u.req.requirement_id == lk.requirement_id)
                                or (not u.req and u.text == lk.text)), None)
                    if src is None or not src.head:
                        continue
                    for c in targets:
                        if c is src or _section_key(c.section) != _section_key(src.section):
                            continue
                        if c.head & src.head:
                            add(a, c, self._classify(c), f"same subject as linked rule {lk.requirement_id or lk.text[:40]}",
                                0.6 * lk.score, c.head & src.head)

            # 4. Evidence items go to the requirements they best evidence.
            for e in evidence:
                scored = []
                for a in anchors:
                    if a.uid == e.parent_uid:
                        continue
                    s, shared = self._overlap(e, a, idf)
                    if shared and s >= self.evidence_threshold:
                        scored.append((s, a, shared))
                if not scored:
                    continue
                best = max(s for s, _, _ in scored)
                for s, a, shared in sorted(scored, key=lambda x: -x[0])[:4]:
                    if s >= 0.75 * best:
                        add(a, e, "evidence", "evidence item matching " + ", ".join(sorted(shared)), s, shared)


        # 5. Actor from Roles and Responsibilities.
        inferred_actor: Set[str] = set()
        for a in anchors:
            r = a.req
            if r is None or r.actor:
                continue
            action_terms = terms(r.action) | terms(r.action_lemma)
            per_role: Dict[str, List[Tuple[float, Unit]]] = defaultdict(list)
            for d in duties:
                name = d.role_name or (d.req.actor if d.req else None)
                if not name:
                    continue
                s, shared = self._overlap(a, d, idf)
                if not shared:
                    continue
                verb = _duty_verb_terms(d.text)
                if verb & action_terms:
                    s *= 1.5  # the role performs this very activity
                elif verb & OVERSIGHT_VERBS:
                    s *= 0.5  # defining, approving or reviewing is not performing
                key = re.sub(r"\b(the|team|function)\b", "", name.casefold()).strip()
                per_role[key].append((s, d))
            if not per_role:
                continue
            # A role's score is its best matching duty plus a little for corroborating duties.
            ranked = []
            for entries in per_role.values():
                entries.sort(key=lambda x: -x[0])
                ranked.append((entries[0][0] + 0.25 * sum(x[0] for x in entries[1:]), entries[0][1]))
            ranked.sort(key=lambda x: -x[0])
            best_s, duty = ranked[0] if ranked else (0.0, None)
            second = ranked[1][0] if len(ranked) > 1 else 0.0
            if duty is None or best_s < self.actor_threshold or best_s < self.actor_margin * second:
                continue
            name = duty.role_name or duty.req.actor
            r.actor = name
            inferred_actor.add(a.uid)
            r.review_required = True
            r.review_reasons.append(
                f"Actor '{name}' inferred from section {duty.section or '?'} ({duty.section_title}): '{duty.text}'.")
            r.attribute_provenance.setdefault("actor", []).append(SourceFragmentRef(
                fragment_id=duty.fragment_id or duty.uid, text=duty.text, page=duty.page, section=duty.section,
                section_title=duty.section_title, document_id=doc, block_id=duty.block_id,
                extraction_method="cross_section_role", attribute="actor"))
            s, shared = self._overlap(a, duty, idf)
            links[a.uid][duty.uid] = CrossSectionLink(
                role="actor", text=f"{name}: {duty.text}",
                requirement_id=duty.req.requirement_id if duty.req else None, section=duty.section,
                section_title=duty.section_title, page=duty.page, fragment_id=duty.fragment_id,
                block_id=duty.block_id, basis="role duty matching " + ", ".join(sorted(shared)),
                shared_terms=sorted(shared), score=round(best_s, 3))

        # 6. Roles-section lines that restate an existing requirement.
        for d in roles:
            if d.req is None:
                continue
            best = None
            verb = _duty_verb_terms(d.text)
            for a in anchors:
                if not a.req or not a.req.actor or a.uid in inferred_actor:
                    continue  # only an actor stated in the source makes a restatement
                if re.sub(r"\bteam\b", "", a.req.actor.casefold()).strip() != re.sub(r"\bteam\b", "", d.role_name.casefold()).strip():
                    continue
                if not (verb & (terms(a.req.action) | terms(a.req.action_lemma))):
                    continue  # same role, different activity
                s, shared = self._overlap(d, a, idf)
                if len(shared) >= 3 and s >= self.link_threshold and (best is None or s > best[0]):
                    best = (s, a)
            if best:
                d.req.duplicate_of = best[1].req.requirement_id

        for a in anchors:
            if links[a.uid]:
                a.req.cross_section_context = sorted(
                    links[a.uid].values(), key=lambda l: (l.role == "actor", -l.score))
