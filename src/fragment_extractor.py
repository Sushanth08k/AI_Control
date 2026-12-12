"""Stage B - requirement fragment discovery.

Every sentence / list item / table row of the parsed document is turned into zero or more
:class:`RequirementFragment` objects.  A fragment is the smallest unit carrying requirement information;
fragments that belong to the same requirement are joined later (Stage D).

Deterministic and grammar based (see :mod:`src.clause_parser`):

* sentences are split with a rule based segmenter that understands clause numbers (``5.1.2``);
* each clause is parsed into modality / actor / action / object plus parameters (frequency, deadline,
  retention, approval, conditions, exceptions, references);
* coordinated verbs and conjoined subjects become atomic fragments;
* list items are completed with the lead-in sentence that introduces them;
* table rows are interpreted column by column (header semantics + value types), including matrix tables
  whose columns are dimensions (``Critical systems | Other systems``) rather than attributes.

spaCy is optional (named entities only); no extraction rule depends on a statistical parser.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Set, Tuple

import spacy

from .clause_parser import ClauseParser, ParsedClause, VerbSegment
from .linguistics import (
    DURATION,
    MODAL_RE,
    is_known_verb,
    looks_like_role,
    split_sentences,
    strip_determiner,
    verb_class,
    verb_lemma,
)
from .models import AttributeType, BlockType, ParsedDocument, RequirementFragment, TableCell
from .taxonomy import TerminologyNormalizer

I = re.IGNORECASE

HEADER_RULES: List[Tuple[str, re.Pattern]] = [
    ("source_identifier", re.compile(r"^(?:requirement|control)\s+(?:id|identifier|reference|ref|number|no\.?)$", I)),
    ("requirement", re.compile(r"^requirement$", I)),
    ("requirement_text", re.compile(r"^(?:control\s+(?:expectation|description|objective|statement|requirement)|requirement\s+(?:description|text|statement))$", I)),
    ("retention_start_point", re.compile(r"start\s*point|retention\s+start|commence|clock\s+start", I)),
    ("retention_period", re.compile(r"retention|retain|archiv|storage\s+period|keep\b|disposal\s+after", I)),
    ("approval_requirement", re.compile(r"approv|authori[sz]|sign-?\s*off", I)),
    ("evidence_requirement", re.compile(r"evidence|artifact|artefact|proof|audit\s+trail|documentation", I)),
    ("frequency", re.compile(r"frequen|cadence|interval|how\s+often|schedule|cycle|periodic", I)),
    ("deadline", re.compile(r"deadline|\bsla\b|timeline|time\s*-?\s*frame|\bdue\b|turnaround|resolution|remediation|response\s+time|time\s+to\b|within", I)),
    ("exception", re.compile(r"exception|exemption|exclusion|waiver", I)),
    ("condition", re.compile(r"condition|applicab|criteria|trigger|\bwhen\b", I)),
    ("actor", re.compile(r"owner|responsib|\brole\b|\bteam\b|assigned|accountab|custodian|performed\s+by|executor|operator|function|department|performer", I)),
    ("action", re.compile(r"^(?:control|requirement|obligation|activity|action|task|procedure|control\s+objective|control\s+activity|measure|description|control\s+name)\b", I)),
    ("key", re.compile(r"scope|system|asset|target|tier|category|type|class|severity|level|priority|risk|environment|data|record", I)),
]
DIMENSION_WORDS = {"severity", "tier", "level", "priority", "risk", "class", "category", "classification", "environment", "rating"}
DURATION_RE = re.compile(rf"^(?:up\s+to\s+|at\s+least\s+|minimum\s+(?:of\s+)?|within\s+)?{DURATION}$", I)
FREQ_WORD_RE = re.compile(
    r"^(?:at\s+least\s+)?(?:daily|weekly|bi-?weekly|fortnightly|monthly|bi-?monthly|quarterly|semi-?annual(?:ly)?|annual(?:ly)?|yearly|hourly|"
    r"continuous(?:ly)?|real[- ]time|on\s+demand|per\s+(?:release|change|incident)|(?:every|each)\s+.+|(?:once|twice)\s+.+|periodic(?:ally)?|ad[- ]hoc)$",
    I,
)
EVIDENCE_LIST_RE = re.compile(r"\b(?:evidence|documentation|artifacts?|artefacts?|proof|audit\s+trails?)\b", I)
RETENTION_CONTEXT_RE = re.compile(r"retain|retention|keep|archiv|stor(?:e|age)|dispos", I)
DEADLINE_CONTEXT_RE = re.compile(r"within|timeline|\bsla\b|deadline|remediat|resolv|respond|patch|turnaround|no\s+later", I)
DESCRIPTIVE_INTRO_RE = re.compile(
    r"^(?:this\s+(?:policy|standard|document|guideline|section)\s+(?:defines|describes|outlines|establishes|sets\s+forth|provides\s+an?\s+overview)|"
    r"the\s+purpose\s+of\s+this\s+(?:policy|standard|document)\s+is|"
    r"the\s+following\s+(?:table|section|matrix|list|schedule)\s+(?:defines|describes|lists|shows|summari[sz]es|outlines|specifies)|"
    r"table\s+\d+\s+(?:defines|lists|shows|summari[sz]es|specifies))\b",
    I,
)


def _load_spacy():
    """spaCy is optional: with a model we get named entities, without it a blank sentencizer pipeline."""
    try:
        return spacy.load("en_core_web_sm")
    except Exception:
        nlp = spacy.blank("en")
        nlp.add_pipe("sentencizer")
        return nlp


def classify_header(header: str) -> Optional[str]:
    h = re.sub(r"\s+", " ", (header or "").strip())
    if not h:
        return None
    for name, rx in HEADER_RULES:
        if rx.search(h):
            return name
    return None


def _looks_like_identifier(value: str) -> bool:
    value = value.strip()
    return bool(
        re.fullmatch(r"[A-Za-z][A-Za-z0-9]*(?:[-_][A-Za-z0-9]+)*[-_]?\d+(?:[.-]\d+)*", value)
        or re.fullmatch(r"\d+(?:\.\d+)+", value)
    )


def _normalize_table_duration(value: str) -> str:
    match = re.fullmatch(r"(\d+(?:[.,]\d+)?)\s+(year|month|week|day|hour|minute|second)", value.strip(), I)
    if match and float(match.group(1).replace(",", ".")) != 1:
        return f"{match.group(1)} {match.group(2)}s"
    return value


def _header_parts(header: str) -> Tuple[str, str]:
    if "/" in header:
        a, b = header.split("/", 1)
        return a.strip(), b.strip()
    return header.strip(), ""


def _value_kind(v: str) -> str:
    v = v.strip()
    if not v or v in {"-", "—", "–", "N/A", "n/a", "NA"}:
        return "empty"
    if DURATION_RE.match(v):
        return "duration"
    if FREQ_WORD_RE.match(v):
        return "frequency"
    if looks_like_role(v):
        return "role"
    return "text"


class FragmentExtractor:
    """Stage B: discovers requirement-bearing fragments and extracts attributes."""

    def __init__(self, normalizer: Optional[TerminologyNormalizer] = None) -> None:
        self.nlp = _load_spacy()
        self.normalizer = normalizer or TerminologyNormalizer()
        self.parser = ClauseParser()
        self._frag_counter = 0

    # ------------------------------------------------------------------ public
    def extract(self, parsed_doc: ParsedDocument, document_id: Optional[str] = None) -> List[RequirementFragment]:
        self._frag_counter = 0
        self.parser = ClauseParser()
        self._discover_roles(parsed_doc)
        table_info = self._prepare_tables(parsed_doc)

        fragments: List[RequirementFragment] = []
        current_role_heading: Optional[str] = None
        preceding_actor: Optional[str] = None
        last_section_id: Optional[str] = None
        pending_lead = None  # (lead text, block)
        sent_counter = 0

        for block in parsed_doc.blocks:
            if block.section_id != last_section_id:
                current_role_heading = None
                preceding_actor = None
                pending_lead = None
                last_section_id = block.section_id
            if block.block_type == BlockType.CAPTION:
                continue
            if block.block_type == BlockType.HEADING:
                pending_lead = None
                current_role_heading = self._role_in(block.text)
                preceding_actor = None
                continue

            text = block.text.strip()
            if block.block_type == BlockType.LIST_ITEM and pending_lead is None:
                text = re.sub(r"^(?:[-*•]|\d+[.)]|\([a-zA-Z0-9]+\)|[a-zA-Z][.)])\s+", "", text)
            if block.block_type == BlockType.PARAGRAPH and len(text) < 80 and text.endswith(":") and not MODAL_RE.search(text):
                cand = text.rstrip(":").strip()
                if self._role_in(cand) or len(cand.split()) <= 5:
                    current_role_heading = self._role_in(cand) or cand
                    pending_lead = None
                    continue

            if block.block_type == BlockType.TABLE_ROW:
                info = table_info.get(block.table_id or "", {})
                for frag in self._analyze_table_row(block, info):
                    self._register(frag, fragments, document_id, parsed_doc.document_name, block)
                continue
            if block.block_type not in (BlockType.LIST_ITEM, BlockType.PARAGRAPH, BlockType.FOOTNOTE):
                continue

            if block.block_type == BlockType.LIST_ITEM and pending_lead is not None:
                lead_text, lead_block = pending_lead
                item = re.sub(r"^(?:[-*•]|\d+[.)]|\([a-zA-Z0-9]+\)|[a-zA-Z][.)])\s+", "", text).rstrip(" ;.,")
                item = re.sub(r"\s+(?:and|or)$", "", item)
                sent_counter += 1
                if EVIDENCE_LIST_RE.search(lead_text):
                    frag = RequirementFragment(
                        fragment_id="", text=block.text, block_id=block.block_id, block_type=block.block_type,
                        section_id=block.section_id, section_number=block.section_number, section_title=block.section_title,
                        page=block.page, order_index=block.order_index, lead_in_block_id=lead_block.block_id,
                        primary_attribute=AttributeType.SCOPE, fragment_kind="evidence_item", is_anchor=False,
                        attributes={"evidence_item": item},
                    )
                    self._register(frag, fragments, document_id, parsed_doc.document_name, block)
                    continue
                for frag in self._fragments_from_sentence(
                    self._compose_with_lead(lead_text, item), block, current_role_heading, sent_counter,
                    display_text=f"{lead_text.rstrip(':')} {item}".strip(), lead_block_id=lead_block.block_id,
                ):
                    self._register(frag, fragments, document_id, parsed_doc.document_name, block)
                continue
            if block.block_type != BlockType.LIST_ITEM:
                pending_lead = None

            sentences = split_sentences(text)
            for si, raw in enumerate(sentences):
                if si == len(sentences) - 1 and raw.rstrip().endswith(":") and MODAL_RE.search(raw):
                    pending_lead = (raw.rstrip(), block)
                    if EVIDENCE_LIST_RE.search(raw):
                        parent_text = re.sub(r":\s*$", "", raw).strip()
                        parent_text = re.sub(r"\s+(?:the\s+)?following(?:\s+(?:evidence|records?|documents?|items?))?$", "", parent_text, flags=I)
                        sent_counter += 1
                        for frag in self._fragments_from_sentence(
                            parent_text, block, current_role_heading if block.block_type == BlockType.LIST_ITEM else None,
                            sent_counter, display_text=raw.strip(),
                        ):
                            frag.evidence_list_parent = True
                            self._register(frag, fragments, document_id, parsed_doc.document_name, block)
                    continue
                for sent in self._split_compound_obligations(raw):
                    if len(sent) < 8 or (DESCRIPTIVE_INTRO_RE.match(sent) and not MODAL_RE.search(sent)):
                        continue
                    sent_counter += 1
                    clause = self.parser.parse(sent, allow_no_modal_obligation=True)
                    subject = (clause.subject or "").strip().lower()
                    pronoun_subject = subject.split(maxsplit=1)[0] if subject else ""
                    inherited_actor = current_role_heading if block.block_type == BlockType.LIST_ITEM else None
                    if pronoun_subject in {"it", "they", "this", "these", "those", "such", "which", "who"}:
                        inherited_actor = inherited_actor or preceding_actor
                    for frag in self._fragments_from_sentence(
                        sent, block, inherited_actor, sent_counter
                    ):
                        self._register(frag, fragments, document_id, parsed_doc.document_name, block)
                    if clause.actor and pronoun_subject not in {"it", "they", "this", "these", "those", "such", "which", "who"}:
                        preceding_actor = clause.actor
        self._link_sentence_groups(fragments)
        return fragments

    # ------------------------------------------------------------------ helpers
    def _register(self, frag, out, document_id, document_name, block) -> None:
        self._frag_counter += 1
        frag.fragment_id = f"frag-{self._frag_counter}"
        frag.document_id = document_id
        frag.document_name = document_name
        frag.section_hierarchy = list(block.section_hierarchy)
        if frag.table_id is None:
            frag.table_id = block.table_id
        try:
            doc = self.nlp(frag.text)
            frag.entities = list({e.text.strip() for e in getattr(doc, "ents", []) if e.text.strip()})
        except Exception:  # pragma: no cover
            frag.entities = []
        if not frag.noun_chunks:
            vals = [v for k in ("object", "scope", "actor") if (v := frag.attributes.get(k)) and len(v) > 2]
            frag.noun_chunks = list(dict.fromkeys(vals))
        frag.terminology_mappings = self.normalizer.normalize_fragment(
            text=frag.text, candidate_terms=frag.noun_chunks, section_title=frag.section_title
        )
        out.append(frag)

    @staticmethod
    def _link_sentence_groups(fragments: List[RequirementFragment]) -> None:
        groups: Dict[Tuple[str, int], List[RequirementFragment]] = {}
        for f in fragments:
            groups.setdefault((f.block_id, f.sentence_index), []).append(f)
        for (blk, idx), members in groups.items():
            if len(members) > 1:
                for m in members:
                    m.sentence_group = f"{blk}:{idx}"
                    m.parent_fragment_id = members[0].fragment_id

    def _role_in(self, text: str) -> Optional[str]:
        t = text.strip().rstrip(":").strip()
        return t if looks_like_role(t, self.parser.known_roles) else None

    def _discover_roles(self, doc: ParsedDocument) -> None:
        """Roles are learned from the document itself (headings, 'by the X', 'X must', actor columns)."""
        roles: Set[str] = set()
        for b in doc.blocks:
            if b.block_type == BlockType.HEADING:
                r = b.text.strip().rstrip(":")
                if looks_like_role(r):
                    roles.add(strip_determiner(r))
            if b.block_type in (BlockType.PARAGRAPH, BlockType.LIST_ITEM):
                for m in re.finditer(r"\bby\s+(?:the\s+)?((?:[A-Z][\w&\-]*\s+){0,3}[A-Z][\w&\-]*)", b.text):
                    if looks_like_role(m.group(1)):
                        roles.add(m.group(1))
                for m in re.finditer(r"\b(?:the\s+)?((?:[A-Z][\w&\-]*\s+){0,3}[A-Z][\w&\-]*)\s+(?:must|shall|should|may|is\s+responsible|are\s+responsible)\b", b.text):
                    if looks_like_role(m.group(1)):
                        roles.add(m.group(1))
            if b.block_type == BlockType.TABLE_ROW:
                for c in b.cells or []:
                    if classify_header(c.header or "") == "actor" and c.value.strip():
                        roles.add(c.value.strip())
        self.parser.add_roles(sorted(roles))

    @staticmethod
    def _compose_with_lead(lead: str, item: str) -> str:
        lead = lead.rstrip(": ").strip()
        first = item.split()[0] if item.split() else ""
        if first and is_known_verb(first) and first.lower() == verb_lemma(first):
            # "... must perform the following every month: - review dormant accounts" -> "... must review dormant accounts every month"
            vp = r"\b(?:perform|carry\s+out|conduct|execute|complete|undertake|do)\s+the\s+following(?:\s+(?:controls?|steps?|activities|actions?|tasks?|measures))?"
            if re.search(vp, lead, I):
                return re.sub(vp, item, lead, count=1, flags=I)
        pat = r"\bthe\s+following(?:\s+(?:controls?|requirements?|steps?|activities|actions?|items?|tasks?|criteria|measures))?"
        if re.search(pat, lead, I):
            return re.sub(pat, item, lead, count=1, flags=I)
        return f"{lead} {item}"

    @staticmethod
    def _split_compound_obligations(sent: str) -> List[str]:
        parts = re.split(r"(?:;\s+|,\s+(?:and|but|while)\s+(?=[A-Za-z\"(]))", sent)
        if len(parts) < 2:
            return [sent]
        if len([p for p in parts if MODAL_RE.search(p)]) >= 2:
            return [p.strip() for p in parts if len(p.strip()) >= 8]
        return [sent]

    # ------------------------------------------------------------------ prose
    def _fragments_from_sentence(self, sent, block, inherited_actor, sentence_index, display_text=None, lead_block_id=None) -> List[RequirementFragment]:
        pc = self.parser.parse(sent, allow_no_modal_obligation=True)
        if pc.kind == "descriptive" and inherited_actor and block.block_type == BlockType.LIST_ITEM:
            first = sent.split()[0] if sent.split() else ""
            if first and is_known_verb(first) and first.lower() == verb_lemma(first):
                pc = self.parser.parse(f"{inherited_actor} must {sent[0].lower() + sent[1:]}")
        base = dict(
            text=display_text or pc.original, block_id=block.block_id, block_type=block.block_type,
            section_id=block.section_id, section_number=block.section_number, section_title=block.section_title,
            page=block.page, order_index=block.order_index, clause_id=pc.clause_id,
            sentence_index=sentence_index, lead_in_block_id=lead_block_id,
        )
        refs = [f"{r.kind}:{i}" for r in pc.refs for i in r.ids]
        anaph = [f"{a.kind}:{a.noun}" for a in pc.anaphors]
        hints = [a.surface for a in pc.anaphors]

        if pc.kind == "scope_statement":
            block.metadata["scope_statement_handled"] = True
            return []
        if pc.kind == "descriptive":
            return []
        if pc.kind == "parameter":
            return [RequirementFragment(
                fragment_id="", primary_attribute=AttributeType.FREQUENCY if "frequency" in pc.params else AttributeType.SCOPE,
                fragment_kind="qualifier", is_anchor=False, attributes=dict(pc.params), ref_targets=refs, anaphors=anaph,
                coref_hints=hints, references=[r.text for r in pc.refs], **base)]
        if pc.kind == "definition":
            return [RequirementFragment(
                fragment_id="", primary_attribute=AttributeType.SCOPE, fragment_kind="definition", is_anchor=False,
                attributes={"definition_term": pc.definition_term or "", "definition": pc.definition_text or ""},
                definition_term=pc.definition_term, definition_text=pc.definition_text, **base)]
        if pc.kind == "exception":
            cleaned = re.sub(r"^(?:(?:note|footnote\s*\d*)\s*[:\-]\s*|\*+\s*)", "", pc.original, flags=I)
            cleaned = re.sub(r"^\d+(?:\.\d+)+\.?\s+", "", cleaned).strip()
            return [RequirementFragment(
                fragment_id="", primary_attribute=AttributeType.EXCEPTION, fragment_kind="exception", is_exception=True,
                is_anchor=False, attributes={"exception": cleaned}, exempt_entities=[e for e in pc.exempt_entities if e],
                exempt_from=pc.exempt_from, scope_ref_targets=[f"{r.kind}:{i}" for r in pc.scope_refs for i in r.ids],
                ref_targets=refs, anaphors=anaph, coref_hints=hints, references=[r.text for r in pc.refs], **base)]
        if pc.kind == "applicability":
            return [RequirementFragment(
                fragment_id="", primary_attribute=AttributeType.CONDITION, fragment_kind="qualifier", is_anchor=False,
                attributes={"condition": pc.applies_to or ""}, ref_targets=refs, anaphors=anaph, coref_hints=hints,
                references=[r.text for r in pc.refs], **base)]

        frags: List[RequirementFragment] = []
        segments = self._merge_pointer_segments(pc)
        conjuncts = pc.conjunct_info or []
        non_wrapper_segments = [s for s in segments if s.cls != "wrapper"]
        distribute = len(conjuncts) > 1 and (
            all(s.voice == "passive" for s in non_wrapper_segments)
            or all(s.voice == "active" for s in non_wrapper_segments)
        )
        for subj_info in (conjuncts if distribute else [None]):
            for seg in segments:
                if seg.cls == "wrapper" and not seg.object:
                    continue
                modality = pc.modality
                if modality == "unknown" and pc.wrapper:
                    modality = "must"
                attrs: Dict[str, str] = {"modality": modality}
                actor = pc.actor
                if seg.voice == "passive":
                    actor = seg.agent if (seg.agent and seg.cls != "approval") else (pc.actor if pc.wrapper else None)
                elif seg.lemma in self.parser.STATIVE_VERBS:
                    actor = pc.actor if pc.wrapper else None
                elif subj_info is not None:
                    actor = subj_info.text
                if not actor and inherited_actor:
                    actor = inherited_actor
                if actor:
                    attrs["actor"] = actor
                action = seg.surface.lower()          # the verb as written ("reviewed", "executing", "retain")
                if seg.cls == "notification" and seg.complement:
                    action = f"{action} {seg.complement}"
                elif seg.lemma == "undergo" and seg.complement:
                    action = f"undergo {seg.complement}"
                elif seg.lemma in self.parser.STATIVE_VERBS and seg.complement:
                    action = f"{action} {seg.complement}"
                attrs["action"] = action
                obj, scope = seg.object, seg.scope
                if seg.lemma == "undergo" and seg.complement:
                    scope = seg.complement          # "accounts must undergo access reviews": the scope is the reviews
                if subj_info is not None and (seg.voice == "passive" or seg.lemma in self.parser.STATIVE_VERBS):
                    obj = scope = strip_determiner(subj_info.text)
                if obj:
                    attrs["object"] = obj
                if scope:
                    attrs["scope"] = scope
                for k, v in seg.params.items():
                    if v and not k.startswith("_") and k != "approver":
                        attrs[k] = v
                if "evidence_requirement" not in attrs and obj and re.search(
                    r"\b(?:documented\s+evidence|evidence|records?|documentation|audit\s+trail|logs?)\s+of\b|\bdocumented\s+(?:proof|evidence|records?)\b", obj, I
                ):
                    attrs["evidence_requirement"] = obj
                if pc.conditions:
                    attrs["condition"] = "; ".join(pc.conditions)
                if pc.exceptions:
                    attrs["exception"] = "; ".join(pc.exceptions)
                if pc.dependencies:
                    attrs["dependency"] = "; ".join(pc.dependencies)
                if pc.purposes:
                    attrs["purpose"] = "; ".join(pc.purposes)
                if "deadline" in attrs:
                    attrs.setdefault("time_period", attrs["deadline"])
                seg_refs = [f"{r.kind}:{i}" for r in seg.refs for i in r.ids] if seg.refs else refs
                info_an = subj_info.anaphors if subj_info else pc.anaphors
                is_cont = self._is_continuation(pc, subj_info)
                strength = 1.0 if modality in ("must", "must_not") else 0.8 if modality == "should" else 0.6 if modality == "may" else 0.5
                frags.append(RequirementFragment(
                    fragment_id="", primary_attribute=AttributeType.ACTION_AND_SCOPE if scope else AttributeType.ACTION,
                    fragment_kind="continuation" if is_cont else "obligation", is_anchor=not is_cont,
                    obligation_strength=strength, attributes=attrs, action_lemma=seg.lemma, action_class=seg.cls,
                    grammatical_subject=pc.subject,
                    review_reasons=list(pc.review_reasons),
                    derived_stems=sorted(subj_info.derived_stems if subj_info else pc.derived_stems),
                    derived_head=subj_info.derived_head if subj_info else pc.derived_head,
                    anaphors=[f"{a.kind}:{a.noun}" for a in info_an], coref_hints=[a.surface for a in info_an],
                    ref_targets=seg_refs, references=[r.text for r in pc.refs],
                    extraction_method="role_heading_inheritance" if (inherited_actor and attrs.get("actor") == inherited_actor and not pc.actor) else "clause_grammar",
                    wrapper_donor=pc.wrapper, **base))
        return frags

    @staticmethod
    def _is_continuation(pc: ParsedClause, subj_info) -> bool:
        """Pronoun subject or explicit demonstrative in the subject => the clause continues an earlier requirement.
        A bare definite NP ("The results must ...") names a derived object and stays a requirement of its own."""
        subj = (pc.subject or "").strip()
        anaphors = (subj_info.anaphors if subj_info is not None else pc.anaphors) or []
        if not subj or not anaphors:
            return False
        if subj.split()[0].lower() in {"it", "they", "this", "these", "those", "such"}:
            return True
        return any(a.kind == "demonstrative" and a.surface.lower() in subj.lower() for a in anaphors)

    @staticmethod
    def _merge_pointer_segments(pc: ParsedClause) -> List[VerbSegment]:
        """'documented and retained as per Section 8': the retention verb only points elsewhere."""
        out: List[VerbSegment] = []
        for s in pc.segments:
            if out and s.cls == "retention" and s.voice == out[-1].voice == "passive" and out[-1].cls in ("evidence", "activity", "approval"):
                # "logged and retained for 90 days" / "documented and retained as per Section 8":
                # one requirement whose retention parameter is carried by the second verb
                for k in ("retention_period", "retention_start_point"):
                    if s.params.get(k):
                        out[-1].params[k] = s.params[k]
                if s.params.get("reference"):
                    out[-1].params["retention_reference"] = s.params["reference"]
                out[-1].refs.extend(s.refs)
                continue
            out.append(s)
        return out

    # ------------------------------------------------------------------ tables
    def _prepare_tables(self, doc: ParsedDocument) -> Dict[str, Dict]:
        rows_by_table: Dict[str, List] = {}
        for b in doc.blocks:
            if b.block_type == BlockType.TABLE_ROW and b.table_id:
                rows_by_table.setdefault(b.table_id, []).append(b)
        captions = {t.get("table_id"): t.get("caption") for t in (doc.metadata or {}).get("tables", [])}
        table_metadata = {t.get("table_id"): t for t in (doc.metadata or {}).get("tables", [])}
        info: Dict[str, Dict] = {}
        for tid, rows in rows_by_table.items():
            num = re.sub(r"\D", "", tid)
            first = rows[0]
            prior_context = [
                b.text for b in doc.blocks
                if b.order_index < first.order_index and b.section_id == first.section_id
                and b.block_type in (BlockType.PARAGRAPH, BlockType.LIST_ITEM)
            ][-2:]
            explicit_context = [
                b.text for b in doc.blocks
                if b.block_type in (BlockType.PARAGRAPH, BlockType.LIST_ITEM)
                and re.search(rf"\bTable\s+{num}\b", b.text, I)
            ]
            ctx = list(dict.fromkeys(prior_context + explicit_context))
            stats: Dict[int, Dict[str, int]] = {}
            for r in rows:
                for c in r.cells or []:
                    k = _value_kind(c.value)
                    stats.setdefault(c.col_index, {}).setdefault(k, 0)
                    stats[c.col_index][k] += 1
            tm = table_metadata.get(tid, {})
            info[tid] = {
                "caption": captions.get(tid) or "", "context": " ".join(ctx),
                "section_title": first.section_title or "", "col_stats": stats,
                "uncertain": bool(tm.get("uncertain")),
                "uncertainty_reason": tm.get("uncertainty_reason"),
            }
        return info

    def _column_role(self, cell: TableCell, info: Dict) -> Tuple[Optional[str], str, str]:
        hdr = cell.header or ""
        main, sub = _header_parts(hdr)
        stats = info.get("col_stats", {}).get(cell.col_index, {})
        total = sum(v for k, v in stats.items() if k != "empty") or 1
        dur, freq, role = (stats.get(k, 0) / total for k in ("duration", "frequency", "role"))
        attr = classify_header(main) or classify_header(hdr)
        if attr == "action" and main.strip().lower() == "control" and _looks_like_identifier(cell.value):
            attr = "source_identifier"
        if attr == "requirement":
            attr = "source_identifier" if _looks_like_identifier(cell.value) else "requirement_text"
        if attr in (None, "key") and dur >= 0.6:
            ctx = " ".join([info.get("caption", ""), info.get("context", ""), info.get("section_title", ""), hdr])
            if RETENTION_CONTEXT_RE.search(ctx) and not DEADLINE_CONTEXT_RE.search(ctx):
                attr = "retention_period"
            elif DEADLINE_CONTEXT_RE.search(ctx):
                attr = "deadline"
            else:
                attr = "time_period"
            return attr, "", (sub or main)
        if attr in (None, "key") and freq >= 0.6:
            return "frequency", main, sub
        if attr in (None, "key") and role >= 0.6:
            return "actor", "", sub
        prefix = ""
        if attr in ("frequency", "deadline", "retention_period"):
            prefix = re.sub(r"\b(?:minimum|maximum|min\.?|max\.?|frequency|cadence|interval|schedule|cycle|deadline|sla|timeline|timeframe|retention|period|duration|time)\b", "", main, flags=I).strip(" -:/")
        return attr, prefix, sub

    _METADATA_ROW_KEYS = {
        "document type", "document family", "document type / family", "policy type",
        "owner", "policy owner", "department", "version", "status", "version / status",
        "effective date", "expiry date", "expiration date", "applicable scope",
        "document id", "policy id", "doc id", "classification", "review cycle",
    }

    def _is_metadata_table_row(self, block: Any, key_text: str) -> bool:
        """Return True if a table row is pure document metadata (no modal verb or obligation parameter)."""
        low_key = re.sub(r"\s+", " ", (key_text or "").strip().lower()).rstrip(":")
        if low_key not in self._METADATA_ROW_KEYS:
            # Also check first cell directly
            cells = getattr(block, "table_cells", None) or []
            if cells:
                c0 = re.sub(r"\s+", " ", (cells[0].value or "").strip().lower()).rstrip(":")
                if c0 not in self._METADATA_ROW_KEYS:
                    return False
            else:
                return False
        low_txt = (block.text or "").lower()
        if re.search(r"\b(?:must|shall|should|may\s+not|must\s+not|required\s+to)\b", low_txt):
            return False
        return True

    def _analyze_table_row(self, block, info: Dict) -> List[RequirementFragment]:
        cells: List[TableCell] = list(block.cells or [])
        if not cells and block.table_data and len(block.table_data) >= 2:
            headers, vals = block.table_data[0], block.table_data[1]
            for i, val in enumerate(vals):
                cells.append(TableCell(row_index=block.row_index or 1, col_index=i, header=headers[i] if i < len(headers) else f"col_{i+1}", row_header=vals[0] if vals else None, value=val))
        if not cells:
            return []
        if self._is_metadata_table_row(block, cells[0].value):
            block.metadata["intentionally_ignored"] = True
            block.metadata["metadata_row_excluded"] = True
            return []
        key_cells: List[TableCell] = []
        action_cell = None
        identifier_cell = None
        requirement_text_cell = None
        actor_cells: List[TableCell] = []
        exc_cells: List[TableCell] = []
        cond_cells: List[TableCell] = []
        params: Dict[Tuple[str, str], List[Tuple[TableCell, str]]] = {}
        for cell in cells:
            v = cell.value.strip()
            if _value_kind(v) == "empty":
                continue
            attr, prefix, sub = self._column_role(cell, info)
            if attr == "action" and action_cell is None:
                action_cell = cell
            elif attr == "source_identifier" and identifier_cell is None:
                identifier_cell = cell
            elif attr == "requirement_text" and requirement_text_cell is None:
                requirement_text_cell = cell
            elif attr == "actor":
                actor_cells.append(cell)
            elif attr == "exception":
                exc_cells.append(cell)
            elif attr == "condition":
                cond_cells.append(cell)
            elif attr in ("frequency", "deadline", "retention_period", "retention_start_point", "approval_requirement", "evidence_requirement", "time_period"):
                params.setdefault((prefix.lower(), attr), []).append((cell, sub))
            elif attr == "key" or (cell.col_index == 0 and attr not in ("source_identifier", "requirement", "requirement_text", "evidence_requirement")):
                key_cells.append(cell)
            else:
                k = _value_kind(v)
                if k == "frequency":
                    params.setdefault((_header_parts(cell.header or "")[0].lower(), "frequency"), []).append((cell, ""))
                elif k == "duration":
                    params.setdefault(("", "time_period"), []).append((cell, _header_parts(cell.header or "")[0]))
                else:
                    key_cells.append(cell)
        if not key_cells and requirement_text_cell is None and identifier_cell is None:
            key_cells = [cells[0]]
        groups: Dict[str, Dict[str, List[Tuple[TableCell, str]]]] = {}
        for (prefix, attr), lst in params.items():
            # with an explicit control/action column every parameter belongs to that one control
            groups.setdefault("" if action_cell is not None or requirement_text_cell is not None else prefix, {}).setdefault(attr, []).extend(lst)
        if not groups:
            groups[""] = {}

        parts = []
        for kc in key_cells:
            hm = _header_parts(kc.header or "")[0].lower().split()
            val = kc.value.strip()
            parts.append(f"{_header_parts(kc.header or '')[0]}: {val}" if hm and hm[-1] in DIMENSION_WORDS and hm[-1] not in val.lower() else val)
        key_text = ", ".join(parts)
        key_obj = key_cells[0].value.strip() if key_cells else None

        expectation_attrs: Dict[str, str] = {}
        expectation_params: Dict[str, str] = {}
        expectation_modality: Optional[str] = None
        if requirement_text_cell is not None:
            expectation = requirement_text_cell.value.strip()
            parsed = self.parser.parse(expectation)
            synthetic_modality = False
            first_word = re.match(r"([A-Za-z][A-Za-z-]*)", expectation)
            if not parsed.segments and first_word and is_known_verb(first_word.group(1)):
                parsed = self.parser.parse(f"Records must {expectation}")
                synthetic_modality = True
            if parsed.segments:
                segment = parsed.segments[0]
                expectation_attrs["action"] = segment.surface.lower()
                if segment.object:
                    expectation_attrs["object"] = segment.object
                if not synthetic_modality and parsed.modality_explicit:
                    expectation_modality = parsed.modality
                for name, value in segment.params.items():
                    if value and not name.startswith("_") and name != "approver":
                        expectation_params[name] = (
                            _normalize_table_duration(value) if name == "retention_period" else value
                        )

        frags: List[RequirementFragment] = []
        for prefix, amap in groups.items():
            attrs: Dict[str, str] = {"modality": "unknown"}
            if expectation_modality:
                attrs["modality"] = expectation_modality
            acells: Dict[str, List[TableCell]] = {}
            ptypes: Dict[str, str] = {}
            review_reasons: List[str] = []
            if info.get("uncertain"):
                review_reasons.append(info.get("uncertainty_reason") or "Table layout is uncertain.")
            review_reasons.append("Table row does not state an obligation modality.")
            for attr, lst in amap.items():
                subs = [((sub or (_header_parts(c.header or "")[0] if len(lst) > 1 else "")), c.value.strip()) for c, sub in lst]
                acells[attr] = [c for c, _ in lst]
                if len(lst) == 1:
                    attrs[attr] = subs[0][1]
                elif attr == "retention_period":
                    attrs[attr] = " and ".join(f"{v} {l.lower()}".strip() if l else v for l, v in subs)
                else:
                    attrs[attr] = "; ".join(f"{v} ({l})" if l else v for l, v in subs)
                ptypes[attr] = attr
            if actor_cells:
                attrs["actor"] = actor_cells[0].value.strip()
                acells["actor"] = [actor_cells[0]]
            if exc_cells:
                attrs["exception"] = exc_cells[0].value.strip()
                acells["exception"] = [exc_cells[0]]
            if cond_cells:
                attrs["condition"] = cond_cells[0].value.strip()
                acells["condition"] = [cond_cells[0]]
            if action_cell is not None and requirement_text_cell is None:
                v = action_cell.value.strip()
                attrs["action"] = attrs["object"] = attrs["scope"] = v
                acells["action"] = acells["object"] = acells["scope"] = [action_cell]
            if requirement_text_cell is not None:
                if identifier_cell is not None:
                    attrs["source_identifier"] = identifier_cell.value.strip()
                    acells["source_identifier"] = [identifier_cell]
                attrs["requirement_text"] = requirement_text_cell.value.strip()
                acells["requirement_text"] = [requirement_text_cell]
                for name, value in expectation_attrs.items():
                    attrs[name] = value
                    acells[name] = [requirement_text_cell]
                for name, value in expectation_params.items():
                    attrs[name] = value
                    acells[name] = [requirement_text_cell]
                    ptypes[name] = name
                if key_cells:
                    attrs["scope"] = key_text
                    acells["scope"] = list(key_cells)
                if not attrs.get("object") and key_obj:
                    attrs["object"] = key_obj
                    acells["object"] = list(key_cells)
            elif identifier_cell is not None:
                attrs["source_identifier"] = identifier_cell.value.strip()
                acells["source_identifier"] = [identifier_cell]
                if key_cells:
                    attrs["object"] = key_obj or ""
                    attrs["scope"] = key_text
                    acells["scope"] = acells["object"] = list(key_cells)
            else:
                if "retention_period" in attrs:
                    attrs["action"] = "retain"
                elif prefix and is_known_verb(prefix.split()[0]):
                    attrs["action"] = prefix.strip()
                else:
                    review_reasons.append("Table row has no explicit action; action left unknown.")
                if key_obj:
                    attrs["object"] = key_obj
                    attrs["scope"] = key_text
                    acells["scope"] = acells["object"] = list(key_cells)
            if "deadline" in attrs:
                attrs.setdefault("time_period", attrs["deadline"])
            lem = verb_lemma(attrs["action"].split()[0]) if attrs.get("action") else None
            frags.append(RequirementFragment(
                fragment_id="", text=block.text, block_id=block.block_id, block_type=BlockType.TABLE_ROW,
                section_id=block.section_id, section_number=block.section_number, section_title=block.section_title,
                page=block.page, order_index=block.order_index, table_id=block.table_id, row_index=block.row_index,
                column_headers=list(block.column_headers or (block.table_data[0] if block.table_data else [])),
                row_header=key_obj, attribute_cells=acells, extraction_method="table_header_mapping", is_anchor=False,
                fragment_kind="table_row", obligation_strength=0.0, review_reasons=review_reasons,
                primary_attribute=AttributeType.FREQUENCY if ("frequency" in attrs and "action" not in attrs) else AttributeType.ACTION,
                attributes=attrs, table_param_types=ptypes, action_lemma=lem, action_class=verb_class(lem) if lem else None))
        return frags
