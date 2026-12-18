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
from .command_discovery import command, implicit_duty, role_duty, semantic_score
from .models import UnclassifiedStatement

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
from .models import TABLE_MISSING_ACTION, TABLE_MISSING_MODALITY
from .models import AttributeType, BlockType, ParsedDocument, RequirementFragment, TableCell
from .taxonomy import TerminologyNormalizer

I = re.IGNORECASE

HEADER_RULES: List[Tuple[str, re.Pattern]] = [
    ("source_identifier", re.compile(r"^(?:requirement|control)\s+(?:id|identifier|reference|ref|number|no\.?)$", I)),
    ("requirement", re.compile(r"^requirement$", I)),
    ("requirement_text", re.compile(r"^(?:control\s+(?:expectation|description|objective|statement|requirement)|requirement\s+(?:description|text|statement))$", I)),
    ("retention_start_point", re.compile(r"start\s*point|retention\s+start|commence|clock\s+start", I)),
    ("retention_period", re.compile(r"retention|retain|archiv(?:e|al|ing)\s+(?:period|duration|term)|storage\s+period|keep\b|disposal\s+after", I)),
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

    def __init__(self, normalizer: Optional[TerminologyNormalizer] = None, *, embedding_provider=None) -> None:
        self.embedding_provider = embedding_provider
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
        omitted = parsed_doc.metadata["unclassified_statements"] = []
        current_role_heading: Optional[str] = None
        preceding_actor: Optional[str] = None
        last_section_id: Optional[str] = None
        pending_lead = None  # (lead text, block)
        sent_counter = 0

        table_leads = self._mandatory_table_leads(parsed_doc)
        lead_by_table = {tid: bid for bid, (tid, _) in table_leads.items()}
        # Rejoin short scope tails separated from a role paragraph by PDF page furniture.
        tails = {}
        previous = None
        for item in parsed_doc.blocks:
            if re.search(r"\|.*\bPage\s+\d+$", item.text):
                continue
            if (previous and previous.section_id == item.section_id and previous.page != item.page
                    and not previous.text.rstrip().endswith(".")
                    and re.fullmatch(r"within (?:their|its) (?:remit|mandate|authority)\.", item.text.strip(), I)):
                tails[previous.block_id] = item.text.strip()
                tails[item.block_id] = None
            previous = item
        for block in parsed_doc.blocks:
            if block.section_id != last_section_id:
                current_role_heading = None
                preceding_actor = None
                pending_lead = None
                last_section_id = block.section_id
            if block.block_type == BlockType.CAPTION or re.search(r"\|.*\bPage\s+\d+$", block.text):
                continue
            if block.block_type == BlockType.HEADING:
                pending_lead = None
                label = re.sub(r"^(?:#+\s*)?(?:\d+(?:\.\d+)*\.?\s+)?", "", block.text)
                current_role_heading = self._role_in(label)
                # A process heading does not assign ownership to management.
                if re.search(r"\bmanagement\s*:?$", label, I) and not re.fullmatch(
                        r"(?:(?:senior|executive|bank|general) )?management:?", label, I):
                    current_role_heading = None
                preceding_actor = None
                continue

            if block.block_id in tails and tails[block.block_id] is None:
                continue
            text = (block.text.strip() + " " + tails.get(block.block_id, "")).strip()
            if (block.block_type == BlockType.PARAGRAPH and len(text.split()) <= 8
                    and re.search(r"\b(?:responsibilities|roles|duties)\b", block.section_title or "", I)
                    and not text.endswith(".") and not MODAL_RE.search(text)):
                current_role_heading = text.rstrip(":")
                pending_lead = None
                continue
            if block.block_id in table_leads:
                pending_lead = None
                lead = RequirementFragment(
                    fragment_id="", block_id=block.block_id, block_type=block.block_type,
                    text=table_leads[block.block_id][1], section_id=block.section_id, section_number=block.section_number,
                    section_title=block.section_title, page=block.page, order_index=block.order_index,
                    primary_attribute=AttributeType.REFERENCE, fragment_kind="table_lead",
                    is_anchor=False, attributes={"modality": "must"},
                    extraction_method="mandatory_table_lead",
                )
                self._register(lead, fragments, document_id, parsed_doc.document_name, block)
                text = text[:-len(lead.text)].strip()
                if not text:
                    continue
            if block.block_type == BlockType.LIST_ITEM and pending_lead is None:
                text = re.sub(r"^(?:[-*•]|\d+[.)]|\([a-zA-Z0-9]+\)|[a-zA-Z][.)])\s+", "", text)
            if (block.block_type == BlockType.PARAGRAPH and current_role_heading
                    and not text.endswith(":") and not MODAL_RE.search(text)):
                current_role_heading = None
            if block.block_type == BlockType.PARAGRAPH and len(text) < 80 and text.endswith(":") and not MODAL_RE.search(text):
                cand = text.rstrip(":").strip()
                if self._role_in(cand) or len(cand.split()) <= 5:
                    current_role_heading = self._role_in(cand) or cand
                    pending_lead = None
                    continue

            if block.block_type == BlockType.TABLE_ROW:
                # PDF cover sheets sometimes become two-column tables with the
                # policy identifier in the header. Keep the table for audit.
                headers = block.column_headers or []
                if (len(headers) == 2 and re.fullmatch(r"(?:document|policy)\s+id\s*:?", headers[0].strip(), I)
                        and headers[1].strip().casefold() == (document_id or "").casefold()
                        and not MODAL_RE.search(text)):
                    block.metadata["intentionally_ignored"] = True
                    continue
                info = table_info.get(block.table_id or "", {})
                lead_id = lead_by_table.get(block.table_id)
                contextual = self._contextual_row(block, info, has_lead=bool(lead_id))
                for frag in ([contextual] if contextual else self._analyze_table_row(block, info)):
                    if contextual or frag.attributes.get("retention_period"):
                        frag.lead_in_block_id = lead_by_table.get(block.table_id)
                    self._register(frag, fragments, document_id, parsed_doc.document_name, block)
                continue
            if block.block_type not in (BlockType.LIST_ITEM, BlockType.PARAGRAPH, BlockType.FOOTNOTE):
                continue

            if block.block_type == BlockType.LIST_ITEM and pending_lead is not None:
                lead_text, lead_block = pending_lead
                item = re.sub(r"^(?:[-*•]|\d+[.)]|\([a-zA-Z0-9]+\)|[a-zA-Z][.)])\s+", "", text).rstrip(" ;.,")
                item = re.sub(r"\s+(?:and|or)$", "", item)
                sent_counter += 1
                if EVIDENCE_LIST_RE.search(lead_text) or re.search(r"following records must be retained", lead_text, I):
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

            if not block.section_id and re.match(r"^(?:review cycle|review frequency)\s*:", text, I):
                continue
            sentences = split_sentences(text)
            for si, raw in enumerate(sentences):
                if si == len(sentences) - 1 and raw.rstrip().endswith(":") and MODAL_RE.search(raw):
                    pending_lead = (raw.rstrip(), block)
                    if EVIDENCE_LIST_RE.search(raw) or re.search(r"following records must be retained", raw, I):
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
                before = len(fragments)
                parts = self._split_compound_obligations(raw)
                commands = [p.strip() for p in raw.split(";")]
                if len(commands) > 1 and all(command(p, block) for p in commands):
                    parts = commands
                elif command(raw, block):
                    parts = [raw]
                for part in parts:
                    indicative = implicit_duty(part, block)
                    inferred = indicative or command(part, block)
                    sentences_to_parse = [inferred[0]] if inferred else self._expand_shared_subject(part)
                    for sent in sentences_to_parse:
                        if not inferred and (len(sent) < 8 or (DESCRIPTIVE_INTRO_RE.match(sent) and not MODAL_RE.search(sent))):
                            continue
                        sent_counter += 1
                        clause = self.parser.parse(sent, allow_no_modal_obligation=True)
                        subject = (clause.subject or "").strip().lower()
                        pronoun_subject = subject.split(maxsplit=1)[0] if subject else ""
                        inherited_actor = current_role_heading
                        if pronoun_subject in {"it", "they", "this", "these", "those", "such", "which", "who"}:
                            inherited_actor = inherited_actor or preceding_actor
                        for frag in self._fragments_from_sentence(
                            sent, block, inherited_actor, sent_counter, display_text=part
                        ):
                            if inferred and frag.is_anchor:
                                frag.text = raw
                                if indicative:
                                    frag.extraction_method = "implicit_duty"
                                    frag.attributes["modality"] = inferred[1].replace(" ", "_")
                                    frag.attributes["modality_basis"] = block.section_title or "No heading"
                                    frag.attributes["clause_text"] = part
                                    frag.review_reasons.append(
                                        "Present-tense statement without explicit modality. Verify obligation and scope.")
                                    if inferred[1] == "unknown":
                                        frag.obligation_strength = 0.0
                                else:
                                    frag.extraction_method = "contextual_imperative"
                                    frag.attributes["modality_basis"] = f"Command under {block.section_title}"
                                    frag.review_reasons.append(f"Inferred '{inferred[1]}' from imperative wording and section heading.")
                                if frag.action_lemma == "back" and re.match(r"back up\b", part, I):
                                    frag.action_lemma = frag.attributes["action"] = "back up"
                                    for key in ("object", "scope"):
                                        if key in frag.attributes:
                                            frag.attributes[key] = frag.attributes[key].removeprefix("up ")
                            if part != raw and frag.is_anchor:
                                frag.attributes.setdefault("clause_text", part)
                                frag.text = raw
                            self._register(frag, fragments, document_id, parsed_doc.document_name, block)
                        if not inferred and clause.actor and pronoun_subject not in {"it", "they", "this", "these", "those", "such", "which", "who"}:
                            preceding_actor = clause.actor
                if len(fragments) == before and len(raw.split()) >= 2:
                    omitted.append(UnclassifiedStatement(
                        document_id=document_id, document_name=parsed_doc.document_name,
                        section_title=block.section_title, page=block.page, block_id=block.block_id,
                        text=raw, semantic_similarity=semantic_score(self.embedding_provider, raw, block.section_title)))
        omitted.sort(key=lambda s: s.semantic_similarity or 0, reverse=True)
        observed = sum(bool(b.metadata.get("observation_row")) for b in parsed_doc.blocks)
        if observed:
            message = (f"{parsed_doc.document_name} contains {observed} observed result rows. "
                       "They were kept as source data and excluded from policy requirements. "
                       "Use Evidence Management for evaluation.")
            if message not in parsed_doc.warnings:
                parsed_doc.warnings.append(message)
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
    def _scoped_schedules(sent: str) -> List[str]:
        """Expand only parallel schedules. Keep the unsplit sentence as evidence."""
        text = sent.rstrip(".")
        if ";" in text:
            parts = re.split(r";\s*(?:and\s+)?", text, flags=I)
            duration = r"within \d+ (?:calendar |business |working )?(?:days?|hours?|weeks?)"
            first = re.fullmatch(
                rf"(critical|high|medium|low|urgent|severe|priority \d+|p\d+)"
                rf"( [^;]+? (?:must|shall|should) be [^;]+?) ({duration})", parts[0], I)
            others = [re.fullmatch(rf"([\w-]+(?: \d+)?) ({duration})", p, I) for p in parts[1:]]
            if first and all(others):
                return [parts[0] + "."] + [f"{m[1]}{first[2]} {m[2]}." for m in others]
            return []
        freq = r"(?:at least )?(?:daily|weekly|monthly|quarterly|semi-?annually|annually)"
        scoped = re.fullmatch(rf"(.+? (?:must|shall|should) .+?) ({freq}) for ([^,;]+?) and ({freq}) for ([^,;]+)", text, I)
        if scoped:
            return [f"{scoped[1]} for {scoped[i+1]} {scoped[i]}." for i in (2, 4)]
        pair = re.fullmatch(
            rf"(.+? (?:must|shall|should) )([a-z]+) (.+?) ({freq}) and (.+?) ({freq})", text, I)
        if not pair or not is_known_verb(pair[2]) or pair[2].lower() == "be":
            return []
        subject, verb, obj, cadence, next_part, second = pair.groups()
        # "review accounts quarterly and confirm inventory annually"
        if obj.split()[0].lower() == next_part.split()[0].lower():
            return [f"{subject}{verb} {item} {period}." for item, period in
                    ((obj, cadence), (next_part, second))]
        if is_known_verb(next_part.split()[0]):
            return [f"{subject}{verb} {obj} {cadence}.", f"{subject}{next_part} {second}."]
        return []

    @staticmethod
    def _expand_shared_subject(sent: str) -> List[str]:
        """Parse each modal separately while keeping the original sentence for traceability."""
        schedules = FragmentExtractor._scoped_schedules(sent)
        if schedules:
            return schedules
        # "A mismatch requires investigation and must not be treated as ..."
        # shares the event, not the entire preceding predicate.
        event = re.fullmatch(
            r"(.+?)\s+(requires?\s+(?:investigation|review|approval|escalation|verification))"
            r"\s+and\s+((?:must|shall|should|may)\s+.+)", sent, I)
        if event:
            return [f"{event[1]} {event[2]}.", f"{event[1]} {event[3]}"]
        modal = MODAL_RE.search(sent)
        if not modal or not modal.start():
            return [sent]
        parts = re.split(r",?\s+(?:but|and)\s+(?=(?:must|shall|should|may)\b)", sent, flags=I)
        subject = sent[:modal.start()]
        return [parts[0]] + [subject + part for part in parts[1:]]

    @staticmethod
    def _split_compound_obligations(sent: str) -> List[str]:
        if ";" in sent and FragmentExtractor._scoped_schedules(sent):
            return [sent]
        # A second passive subject may omit the shared modal and auxiliary.
        parallel = re.fullmatch(
            r"(.+?\b(must|shall|should) (?:be \w+ed|have)\b.*?) and "
            r"((?:[a-z-]+ ){1,3}(?:and [a-z-]+ )?)(removed|controlled|investigated|tracked|"
            r"verified|recorded|reviewed|retained|reported)([.]| (?:at|to|against|within|by|for) .+)", sent, I)
        if parallel and not re.search(r"\b(?:if|unless|where|when|or)\b", parallel[1], I):
            subject = parallel[3].strip()
            if not re.match(r"^(?:\w+ly|\w+ed|by|for|in|to|with)\b", subject, I) or re.search(
                    r"\b(?:devices|traffic|requests|credentials|media)\b", subject, I):
                return [parallel[1] + ".", f"{subject} {parallel[2]} be {parallel[4]}{parallel[5]}"]
        negative = re.fullmatch(r"(.+?) (must|shall) be (kept .+?) and not (\w+ed\b.+)", sent, I)
        if negative:
            return [f"{negative[1]} {negative[2]} be {negative[3]}.",
                    f"{negative[1]} {negative[2]} not be {negative[4]}"]
        series = re.fullmatch(
            r"(.+?\b(?:must|shall|should) be )((?:(?:\w+ly )?[\w-]+ed, )+"
            r"(?:\w+ly )?[\w-]+ed,? and (?:\w+ly )?[\w-]+ed)([.]| (?:with|to) .+)", sent, I)
        if series:
            verbs = re.split(r",? and |, ", series[2])
            if series[3].startswith(" to "):
                return [series[1] + v + "." for v in verbs[:-1]] + [series[1] + verbs[-1] + series[3]]
            return [series[1] + v + series[3] for v in verbs]
        # Adjectives and participles can share a passive auxiliary. Separate
        # independently testable predicates before extracting their timing.
        mixed = re.fullmatch(
            r"(.+?\b(?:must|shall|should) be )"
            r"(time-bound|verifiable|individual, attributable|logged)"
            r"(?:, (risk-assessed))?,? and "
            r"((?:reviewed|limited|supported|subject to (?:independent )?review)\b.*)", sent, I)
        if mixed and not re.search(r"\b(?:unless|except|only if)\b", mixed[4], I):
            return [mixed[1] + part.rstrip(".") + "." for part in mixed.groups()[1:] if part]
        # A first mandatory step followed by two alternative ways to finish.
        choice = re.fullmatch(
            r"(.+?\b(?:must|shall|should) be )(\w+ed) and (\w+ed or \w+ed\b.*)", sent, I)
        if choice and is_known_verb(choice[2]):
            return [choice[1] + choice[2] + ".", choice[1] + choice[3]]
        # Separate postconditions on the individual passive actions before
        # carving timing phrases, so a qualifier cannot spill into a sibling.
        passive = re.match(r"^(.+?\b(?:must|shall|should) (?:not )?be )(.+)$", sent, I)
        if passive:
            # A comma alone often introduces a modified noun ("approved record
            # count"). Only split comma lists of verbs ending in a conjunction.
            pieces = re.split(r",?\s+and\s+(?=[\w-]+ed\b)", passive[2])
            if len(pieces) > 1 and re.match(r"^[\w-]+ed,\s*[\w-]+ed\b", pieces[0], I):
                pieces = re.split(r",\s*(?=[\w-]+ed\b)", pieces[0]) + pieces[1:]
            # Do not change the scope of a trailing exception or shared deadline.
            known = all(is_known_verb(part.split()[0].rstrip(".")) or
                        verb_lemma(part.split()[0]) in {"minimize", "process"} or
                        re.match(r"^(?:supported by|linked to)\b", part, I) for part in pieces)
            independent = all(len(part.split()) > 1 for part in pieces)
            explicit_agent = any(re.match(r"[\w-]+ed by ", part, I) for part in pieces)
            guarded = re.search(r"\b(?:unless|except|until|only if)\b", passive[2], I)
            if not independent and re.search(r"\bwithin\b", passive[2], I):
                return [sent]
            qualified_tail = len(pieces) > 2 and all(len(part.split()) > 1 for part in pieces[1:])
            if (len(pieces) > 1 and known and (independent or explicit_agent or qualified_tail)
                    and not guarded and not re.search(r"\bor\s+[\w-]+ed\s+(?:and|or)\b", passive[2], I)):
                return [passive[1] + part.rstrip(".") + "." for part in pieces]
        # A second named subject and modal start a separate duty.
        boundary = re.search(r"\s+and\s+(?=(?:(?:any|the|each|all|a|an)\s+[^,;.]{1,70}?|[a-z-]+s)\s+(?:must|shall|should|may)\b)", sent, I)
        if (boundary and MODAL_RE.search(sent[:boundary.start()])
                and not re.search(r"\b(?:which|that|who|whose)\b", sent[boundary.end():].split(" must")[0], I)):
            return [sent[:boundary.start()].rstrip(",") + ".", sent[boundary.end():]]
        if ";" in sent and all(re.search(r"\b(?:requires?|must|shall|may|prohibited)\b", x, I) for x in sent.split(";")):
            return [x.strip().rstrip(".") + "." for x in sent.split(";")]
        parts = re.split(r"(?:;\s+|,\s+(?:and|but|while)\s+(?!must\b|shall\b|should\b|may\b)(?=[A-Za-z\"(]))", sent)
        if len(parts) < 2:
            return [sent]
        if len([p for p in parts if MODAL_RE.search(p)]) >= 2:
            return [p.strip() for p in parts if len(p.strip()) >= 8]
        return [sent]

    @staticmethod
    def _action_clauses(sent, pc, segments):
        """Narrow simple coordinated predicates without changing the source quotation."""
        if len(segments) < 2 or not pc.modal_text or pc.wrapper:
            return {}
        if len(segments) == 2 and all(s.voice == "active" for s in segments):
            # "responsible for executing and monitoring backups" shares the object.
            pair = rf"\b{re.escape(segments[0].surface)}\s+and\s+{re.escape(segments[1].surface)}\b"
            if segments[0].object == segments[1].object and re.search(pair, sent, I):
                return {id(s): re.sub(pair, s.surface, sent, count=1, flags=I) for s in segments}
        if any(s.voice != "active" for s in segments):
            # Adjacent verbs share the subject and any trailing restrictions.
            if len(segments) == 2 and all(s.voice == "passive" for s in segments):
                join = "(?:or|and)" if pc.modality == "must_not" else "and"
                pair = rf"\b{re.escape(segments[0].surface)}\s+{join}\s+{re.escape(segments[1].surface)}\b"
                m = re.search(pair, sent, I)
                if m:
                    first = sent[:m.start()] + segments[0].surface
                    tail = sent[m.end():]
                    if re.match(r" (?:for|against|to|by|from|using)\b", tail, I) and pc.modality != "must_not":
                        tail = "."
                    return {id(segments[0]): first + tail,
                            id(segments[1]): sent[:m.start()] + segments[1].surface + sent[m.end():]}
            return {}
        if (pc.exceptions or pc.dependencies or any(not sent.startswith(c) for c in pc.conditions)
                or any(set(s.params) - {"reference", "evidence_requirement"} for s in segments)):
            return {}
        first = re.search(rf"\b{re.escape(pc.modal_text)}\s+(?={re.escape(segments[0].surface)}\b)", sent, I)
        if not first:
            return {}
        prefix = sent[:first.end()]
        tail = sent[first.end():]
        clauses = {}
        for current, following in zip(segments, segments[1:]):
            boundary = re.search(rf"(?:,\s*(?:(?:and|or)\s+)?|\s+(?:and|or)\s+)(?={re.escape(following.surface)}\b)", tail, I)
            if not boundary or len(tail[:boundary.start()].split()) < 2:
                return {}
            clauses[id(current)] = prefix + tail[:boundary.start()].rstrip() + "."
            tail = tail[boundary.end():]
        if segments[-1].object in ("it", "them") and segments[0].object:
            tail = re.sub(r"^(\S+\s+)(it|them)\b", lambda m: m[1] + "the " + segments[0].object, tail, flags=I)
        clauses[id(segments[-1])] = prefix + tail
        return clauses

    # ------------------------------------------------------------------ prose
    def _fragments_from_sentence(self, sent, block, inherited_actor, sentence_index, display_text=None, lead_block_id=None) -> List[RequirementFragment]:
        pc = self.parser.parse(sent, allow_no_modal_obligation=True)
        role_item = False
        if inherited_actor and block.block_type == BlockType.LIST_ITEM and not MODAL_RE.search(sent):
            first = sent.split()[0] if sent.split() else ""
            if first and (is_known_verb(first) or (first.endswith("s") and re.search(
                    r"\b(?:responsibilities|roles|duties)\b", block.section_title or "", I))) and not first.lower().endswith(("ed", "ing")):
                # Present-tense duties under a role label share that role as subject.
                verb = verb_lemma(first) if is_known_verb(first) else first.lower().removesuffix("s")
                pc = self.parser.parse(f"{inherited_actor} must {verb}{sent[len(first):]}")
                display_text = sent
                role_item = True
        base = dict(
            text=display_text or pc.original, block_id=block.block_id, block_type=block.block_type,
            section_id=block.section_id, section_number=block.section_number, section_title=block.section_title,
            page=block.page, order_index=block.order_index, clause_id=pc.clause_id,
            sentence_index=sentence_index, lead_in_block_id=lead_block_id,
        )
        refs = [f"{r.kind}:{i}" for r in pc.refs for i in r.ids]
        anaph = [f"{a.kind}:{a.noun}" for a in pc.anaphors]
        hints = [a.surface for a in pc.anaphors]

        if not MODAL_RE.search(sent) and not inherited_actor:
            role = role_duty(sent, block.section_title)
            if role:
                actor = role[1]
                parts = re.split(r" and (?=(?:coordinate|retain|review|monitor|report|approve|verify|track|"
                                 r"inspect|record|submit|validate|confirm|prepare|collect|document|assign|check)s? )",
                                 role[2].rstrip("."), flags=I)
                duties = []
                for part in parts:
                    verb, _, obj = part.partition(" ")
                    if not obj:
                        # Shared object in e.g. "Managers review and approve requests".
                        obj = parts[-1].partition(" ")[2]
                    action = "publish" if verb.lower() == "publishes" else verb.lower().removesuffix("s")
                    clause = f"{actor} must {action} {obj}."
                    attrs = {"actor": actor, "modality": "must", "action": action,
                             "object": obj, "scope": obj, "clause_text": clause}
                    # Parse each duty independently so its qualifiers do not
                    # propagate to the other duties of the same role.
                    parsed = self.parser.parse(clause)
                    if len(parsed.segments) == 1 and parsed.segments[0].lemma == action:
                        segment = parsed.segments[0]
                        if segment.object:
                            attrs["object"] = segment.object
                            attrs["scope"] = segment.scope or segment.object
                        for key in ("frequency", "deadline", "retention_period", "retention_start_point",
                                    "approval_requirement", "evidence_requirement", "method"):
                            if segment.params.get(key):
                                attrs[key] = segment.params[key]
                        for key, phrases in (("condition", parsed.conditions), ("exception", parsed.exceptions),
                                             ("dependency", parsed.dependencies), ("purpose", parsed.purposes)):
                            if phrases:
                                attrs[key] = "; ".join(phrases)
                    duties.append(RequirementFragment(
                        fragment_id="", primary_attribute=AttributeType.ACTION_AND_SCOPE,
                        fragment_kind="obligation", is_anchor=True, action_lemma=action,
                        grammatical_subject=actor, extraction_method="role_statement",
                        attributes=attrs,
                        review_reasons=["Mandatory force inferred from a present-tense role assignment."], **base))
                return duties

        expiry = re.fullmatch(r"(.+?) (?:must|shall) expire\.?", sent, I)
        if expiry:
            return [RequirementFragment(fragment_id="", primary_attribute=AttributeType.ACTION_AND_SCOPE,
                fragment_kind="obligation", is_anchor=True, action_lemma="expire",
                attributes={"action": "expire", "modality": "must", "scope": expiry[1],
                            "object": expiry[1]}, **base)]
        state = re.fullmatch(r"(.+?) (must|shall) (not )?be (sole [\w -]+?|traceable to .+?)(?: (where .+?))?\.?", sent, I)
        if state:
            negative = bool(state[3])
            attrs = {"modality": "must_not" if negative else "must", "action": "be" if state[4].lower().startswith("sole ") else "trace",
                     "object": state[4], "scope": state[1]}
            if negative:
                attrs["actor"] = state[1]
            if state[5]:
                attrs["condition"] = state[5]
            return [RequirementFragment(fragment_id="", primary_attribute=AttributeType.ACTION_AND_SCOPE,
                fragment_kind="obligation", is_anchor=True, action_lemma=attrs["action"],
                grammatical_subject=state[1], attributes=attrs, **base)]

        quality = re.fullmatch(r"(.+?) (must|shall) be ((?:\w+, )+\w+,? and \w+)\.?", sent, I)
        if quality:
            states = re.split(r",? and |, ", quality[3].lower())
            if all(s in {"complete", "accurate", "retrievable", "available", "accessible",
                         "consistent", "current", "reliable", "readable"} for s in states):
                return [RequirementFragment(
                    fragment_id="", primary_attribute=AttributeType.ACTION_AND_SCOPE,
                    fragment_kind="obligation", is_anchor=True, action_lemma=s,
                    attributes={"modality": "must", "action": s, "object": quality[1], "scope": quality[1],
                                "clause_text": f"{quality[1]} {quality[2]} be {s}."}, **base) for s in states]
        required = re.fullmatch(r"(.+?) requires? (?:((?:.+? )?(?:review|justification|owners and target dates)))\.?", sent, I)
        if required and not MODAL_RE.search(sent) and not re.search(r"\b(?:if|when|unless|where)\b", sent, I):
            return [RequirementFragment(fragment_id="", primary_attribute=AttributeType.ACTION_AND_SCOPE,
                fragment_kind="obligation", is_anchor=True, action_lemma="require",
                attributes={"action": "require", "modality": "must", "scope": required[1],
                            "object": required[2]}, **base)]

        # A named activity followed by its cadence is a schedule entry. In
        # particular "access" in "access reviews" is not an imperative verb.
        cadence = pc.params.get("frequency")
        if not cadence and len(pc.segments) == 1:
            cadence = pc.segments[0].params.get("frequency")
        if cadence and not (inherited_actor or refs or MODAL_RE.search(sent) or pc.clause_id):
            entry = re.fullmatch(
                rf"(.+?)(?:\s+(?:takes? place|occurs?)\s+|\s*:\s*|\s*,\s*){re.escape(str(cadence))}\.?",
                sent, I)
            if entry and (re.search(r"\b(?:takes? place|occurs?)\b", sent, I)
                          or re.match(r"^for ", sent, I)
                          or re.search(r"\b(?:calendar|schedule|frequencies)\b", block.section_title or "", I)):
                topic = re.sub(r"^for\s+", "", entry[1], flags=I).strip()
                return [RequirementFragment(
                    fragment_id="", primary_attribute=AttributeType.FREQUENCY, fragment_kind="qualifier",
                    is_anchor=False, attributes={"frequency": cadence, "schedule_activity": topic},
                    extraction_method="named_schedule", **base)]

        review = re.fullmatch(r"(.+?) (must|shall|should) be subject to ((?:independent )?review)\.?", sent, I)
        if review:
            return [RequirementFragment(
                fragment_id="", primary_attribute=AttributeType.ACTION_AND_SCOPE, fragment_kind="obligation",
                is_anchor=True, action_lemma="review", obligation_strength=1.0,
                attributes={"modality": pc.modality, "action": review[3], "object": review[1],
                            "scope": review[1]}, **base)]

        mandatory = re.fullmatch(r"(.+?) (?:is|are) mandatory for (.+?)\.?", sent, I)
        if mandatory:
            return [RequirementFragment(
                fragment_id="", primary_attribute=AttributeType.ACTION_AND_SCOPE,
                fragment_kind="obligation", is_anchor=True, action_lemma="require",
                attributes={"modality": "must", "action": "require", "object": mandatory[1],
                            "scope": mandatory[2]}, **base)]
        if pc.kind == "scope_statement" or (pc.kind == "applicability" and
                re.match(r"^(?:the )?requirements apply to", sent, I)):

            block.metadata["scope_statement_handled"] = True
            return []
        if (not pc.modality_explicit and re.search(r"\brequires?\s+.+\bapproval\b", sent, I)
                and not re.search(r"requires? (?:written |formal |prior )?approval (?:from|by)", sent, I)):
            parts = re.split(r"\s+requires?\s+", sent.rstrip("."), maxsplit=1, flags=I)
            if len(parts) == 2 and not MODAL_RE.search(sent):
                return [RequirementFragment(
                    fragment_id="", primary_attribute=AttributeType.ACTION_AND_SCOPE, fragment_kind="obligation",
                    is_anchor=True, action_lemma="require", attributes={"modality":"must", "scope":parts[0],
                    "action":"require", "object":parts[1], "approval_requirement":parts[1]}, **base)]
        # A required noun phrase can express an obligation without a modal verb.
        duty = re.fullmatch(
            r"(.+?)\s+requires?\s+((?:(?:at least|a|an|one|two|three|four|\d+|distinct|independent|"
            r"separate|written|formal|prior|additional|documented|manual)\s+)*"
            r"(?:approvals?|investigation|review|verification|escalation|authorization))"
            r"(?:(?:\s*:\s*|\s+(?:from|by)\s+)(.+?))?\.?", sent, I)
        if duty and not MODAL_RE.search(sent):
            subject, requirement, parties = duty.groups()
            attrs = {"modality": "must", "action": "require", "scope": subject, "object": requirement}
            if re.search(r"approval|authorization", requirement, I):
                attrs["approval_requirement"] = requirement + (f": {parties}" if parties else "")
            if display_text and display_text != sent:
                attrs["clause_text"] = sent
            return [RequirementFragment(
                fragment_id="", primary_attribute=AttributeType.ACTION_AND_SCOPE, fragment_kind="obligation",
                is_anchor=True, grammatical_subject=subject, action_lemma="require",
                obligation_strength=1.0, attributes=attrs, extraction_method="required_noun_phrase", **base)]
        if pc.kind in {"descriptive", "parameter"}:
            # Explicit policy precedence and non-waiver statements have no modal.
            precedence = re.fullmatch(
                r"(?:However,\s*)?(.+?)\s+(overrides|takes precedence over|does not remove|does not waive)\s+(.+?)\.?",
                sent, I)
            if precedence:
                params = {}
                if pc.params.get("deadline"):
                    params["deadline"] = pc.params["deadline"]
                return [RequirementFragment(
                    fragment_id="", primary_attribute=AttributeType.EXCEPTION, fragment_kind="exception",
                    is_anchor=True, is_exception=True, attributes={
                        **params, "modality": "unknown", "scope": precedence[1], "action": precedence[2],
                        "object": precedence[3], "exception": sent,
                    }, review_reasons=["Confirm scope of the stated policy exception."], **base)]
        if pc.kind == "descriptive":
            support = self._supporting_statement(sent, base, refs)
            return [support] if support else []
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
            if re.search(r"\boutside (?:the )?scope of (?:this|the) (?:policy|standard)\b", sent, I):
                return [RequirementFragment(
                    fragment_id="", primary_attribute=AttributeType.EXCEPTION, fragment_kind="exception",
                    is_anchor=True, is_exception=True, attributes={
                        "modality": "unknown", "action": "outside scope", "object": pc.subject or "",
                        "exception": sent,
                    }, exempt_entities=pc.exempt_entities, **base)]
            # An independently labelled exemption has its own source identity.
            if pc.clause_id and pc.exempt_from and re.match(r"^Exception\s+", sent, I):
                subject = re.split(r"\s+(?=associated with|flagged with|marked under|whose\b)",
                                   pc.subject or "", maxsplit=1, flags=I)
                attrs = {"source_identifier": pc.clause_id, "modality": "unknown",
                         "action": "exempt from " + pc.exempt_from, "object": subject[0],
                         "exception": pc.original}
                if len(subject) > 1:
                    attrs["condition"] = subject[1]
                return [RequirementFragment(
                    fragment_id="", primary_attribute=AttributeType.EXCEPTION, fragment_kind="exception",
                    is_exception=True, is_anchor=True, attributes=attrs, exempt_entities=pc.exempt_entities,
                    exempt_from=pc.exempt_from, ref_targets=refs, **base)]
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
        if (len(segments) == 2 and segments[1].lemma == "alert"
                and re.search(r", alert (?:outcomes|volumes|logs|records|counts)\b", sent, I)):
            first, second = segments
            first.object = first.scope = f"{first.object}, {second.surface} {second.object}"
            segments = [first]
        if len(segments) == 1 and segments[0].voice == "passive" and pc.modality == "must":
            seg = segments[0]
            alt = re.search(r"\b" + re.escape(seg.surface) + r" or (?:\w+ly )+(\w+ed)\b", sent, I)
            if alt:
                seg.surface += " or " + alt[1]
                seg.lemma += " or " + verb_lemma(alt[1])
        if len(segments) > 1:
            alternative = (pc.modality != "must_not" and
                           re.search(r"\bor\s+(?:otherwise\s+)?(?:\w+ly\s+)*" +
                                     re.escape(segments[-1].surface) + r"\b", sent, I)
                           and not any(re.search(r"\band\s+" + re.escape(s.surface) + r"\b", sent, I)
                                       for s in segments[1:]))
            if alternative or (role_item and pc.wrapper):
                first = segments[0]
                if alternative:
                    first.surface = " or ".join(s.surface for s in segments)
                    first.lemma = " or ".join(s.lemma for s in segments)
                    if first.voice == "active":
                        first.object = first.scope = " or ".join(dict.fromkeys(s.object for s in segments if s.object))
                else:
                    first.surface = first.lemma = "ensure"
                    first.object = first.scope = sent.partition(" ")[2].rstrip(".")
                segments = [first]
        clauses = self._action_clauses(sent, pc, segments)
        conjuncts = pc.conjunct_info or []
        non_wrapper_segments = [s for s in segments if s.cls != "wrapper"]
        distribute = len(conjuncts) > 1 and (
            all(s.voice == "passive" for s in non_wrapper_segments)
            or all(s.voice == "active" for s in non_wrapper_segments)
        )
        # Shared head noun: "Public and partner APIs" has no actor named "Public".
        if distribute and re.match(
                r"^(?:public|private|internal|external|critical|sensitive|privileged|production) and "
                r"[\w-]+ (?:apis|systems|services|accounts|applications|environments|devices)$",
                pc.subject or "", I):
            distribute = False
        # Keep separately qualified populations ("external assets and assets
        # supporting ...") and retention objects individually traceable.
        if distribute and all(s.voice == "passive" for s in non_wrapper_segments):
            repeated_head = re.search(r"\b([a-z]+s)\s+and\s+\1\b", pc.subject or "", I)
            distribute = bool(repeated_head) or any(s.cls == "retention" for s in non_wrapper_segments)
            if re.search(r"\b(?:and|or) (?:recovery|archival|provisioning) evidence$", pc.subject or "", I):
                distribute = False
        if distribute and not any(self._role_in(c.text) for c in conjuncts) and all(
                s.voice == "active" for s in non_wrapper_segments) and re.search(
                r"\b(?:arrangements|activities|requirements|records|systems|procedures|repositories|updates)$", pc.subject or "", I):
            distribute = False
        for subj_info in (conjuncts if distribute else [None]):
            for seg in segments:
                if seg.cls == "wrapper" and not seg.object:
                    continue
                modality = pc.modality
                if modality == "unknown" and seg.lemma == "require" and re.search(
                        r"\b(?:is|are) required for\b", sent, I):
                    modality = "must"
                if modality == "unknown" and pc.wrapper:
                    modality = "must"
                attrs: Dict[str, str] = {"modality": modality}
                if pc.clause_id and re.match(r"^(?:Rule|Exception)\s+", sent, I):
                    attrs["source_identifier"] = pc.clause_id
                actor = pc.actor
                if seg.voice == "passive":
                    actor = seg.agent if (seg.agent and seg.cls != "approval") else (pc.actor if pc.wrapper else None)
                elif seg.lemma in self.parser.STATIVE_VERBS:
                    actor = pc.actor if pc.wrapper else None
                elif subj_info is not None:
                    actor = subj_info.text
                if seg.voice == "passive" and seg.cls == "approval" and seg.params.get("approver"):
                    actor = strip_determiner(seg.params["approver"])
                if role_item:
                    actor = inherited_actor
                if not actor and inherited_actor and (role_item or not self._role_in(pc.subject or "")):
                    actor = inherited_actor
                if actor and re.match(r"^(?:expansion|restoration|suspension|change|revocation) of\b", actor, I):
                    actor = None
                if actor and not self._role_in(actor) and re.search(
                        r"(?:\b(?:severity|rating|urgency|assessment|report|plan|request|notification|register|"
                        r"exception|access|treatment|review|testing|finding|findings|requirement|remediation|ticket|"
                        r"scan|record|process|outcome|critical|high|medium|low)|\bchanges? to .+)$", actor, I):
                    actor = None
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
                if id(seg) in clauses:
                    attrs["clause_text"] = clauses[id(seg)]
                elif display_text and display_text != sent and len(self._expand_shared_subject(display_text)) > 1:
                    attrs["clause_text"] = sent.rstrip(".") + "."
                if subj_info and pc.subject and pc.subject in sent:
                    attrs["clause_text"] = attrs.get("clause_text", sent).replace(pc.subject, subj_info.text, 1)
                obj, scope = seg.object, seg.scope
                if obj and obj.lower() in {"it", "them"} and seg is not segments[0] and segments[0].object:
                    obj = scope = segments[0].object
                if obj and seg.lemma == "follow" and seg.params.get("retention_period"):
                    obj = scope = re.sub(r"^for\s+", "", obj, flags=I)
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
                if seg.lemma == "exclude" and seg.voice == "passive":
                    exclusion = re.search(r"\bexcluded from (.+?)(?: until (.+?))?\.?$", sent, I)
                    if exclusion:
                        attrs["exception"] = sent
                        if exclusion[2]:
                            attrs["condition"] = "until " + exclusion[2]
                if seg.lemma == "prohibit" and re.match(r"^(?:direct )?exposure of\b", pc.subject or "", I):
                    # The prohibition supplies the modality, the nominal subject the action.
                    seg.lemma = "expose"
                    attrs["action"] = "expose"
                    attrs["object"] = attrs["scope"] = re.sub(
                        r"^(?:direct )?exposure of ", "", pc.subject, flags=I)
                if pc.dependencies:
                    attrs["dependency"] = "; ".join(pc.dependencies)
                    for dependency in pc.dependencies:
                        approval = re.search(r"(?:^following\s+|\band\s+)([^,;]+?\bsign[- ]?off)$", dependency, I)
                        if approval:
                            attrs.setdefault("approval_requirement", re.split(r"\s+and\s+", approval[1], flags=I)[-1])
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
                    extraction_method="role_heading_inheritance" if role_item or (inherited_actor and attrs.get("actor") == inherited_actor and not pc.actor) else "clause_grammar",
                    wrapper_donor=pc.wrapper, **base))
        return frags

    @staticmethod
    def _supporting_statement(sent: str, base: Dict, refs: List[str]) -> Optional[RequirementFragment]:
        """A statement without a modal that exempts, limits or defines part of a nearby rule.

        It becomes a supporting fragment (never a requirement of its own) so the associator
        can attach it. ``qualifies_term`` names the noun the host requirement must be about.
        """
        s = sent.strip().rstrip(".").strip()
        review = ["Supporting statement without a modal verb; confirm which requirement it qualifies."]

        def support(kind: str, attrs: Dict, **extra) -> RequirementFragment:
            primary = AttributeType.EXCEPTION if kind == "exception" else AttributeType.CONDITION
            return RequirementFragment(
                fragment_id="", primary_attribute=primary, fragment_kind=kind, is_anchor=False,
                is_exception=kind == "exception", attributes=attrs, ref_targets=refs,
                extraction_method="supporting_statement", review_reasons=list(review), **extra, **base)

        def definition(term: str) -> RequirementFragment:
            return RequirementFragment(
                fragment_id="", primary_attribute=AttributeType.SCOPE, fragment_kind="definition", is_anchor=False,
                attributes={"definition_term": term, "definition": sent.strip()},
                definition_term=term, definition_text=sent.strip(), extraction_method="supporting_statement", **base)

        # "Held records are never eligible for disposition (see Section 5)."
        m = re.fullmatch(r"(?P<who>.+?) (?:is|are) (?:never|not) (?:eligible|permitted|allowed) for "
                         r"(?P<what>[\w -]+?)(?:\s*\((?:see|per|as in)\b[^)]*\))?", s, I)
        if m:
            return support("exception", {"exception": sent.strip(), "qualifies_term": m["what"].strip()})
        # "No exception can shorten the seven-year retention period."
        m = re.fullmatch(r"No (?P<what>exception|exemption|waiver|extension|approval)s? "
                         r"(?:can|could|will|is permitted to|may be used to) .+", s, I)
        if m:
            return support("qualifier", {"condition": sent.strip(), "qualifies_term": m["what"].lower()})
        # "Where a record falls under more than one retention rule, the longest period applies."
        if re.fullmatch(r"Where .+?, the (?:longest|shortest|stricter|strictest|most restrictive|higher|highest|"
                        r"lower|lowest|later|earlier) .+? (?:applies|prevails|governs)", s, I):
            return support("qualifier", {"condition": sent.strip()})
        # "Moving a record to the archive does not shorten its retention."
        # ("does not reset/extend/waive ..." stays a binding rule: see obligation_recovery.)
        if re.fullmatch(r".+? (?:does|do) not (?:shorten|reduce|suspend|restart|end) .+", s, I):
            return support("qualifier", {"condition": sent.strip()})
        # "A batch is complete when ... matches its source."
        m = re.fullmatch(r"(?:A|An|The) (?P<term>[\w -]+?) is (?:considered )?(?:complete|completed|successful|valid|"
                         r"closed|resolved) (?:when|if|once) .+", s, I)
        if m:
            return support("qualifier", {"condition": sent.strip(), "qualifies_term": m["term"].split()[-1]})
        # "Each batch carries a number of the form ARC-YYYY-NNN, ..."
        m = re.match(r"Each (?P<thing>\w+) (?:carries|has|is given|receives|is assigned) (?:a|an) "
                     r"(?P<kind>number|identifier|id|reference|code) of the form\b", s, I)
        if m:
            return definition(f"{m['thing']} {m['kind']}".lower())
        # "A legal hold covers every record on the account, whatever its age."
        m = re.fullmatch(r"(?:A|An|The) (?P<term>[\w -]{3,40}?) covers .+", s, I)
        if m and m["term"].split()[-1].lower() not in {"policy", "standard", "procedure", "document",
                                                       "section", "guideline", "scope"}:
            return definition(m["term"].lower())
        return None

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
        return any(a.kind == "demonstrative" and (subj.lower().startswith(a.surface.lower())
                   or ("of " + a.surface.lower()) in subj.lower()) for a in anaphors)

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
    @staticmethod
    def _mandatory_table_leads(doc: ParsedDocument) -> Dict[str, Tuple[str, str]]:
        """Bind only the introductory sentence, even in a wrapped paragraph."""
        leads = {}
        previous = None
        intro = re.compile(
            r"(?:^|(?<=[.!?])\s+)((?:the\s+)?following\s+[^:;.]{0,100}?(?:requirements|frequencies|activities|"
            r"due diligence|assessments|schedules|targets)\s+(?:apply|applies|are mandatory|must be followed)\s*:"
            r"|(?:the\s+)?(?:standard\s+)?remediation (?:targets|deadlines) are (?:set out|listed|specified) below"
            r"[.:](?:\s+The clock starts .+)?)$", I)
        for block in doc.blocks:
            if block.block_type == BlockType.CAPTION:
                continue
            if (block.block_type == BlockType.TABLE_ROW and block.table_id and previous
                    and previous.section_id == block.section_id and previous.block_type == BlockType.PARAGRAPH):
                match = intro.search(previous.text.strip())
                if match:
                    leads[previous.block_id] = (block.table_id, match[1])
            previous = block
        return leads

    @staticmethod
    def _contextual_row(block, info, *, has_lead=True):
        """Interpret a policy matrix as one obligation per row, with cell-level sources."""
        cells = block.cells
        if not cells or len(cells) < 2:
            return None
        def column(pattern):
            return next((c for c in cells if re.search(pattern, c.header or "", I)), None)

        activity = column(r"\b(?:activity|task|procedure)\b")
        mandatory = column(r"^(?:mandatory|required) (?:activity|task|procedure|frequency|cadence|interval)$")
        if not has_lead and not (mandatory and activity):
            return None
        if any(re.search(r"\b(?:example|illustrative|observed|actual|optional|recommended)\b",
                         c.header or "", I) for c in cells):
            return None
        frequency = column(r"\b(?:frequency|cadence|interval)\b")
        condition = column(r"(?:condition|additional requirement|constraint)")
        severity = column(r"\bseverity\b")
        target = column(r"remediation (?:target|deadline|period)")
        profile = column(r"\b(?:access profile|supplier category|access type)\b")
        assessment = column(r"(?:minimum|required) assessment")
        repeat = column(r"reassessment|re-assessment")
        actor = column(r"^(?:responsible (?:role|party)|owner|actor)$")
        attrs = {"modality": "unknown"}
        sources = {}

        def put(key, cell, value=None):
            if cell and cell.value.strip():
                attrs[key] = value or " ".join(cell.value.split())
                sources[key] = [cell]

        put("actor", actor)
        if activity and frequency:
            if (activity is frequency or not frequency.value.strip() or
                    any(MODAL_RE.search(c.value) for c in (activity, frequency))):
                return None
            if not has_lead:
                # Header-only inference is restricted to complete schedules.
                # Leave richer or ambiguous layouts to the generic table parser.
                if any(c.value.strip() and c not in (activity, frequency, actor, condition) for c in cells):
                    return None
                if any(re.fullmatch(r"(?:n/?a|none|optional|tbd|[-–—])", c.value.strip(), I)
                       for c in (frequency, activity)):
                    return None
                attrs["modality"] = "must"
                sources["modality"] = [mandatory]
            put("object", activity)
            put("scope", activity)
            put("action", activity, "perform")
            put("frequency", frequency)
            put("condition", condition)
            kind = "activity"
        elif severity and target:
            put("scope", severity)
            put("object", target, "findings")
            put("action", target, "remediate")
            put("deadline", target)
            put("condition", column(r"escalation|additional condition"))
            kind = "remediation"
        elif profile and assessment and repeat:
            put("scope", profile)
            put("object", assessment)
            put("action", assessment, "assess")
            put("frequency", repeat)
            kind = "assessment"
        else:
            return None
        if not all(attrs.get(k) for k in ("object", "scope", "action")) or not (attrs.get("frequency") or attrs.get("deadline")):
            return None
        attrs["matrix_kind"] = kind
        return RequirementFragment(
            fragment_id="", text=block.text, block_id=block.block_id, block_type=block.block_type,
            section_id=block.section_id, section_number=block.section_number, section_title=block.section_title,
            page=block.page, order_index=block.order_index, table_id=block.table_id, row_index=block.row_index,
            column_headers=list(block.column_headers), row_header=attrs["scope"], attribute_cells=sources,
            primary_attribute=AttributeType.ACTION_AND_SCOPE, fragment_kind="table_row", is_anchor=False,
            obligation_strength=0.9 if not has_lead else 0.0,
            action_lemma=attrs["action"], attributes=attrs, extraction_method="contextual_table_row")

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
        # Results are observations, even when a system name such as "Archive"
        # would also match a retention header. Keep the raw table for inspection.
        headers = " | ".join(c.header or "" for c in cells)
        results = (re.search(r"\b(?:metrics?|measurements?|source values?|observations?)\b", headers, I)
                   and re.search(r"\b(?:results?|actuals?|observed|outcomes?|archive value)\b", headers, I))
        completed_run = (re.search(r"\b(?:batch|job|run)\b", headers, I)
                         and any(re.fullmatch(r"(?:run )?status", c.header or "", I)
                                 and re.fullmatch(r"completed|failed|succeeded|cancelled", c.value.strip(), I)
                                 for c in cells))
        if ((results or completed_run)
                and not re.search(r"\b(?:requirements?|expected|controls?|thresholds?|targets?|limits?)\b", headers, I)
                and not any(MODAL_RE.search(c.value) for c in cells)):
            block.metadata.update(intentionally_ignored=True, observation_row=True)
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
            review_reasons.append(TABLE_MISSING_MODALITY)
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
                    review_reasons.append(TABLE_MISSING_ACTION)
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
