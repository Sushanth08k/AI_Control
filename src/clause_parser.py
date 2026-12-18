"""Deterministic clause grammar for control / policy sentences.

A sentence is parsed in four passes (no LLM, no statistical model):

1. **Span carving** - adjuncts that modify an obligation (exceptions, conditions, deadlines, frequencies,
   retention periods, approvals, ordering constraints, purposes, cross-references) are located with
   anchored patterns and *removed* from the core clause so they cannot be mistaken for actor/object text.
2. **Core clause** - the remaining text is split on the deontic expression (must/shall/is required to/...)
   into subject and predicate.
3. **Predicate grammar** - voice (active / passive), verb segments for coordinated verbs, agent ("by X"),
   object and prepositional complement.
4. **Semantic roles** - actor vs. object is decided structurally (agent of a passive, subject of an
   active verb) rather than by matching a fixed list of role names.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from .command_discovery import COMMANDS
from .linguistics import (
    DERIVED_NOUNS,
    DURATION,
    MODAL_RE,
    NOMINAL_TO_VERB,
    NUM,
    UNIT,
    VERB_CLASS,
    clean_phrase,
    classify_modal,
    concept_stem,
    content_stems,
    head_noun,
    is_known_verb,
    looks_like_role,
    strip_determiner,
    verb_class,
    verb_lemma,
)

# ----------------------------------------------------------------------------------------------
# Data structures
# ----------------------------------------------------------------------------------------------


@dataclass
class Ref:
    kind: str  # section | table | appendix | document
    ids: List[str]
    text: str


@dataclass
class Anaphor:
    surface: str  # "these reviews"
    noun: str  # "reviews"
    kind: str  # demonstrative | pronoun


@dataclass
class NPInfo:
    text: str
    head: str = ""
    derived_head: Optional[str] = None  # results / records / evidence / approvals ...
    derived_stems: Set[str] = field(default_factory=set)  # activities the by-product comes from
    anaphors: List[Anaphor] = field(default_factory=list)


@dataclass
class VerbSegment:
    surface: str
    lemma: str
    cls: str  # retention | evidence | approval | notification | access | activity | request | disposal | wrapper
    voice: str  # active | passive
    object: Optional[str] = None  # head noun phrase acted upon
    scope: Optional[str] = None  # object plus qualifying phrase
    complement: Optional[str] = None  # "to the Incident Manager"
    scope_extra: Optional[str] = None  # "to production systems" (limits where the object applies)
    agent: Optional[str] = None  # "by X" (passive) / subject (active)
    stative_subject: Optional[str] = None
    params: Dict[str, str] = field(default_factory=dict)  # frequency, deadline, retention_period, ...
    refs: List[Ref] = field(default_factory=list)


@dataclass
class ParsedClause:
    original: str
    text: str
    clause_id: Optional[str] = None
    kind: str = "obligation"  # obligation | exception | applicability | scope_statement | definition | descriptive | pointer
    modality: str = "unknown"
    modal_text: Optional[str] = None
    modality_explicit: bool = False
    subject: Optional[str] = None
    subject_conjuncts: List[str] = field(default_factory=list)
    actor: Optional[str] = None
    actor_is_role: bool = False
    segments: List[VerbSegment] = field(default_factory=list)
    wrapper: bool = False  # "X is responsible for ensuring that ..."
    conditions: List[str] = field(default_factory=list)
    exceptions: List[str] = field(default_factory=list)
    dependencies: List[str] = field(default_factory=list)
    purposes: List[str] = field(default_factory=list)
    refs: List[Ref] = field(default_factory=list)
    anaphors: List[Anaphor] = field(default_factory=list)
    derived_stems: Set[str] = field(default_factory=set)  # subject is a by-product of these activities
    derived_head: Optional[str] = None
    exempt_entities: List[str] = field(default_factory=list)  # for exception sentences
    exempt_from: Optional[str] = None
    applies_to: Optional[str] = None
    definition_term: Optional[str] = None
    definition_text: Optional[str] = None
    scope_refs: List[Ref] = field(default_factory=list)  # "Sections 3 and 5 do not apply ..."
    conjunct_info: List[NPInfo] = field(default_factory=list)
    params: Dict[str, str] = field(default_factory=dict)
    review_reasons: List[str] = field(default_factory=list)
    note: bool = False


# ----------------------------------------------------------------------------------------------
# Patterns
# ----------------------------------------------------------------------------------------------
I = re.IGNORECASE
CLAUSE_PREFIX_RE = re.compile(r"^\s*(?:(?P<num>\d+(?:\.\d+)+\.?|\d+\.)|(?P<lst>\([a-zA-Z0-9]+\)|[a-zA-Z]\)))\s+(?P<rest>.+)$", re.S)
NOTE_PREFIX_RE = re.compile(r"^\s*(?:note|notes|footnote\s*\d*|\*+|†|‡)\s*[:\-]?\s*", I)

DEF_RE = re.compile(
    r"^[\"“'‘](?P<term>[^\"”'’]+)[\"”'’]\s+(?:means|refers\s+to|is\s+defined\s+as|shall\s+mean|are|is)\s+(?P<body>.+)$", I
)
DEF2_RE = re.compile(r"^(?P<term>[A-Z][\w\- ]{2,40}?)\s+(?:means|refers\s+to|is\s+defined\s+as|shall\s+mean)\s+(?P<body>.+)$")

EXCEPTION_SENT_RE = re.compile(
    r"\b(?:(?:is|are)\s+(?:(?:also|strictly)\s+)?(?:exempt(?:ed)?|excluded|excepted|out\s+of\s+scope)(?:\s+from)?|"
    r"(?:is|are)\s+outside\s+(?:of\s+)?(?:the\s+)?scope|"
    r"(?:do|does|shall)\s+not\s+apply(?:\s+to)?|not\s+applicable(?:\s+to)?|(?:is|are)\s+not\s+subject\s+to)\b",
    I,
)
APPLIES_RE = re.compile(r"\b(?:applies|apply|is\s+applicable|are\s+applicable)\s+(?:only\s+)?(?:to|for|in)\b", I)
GLOBAL_SUBJECT_RE = re.compile(
    r"^(?:this|the\s+following|these)\s+(?:policy|standard|document|guideline|procedure|framework|section|chapter|manual)\b", I
)
LOCAL_DEMONSTRATIVE_RE = re.compile(r"^(?:this|these|that|those|it|such)\b(?!\s+(?:policy|standard|document|guideline|procedure|framework|section|chapter|manual))", I)

EXCEPTION_SPAN_RE = re.compile(
    r"(?:,\s*|\s+)(?P<kw>unless|except(?:\s+(?:for|when|where|in|that|if))?|other\s+than|excluding|"
    r"subject to(?= [^,;.]*\bexceptions?\s*[.;]?$)|"
    r"with\s+the\s+exception\s+of|apart\s+from|save\s+for)\s+(?P<body>[^;]+?)(?=\s*;|\s*\.?\s*$)",
    I,
)
COND_LEAD_RE = re.compile(
    r"^(?P<kw>if|when|where|whenever|once|upon|in\s+the\s+event\s+(?:of|that)|in\s+case\s+of|in\s+cases\s+where|"
    r"for\s+(?:all\s+)?(?:systems|accounts|records|data|users|requests)\s+(?:classified|rated|identified)\s+as)\s+(?P<body>.+?),\s+",
    I,
)
COND_TRAIL_RE = re.compile(
    r"(?:,\s*|\s+)(?P<kw>if|when|whenever|where|provided\s+that|in\s+the\s+event\s+(?:of|that)|in\s+case\s+of|"
    r"in\s+cases\s+where|until)\s+(?P<body>[^;]+?)(?=\s*;|\s*\.?\s*$)",
    I,
)
DEADLINE_RE = re.compile(
    rf"(?:,\s*|\s+)(?P<d>within\s+(?:{DURATION}|[^,;.]+?)(?:\s+(?:of|after|from|following|upon|before|prior\s+to)\s+[^,;.]+?)?"
    rf"|(?:no|not)\s+later\s+than\s+[^,;.]+?"
    rf"|by\s+(?:the\s+)?(?:end|close)\s+of\s+(?:the\s+)?(?:next\s+)?(?:business\s+)?(?:day|week|month|quarter|year)"
    rf"|immediately(?:\s+(?:upon|after|following)\s+[^,;.]+?)?|promptly|without\s+(?:undue\s+)?delay"
    rf"|as\s+soon\s+as\s+(?:possible|practicable|reasonably\s+practicable))(?=\s*[,;.]|\s*$|\s+(?:and|or)\s+)",
    I,
)
DEPENDENCY_RE = re.compile(
    r"(?:,\s*|\s+)(?P<d>(?:only\s+)?(?:after|before|prior\s+to|following|subsequent\s+to|ahead\s+of|upon\s+completion\s+of)\s+[^,;.]+?)"
    r"(?=\s*[,;.]|\s*$)",
    I,
)
FREQ_RE = re.compile(
    rf"(?:,\s*|\s+)(?P<f>(?:at\s+least\s+)?(?:every|each)\s+(?:(?:{NUM})\s+)?(?:calendar\s+|business\s+|working\s+)?(?:days?|weeks?|months?|quarters?|years?|hours?)"
    rf"|(?:at\s+least\s+)?(?:once|twice|{NUM}\s+times)\s+(?:a|per|every|each)\s+(?:{NUM}\s+)?(?:calendar\s+)?(?:day|week|month|quarter|year|annum|months|years)"
    rf"|(?:at\s+least\s+)?(?:on\s+a\s+)?(?:daily|weekly|bi-?weekly|fortnightly|monthly|bi-?monthly|quarterly|semi-?annual(?:ly)?|annual(?:ly)?|yearly|hourly)(?:\s+basis)?"
    rf"|per\s+(?:day|week|month|quarter|year|annum)|periodically|continuously|in\s+real[- ]time|at\s+regular\s+intervals"
    rf"|on\s+an?\s+(?:ongoing|regular|periodic)\s+basis)(?=\s*[,;.]|\s*$|\s+(?:and|or|to|for|by)\s+)",
    I,
)
RETENTION_PERIOD_RE = re.compile(
    rf"(?:for\s+(?:a\s+minimum\s+of\s+|at\s+least\s+|a\s+period\s+of\s+|a\s+minimum\s+(?:statutory\s+)?period\s+of\s+|up\s+to\s+)?(?P<d>{DURATION})"
    rf"|(?:a\s+)?(?:minimum\s+)?retention\s+period\s+of\s+(?P<d2>{DURATION})|(?P<d3>{NUM}-year)\s+retention)"
    rf"(?P<start>\s+(?:from|after|following|since|beginning|starting)\s+(?:the\s+)?(?:date\s+of\s+[^,;.]+?(?:activity|event|transaction)\b|[^,;.]+?))?(?=\s*[,;.]|\s*$|\s+(?:and|or|for|to|by)\s+)",
    I,
)
APPROVAL_RE = re.compile(
    r"(?P<kw>approved|authori[sz]ed|signed[- ]off|endorsed|ratified|countersigned|approval|authori[sz]ation|sign-off)"
    r"\s+(?:by|from|of)\s+(?P<who>[^,;.]+?)(?=\s*[,;.]|\s*$|\s+(?:before|prior|within|every|each|after|unless|if|when|on|to)\b|\s+(?:and|or)\s+(?=[a-z]))",
    I,
)
PURPOSE_RE = re.compile(
    r"(?<!required )(?<!expected )(?<!need )(?<!needs )(?<!has )(?<!have )(?<!able )(?:,\s*|\s+)(?P<p>(?:in\s+order\s+to|so\s+that|to\s+(?:ensure|prevent|avoid|reduce|protect|support|detect|minimi[sz]e|mitigate)|for\s+the\s+purpose\s+of)\s+[^;]+?)(?=\s*;|\s*\.?\s*$)",
    I,
)
AS_PER_RE = re.compile(
    r"(?:,\s*|\s+)(?P<r>(?:as\s+per|in\s+accordance\s+with|pursuant\s+to|as\s+(?:defined|described|specified|set\s+out|detailed|outlined)\s+in|"
    r"in\s+line\s+with|per|subject\s+to|consistent\s+with)\s+(?:the\s+)?(?:(?:Sections?|Clauses?|Articles?|Paragraphs?|Appendix|Appendices|Annex(?:es)?|Tables?|Schedules?)\s+[A-Z]?\d+[\w.]*|[A-Z][\w\-]*(?:\s+[A-Z][\w\-]*)*\s+(?:Policy|Standard|Procedure|Guideline|Framework|Plan)))",
    I,
)
REF_RE = re.compile(
    r"\b(?P<kind>Sections?|Clauses?|Articles?|Paragraphs?|Appendix|Appendices|Annex(?:es)?|Tables?|Schedules?)\s+"
    r"(?P<ids>[A-Z]?\d+(?:\.\d+)*[a-z]?(?:\s*(?:,|and|or|to|through|&|–|-)\s*[A-Z]?\d+(?:\.\d+)*[a-z]?)*|[A-Z]\b)",
    I,
)
DOC_REF_RE = re.compile(
    r"\b(?:in\s+accordance\s+with|per|as\s+per|pursuant\s+to|under|as\s+defined\s+in|set\s+out\s+in|described\s+in|specified\s+in|referred\s+to\s+in)\s+the\s+"
    r"(?P<doc>[A-Z][\w\-]*(?:\s+[A-Z][\w\-]*)*\s+(?:Policy|Standard|Procedure|Guideline|Framework|Plan))",
)
ANAPHOR_RE = re.compile(
    r"\b(?P<s>(?:these|those|this|such|that|the\s+above|the\s+aforementioned|the\s+said|the\s+same)\s+(?P<n>[a-z][\w\-]*(?:\s+[a-z][\w\-]*)?))",
    I,
)
PRONOUN_SUBJ_RE = re.compile(r"^(?:it|they|this|these|those|such)\b", I)
QUALIFIER_IN_SUBJECT_RE = re.compile(
    r"\s+(?P<q>(?:classified|rated|categori[sz]ed|identified|designated|labell?ed|assessed|ranked|graded)\s+as\s+.+|"
    r"associated\s+with\s+.+|(?:with|having)\s+(?:an?\s+|the\s+)?.+|(?:that|which)\s+(?:have|has|are|is|were)\s+.+|"
    r"(?:required|needed)\s+for\s+.+|whose\s+.+|marked\s+under\s+.+)$",
    I,
)
OBJECT_MODIFIER_SPLIT_RE = re.compile(
    r"\s+(?=(?:for|in|on|under|within|across|produced|generated|created|classified|rated|that|which|with|containing|"
    r"related|relating|associated|held|stored|used|processed|operated|managed|owned|hosted|deployed)\b)",
    I,
)
PASSIVE_AUX_RE = re.compile(r"^(?:(?:also|then|always|\w+ly)\s+)*(?:be|been|being)\s+(?:(?:also|then|always|\w+ly)\s+)*(?P<vbn>[A-Za-z\-]+)(?P<rest>.*)$", I | re.S)
GERUND_WRAPPER_RE = re.compile(r"^(?:ensuring|ensure|making\s+sure|make\s+sure|verifying|verify|confirming|confirm)\s+(?:that\s+)?(?P<rest>.+)$", I | re.S)
FINITE_WRAPPER_CLAUSE_RE = re.compile(
    r"^(?:ensure|verify|confirm|make\s+sure)\s+(?:that\b|.+\s+(?:is|are|has|have|was|were|must|shall|should|may|can|will)\s+)",
    I | re.S,
)
CONJ_VERB_RE = re.compile(r"\s*(?:,\s*(?:and\s+)?|\s+and\s+|\s+then\s+|\s+and\s+then\s+)(?:(?:also|be|been)\s+)*(?=(?P<v>[a-z][a-z\-]+)\b)", I)

PARTICIPLE_SUFFIX = ("ed", "en", "wn", "lt", "pt", "nt", "ne", "ke", "de", "ng")  # rough VBN endings
STOP_AFTER_NP = {"to", "in", "on", "for", "at", "by", "from", "with", "under", "within", "across", "as", "of", "into"}


# ----------------------------------------------------------------------------------------------
# Parser
# ----------------------------------------------------------------------------------------------
class ClauseParser:
    def __init__(self, known_roles: Optional[Set[str]] = None) -> None:
        self.known_roles: Set[str] = {r.lower() for r in (known_roles or set())}

    # --- helpers -------------------------------------------------------------------------
    def add_roles(self, roles: List[str]) -> None:
        for r in roles:
            if r:
                self.known_roles.add(strip_determiner(r).lower())

    def _is_role(self, np: str) -> bool:
        return looks_like_role(np, self.known_roles)

    @staticmethod
    def find_refs(text: str) -> List[Ref]:
        refs: List[Ref] = []
        for m in REF_RE.finditer(text):
            kind = m.group("kind").lower().rstrip("s")
            if kind in ("appendice",):
                kind = "appendix"
            if kind.startswith("annexe"):
                kind = "annex"
            kind = {"paragraph": "section", "clause": "section", "article": "section", "annex": "appendix", "schedule": "appendix"}.get(kind, kind)
            ids = ClauseParser._expand_ids(m.group("ids"))
            refs.append(Ref(kind=kind, ids=ids, text=m.group(0).strip()))
        for m in DOC_REF_RE.finditer(text):
            refs.append(Ref(kind="document", ids=[m.group("doc").strip()], text=m.group("doc").strip()))
        return refs

    @staticmethod
    def _expand_ids(raw: str) -> List[str]:
        raw = raw.strip()
        parts = [p.strip() for p in re.split(r"\s*(?:,|and|or|&)\s*", raw, flags=re.I) if p.strip()]
        out: List[str] = []
        for p in parts:
            rng = re.split(r"\s*(?:to|through|–|-)\s*", p, flags=re.I)
            if len(rng) == 2 and re.fullmatch(r"\d+", rng[0]) and re.fullmatch(r"\d+", rng[1]) and 0 < int(rng[1]) - int(rng[0]) < 30:
                out.extend(str(i) for i in range(int(rng[0]), int(rng[1]) + 1))
            else:
                out.extend(r for r in rng if r)
        return out

    ANAPHOR_STOP = {
        "must", "shall", "should", "may", "will", "can", "is", "are", "be", "was", "were", "been", "have", "has", "had",
        "applies", "apply", "does", "do", "not", "and", "or", "of", "for", "in", "on", "to", "by", "with", "the", "a", "an",
        "that", "which", "who", "at", "from", "as", "standard", "policy", "document", "section", "procedure", "guideline",
        "framework", "manual", "chapter", "requirement", "requirements", "rule", "rules",
    }
    DEMONSTRATIVES = ("these", "those", "this", "such", "that", "the above", "the aforementioned", "the said", "the same")

    def find_anaphors(self, text: str) -> List[Anaphor]:
        """Demonstrative noun phrases ("these reviews", "this approval") and a pronoun subject ("It must ...")."""
        out: List[Anaphor] = []
        for m in re.finditer(r"\b(these|those|this|such|that|the\s+above|the\s+aforementioned|the\s+said|the\s+same)\s+([A-Za-z][\w\-]*)(?:\s+([A-Za-z][\w\-]*))?", text, I):
            w1 = m.group(2).lower()
            if w1 in self.ANAPHOR_STOP:
                continue
            noun = m.group(2)
            surface = f"{m.group(1)} {m.group(2)}"
            if m.group(3) and m.group(3).lower() not in self.ANAPHOR_STOP and not is_known_verb(m.group(3)) and m.group(3).lower() not in {"every", "each"}:
                # "these access reviews": the head noun is the *last* word of the noun group
                if not m.group(3).lower().endswith(("ed", "ing")):
                    noun = m.group(3)
                    surface = f"{m.group(1)} {m.group(2)} {m.group(3)}"
            out.append(Anaphor(surface=surface, noun=noun, kind="demonstrative"))
        mp = re.match(r"^(it|they|this|these|those|such)\b\s*(?P<nxt>[A-Za-z\-]*)", text, I)
        if mp and not GLOBAL_SUBJECT_RE.match(text):
            nxt = mp.group("nxt").lower()
            if nxt in self.ANAPHOR_STOP or not nxt:
                out.insert(0, Anaphor(surface=mp.group(1), noun="", kind="pronoun"))
        return out

    # --- main entry ----------------------------------------------------------------------
    def parse(self, sentence: str, allow_no_modal_obligation: bool = True) -> ParsedClause:
        original = re.sub(r"\s+", " ", sentence).strip()
        text = original
        pc = ParsedClause(original=original, text=original)

        label = re.match(
            r"^(Rule|Exception)\s+([A-Z][\w-]*-\d+)(?:\s+\([^)]*\))?\s*:\s*", text, I
        )
        if label:
            pc.clause_id = label[2]
            text = text[label.end():]
        mid = re.match(r"^(?P<id>[A-Z]{2,8}[-_]?\d+(?:\.\d+)*)\s*[:.\-]\s+(?P<rest>.+)$", text, re.S)
        if not mid:
            mid = re.match(r"^(?P<id>R\d+(?:\.\d+)*)\s*[—–\-:·•]\s*(?:[^:\n]{1,40}:\s*)?(?P<rest>.+)$", text, re.S)
        if mid:
            pc.clause_id = mid.group("id")
            text = mid.group("rest").strip()
        m = CLAUSE_PREFIX_RE.match(text) if not mid else None
        if m:
            if m.group("num"):
                pc.clause_id = m.group("num").rstrip(".")
            text = m.group("rest").strip()
        mn = NOTE_PREFIX_RE.match(text)
        if mn and mn.end() > 0:
            pc.note = True
            text = text[mn.end():].strip()
        pc.text = text
        pc.refs = self.find_refs(text)
        # anaphora (kept for association): demonstrative noun phrases anywhere + pronoun subject
        pc.anaphors = self.find_anaphors(text)

        # definitions
        dm = DEF_RE.match(text) or DEF2_RE.match(text)
        if dm and not MODAL_RE.search(dm.group("term")):
            pc.kind = "definition"
            pc.definition_term = dm.group("term").strip()
            pc.definition_text = clean_phrase(dm.group("body"))
            return pc

        # exception / exemption sentences ("X are exempt from Y", "Sections 3 and 5 do not apply to Z")
        em = EXCEPTION_SENT_RE.search(text)
        if em and (not MODAL_RE.search(text[: em.start()] + " ") or re.search(r"\b(?:do|does|shall)\s+not\s+apply", em.group(0), I)):
            return self._parse_exception_sentence(pc, text, em)

        # sentence that *is* an exception: "Except for approved emergency maintenance on banking systems."
        lm = re.match(r"^(?:except(?:\s+(?:for|when|where|in))?|excluding|other\s+than|unless|with\s+the\s+exception\s+of)\b", text, I)
        if lm and not MODAL_RE.search(text):
            pc.kind = "exception"
            pc.exceptions = [clean_phrase(text) or text]
            pc.exempt_entities = [clean_phrase(text[lm.end():]) or ""]
            return pc

        # applicability / qualifier sentences ("This applies to production systems only.")
        am2 = APPLIES_RE.search(text)
        if am2 and not MODAL_RE.search(text):
            subj = text[: am2.start()].strip()
            if GLOBAL_SUBJECT_RE.match(subj + " "):
                pc.kind = "scope_statement"
                pc.applies_to = clean_phrase(text[am2.end():])
                return pc
            pc.kind = "applicability"
            tail = text[am2.end():]
            tail = re.sub(r"^\s*(?:to|for|in)\s+", "", tail, flags=I)
            pc.applies_to = clean_phrase(tail)
            pc.conditions.append(clean_phrase(tail) or "")
            return pc

        # ---- pass 1: carve spans -------------------------------------------------------
        core, spans = self._carve(text)
        pc.conditions.extend(spans["conditions"])
        pc.exceptions.extend(spans["exceptions"])
        pc.dependencies.extend(spans["dependencies"])
        pc.purposes.extend(spans["purposes"])

        # ---- pass 2: modal split -------------------------------------------------------
        mm = MODAL_RE.search(core)
        subject_txt: str
        pred_txt: str
        if mm:
            pc.modality = classify_modal(mm.group("modal"))
            pc.modal_text = mm.group("modal")
            pc.modality_explicit = True
            subject_txt = core[: mm.start()].strip(" ,")
            pred_txt = core[mm.end():].strip(" ,")
            low_modal = mm.group("modal").lower()
            if low_modal in {"may", "shall", "must", "can"} and re.match(r"^no\s+", subject_txt, I):
                subject_txt = re.sub(r"^no\s+", "", subject_txt, flags=I)
                pc.modality = "must_not"
            if re.search(r"\b(?:responsible|accountable)\s+for\b", low_modal):
                pc.wrapper = True
        else:
            # indicative: "Backups are performed daily." / "Access is reviewed quarterly."
            im = re.match(r"^(?P<s>.+?)\s+(?:is|are)\s+(?P<rest>[a-z\-]+(?:ed|en)\b.*)$", core, I | re.S)
            if im and allow_no_modal_obligation and is_known_verb(im.group("rest").split()[0]):
                subject_txt = im.group("s").strip()
                pred_txt = "be " + im.group("rest")
                pc.modality = "unknown"
            else:
                im2 = re.match(r"^(?P<s>.+?)\s+(?P<v>[a-z]+s)\s+(?P<rest>.+)$", core, I | re.S)
                if im2 and allow_no_modal_obligation and is_known_verb(im2.group("v")) and (spans["freq"] or spans["deadline"] or spans["retention"] or spans["approval"]):
                    subject_txt = im2.group("s").strip()
                    pred_txt = im2.group("v") + " " + im2.group("rest")
                    pc.modality = "unknown"
                else:
                    # parameter-only sentence ("Every 90 days.", "Retained for 7 years.") -> a dangling qualifier
                    if spans["freq"] or spans["deadline"] or spans["retention"] or spans["approval"]:
                        pc.kind = "parameter"
                        pc.subject = clean_phrase(core)
                        pc.params = {}
                        if spans["freq"]:
                            pc.params["frequency"] = str(spans["freq"])
                        if spans["deadline"]:
                            pc.params["deadline"] = str(spans["deadline"])
                        if spans["retention"]:
                            pc.params["retention_period"] = spans["retention"]["duration"]
                        if spans["approval"]:
                            pc.params["approval_requirement"] = f"{spans['approval']['kw'].lower()} by {spans['approval']['who']}"
                        return pc
                    pc.kind = "descriptive"
                    pc.subject = clean_phrase(core)
                    return pc

        pc.subject = clean_phrase(subject_txt)
        # remove "not" directly after modal when modal itself lacks it
        pred_txt = re.sub(r"^not\s+", "", pred_txt, flags=I)

        # subject qualifiers -> condition (e.g. "Alerts classified as High")
        subj_for_np = subject_txt
        subj_for_np = re.sub(
            r"^(?:similarly|likewise|however|therefore|moreover|furthermore|additionally|consequently|accordingly|subsequently|instead|otherwise)\s*,\s*",
            "", subj_for_np, flags=I,
        )
        qm = QUALIFIER_IN_SUBJECT_RE.search(subj_for_np)
        subject_qualifier: Optional[str] = None
        if qm and len(subj_for_np[: qm.start()].split()) >= 1 and subj_for_np[:qm.start()].count("'") % 2 == 0:
            qualifier = clean_phrase(qm.group("q"))
            if not re.match(r"^(?:that|which)\s+(?:have|has|are|is|were)\b", qualifier or "", I):
                subject_qualifier = qualifier
                subj_for_np = subj_for_np[: qm.start()]

        # Relative clauses and lists following a shared noun are not co-actors.
        # conjunct subjects ("Access review records and exception approvals")
        shared_filter = subject_qualifier and re.search(r"\s+or\s+", subj_for_np, I)
        pc.subject_conjuncts = [subj_for_np.strip()] if shared_filter else self._split_conjuncts(subj_for_np)

        # ---- pass 3: predicate grammar -------------------------------------------------
        segments = self._parse_predicate(pred_txt, spans, pc, subj_for_np)
        pc.segments = segments
        if not segments:
            pc.kind = "descriptive"

        # ---- pass 4: semantic roles ----------------------------------------------------
        subj_clean = strip_determiner(subj_for_np) if subj_for_np else ""
        subj_is_pronoun = bool(subj_clean) and subj_clean.lower() in {"it", "they", "this", "these", "those", "such", "which", "who"}
        any_passive = any(s.voice == "passive" for s in segments)
        for s in segments:
            if s.voice == "passive":
                s.object = s.object or subj_clean or None
                s.scope = clean_phrase(f"{s.object or ''} {s.scope_extra or ''}") or s.object
            elif s.lemma in self.STATIVE_VERBS:
                s.complement = s.complement or s.object
                s.object = s.stative_subject or strip_determiner(subj_for_np) or None
                s.scope = s.object
                s.agent = None
            else:
                s.agent = s.agent or (subj_clean or None)
        if pc.wrapper and segments and segments[0].cls == "wrapper":
            inner = segments[0]
            # actor of wrapper is the grammatical subject; inner clause carries object/action
            pc.actor = subj_clean or None
            pc.actor_is_role = bool(pc.actor) and self._is_role(pc.actor)
        elif any_passive:
            agents = [s.agent for s in segments if s.voice == "passive" and s.agent and s.cls != "approval"]
            pc.actor = agents[0] if agents else None
            pc.actor_is_role = bool(pc.actor) and self._is_role(pc.actor)
            if not pc.actor and any(s.params.get("method") for s in segments):
                pc.review_reasons.append("Passive obligation has an explicit method but no stated responsible actor.")
        else:
            # A quoted status may itself contain a preposition such as "with".
            subject_head = head_noun(re.sub(r"""(['"“])[^'"”]+['"”]""", "", subj_clean)).lower()
            non_actor_heads = DERIVED_NOUNS | {"review", "exception", "control", "requirement", "process", "procedure", "outcome"}
            if any(s.lemma in {"include", "contain", "specify", "list", "describe", "identify"} for s in segments):
                non_actor_heads |= {"form", "forms", "certificates", "certificate", "manual", "manuals",
                                    "reports", "records", "checklists", "checklist", "plans", "policies",
                                    "documents", "document", "schedules", "invoices", "invoice"}
            if not subj_is_pronoun and subj_clean and subject_head in non_actor_heads:
                pc.actor = None
                pc.actor_is_role = False
                pc.review_reasons.append("Grammatical subject is a record/evidence theme, not an identified responsible actor.")
            elif not subj_is_pronoun and subj_clean and any(s.lemma not in self.STATIVE_VERBS for s in segments):
                am = re.split(r"\s+(?=(?:working|using|with|who|that|which|having|assigned|responsible|operating|handling|accessing|in\s+the|from|within)\b)", subj_clean, maxsplit=1, flags=I)
                pc.actor = am[0].strip()
                if len(am) > 1 and am[1].strip():
                    pc.conditions.append(am[1].strip())
                pc.actor_is_role = self._is_role(pc.actor)

        if subject_qualifier:
            pc.conditions.append(subject_qualifier)
        # derived-object detection (results/records/evidence of X)
        self._detect_derived(pc, subj_for_np, segments)
        pc.conditions = [c for c in (clean_phrase(c) for c in pc.conditions) if c]
        pc.exceptions = [c for c in (clean_phrase(c) for c in pc.exceptions) if c]
        pc.dependencies = [c for c in (clean_phrase(c) for c in pc.dependencies) if c]
        return pc

    # --- exception sentences -------------------------------------------------------------
    def _parse_exception_sentence(self, pc: ParsedClause, text: str, em: re.Match) -> ParsedClause:
        pc.kind = "exception"
        subj = text[: em.start()].strip()
        rest = text[em.end():].strip()
        verb = em.group(0).lower()
        if re.search(r"do|does|shall", verb.split()[0]) and "apply" in verb:
            # "<scope-subject> do not apply to <exempt entities>"
            pc.scope_refs = [r for r in self.find_refs(subj) if r.kind in ("section", "appendix", "table")]
            pc.exempt_entities = [clean_phrase(rest) or ""]
            pc.applies_to = None
            pc.exempt_from = clean_phrase(subj)
        else:
            pc.exempt_entities = [clean_phrase(subj) or ""]
            pc.exempt_from = clean_phrase(re.sub(r"^from\s+", "", rest, flags=I))
            pc.scope_refs = [r for r in self.find_refs(rest) if r.kind in ("section", "appendix", "table")]
        pc.exceptions = [clean_phrase(text) or text]
        pc.subject = clean_phrase(subj)
        return pc

    # --- span carving --------------------------------------------------------------------
    def _carve(self, text: str) -> Tuple[str, Dict[str, object]]:
        spans: Dict[str, object] = {
            "conditions": [], "exceptions": [], "dependencies": [], "purposes": [],
            "freq": None, "deadline": None, "retention": None, "approval": None, "as_per": [],
        }
        core = text.rstrip()
        core = re.sub(r"[.]+$", "", core)

        def cut(m: re.Match) -> None:
            nonlocal core
            core = (core[: m.start()] + " " + core[m.end():]).strip()
            core = re.sub(r"\s+,", ",", core)
            core = re.sub(r"\s{2,}", " ", core)

        indefinite = re.search(r"\s+indefinitely(?:\s+(until\s+.+))?$", core, I)
        if indefinite and re.search(r"\b(?:preserv|retain|stor|maintain)\w*\b", core, I):
            spans["retention"] = {"duration": "indefinitely", "start": None,
                                  "text": "indefinitely", "span": indefinite.span()}
            if indefinite[1]:
                spans["conditions"].append(indefinite[1])
            cut(indefinite)
        # leading exception: "Unless approved by the CISO, access must not be shared"
        m = re.match(r"^(?P<kw>unless|except(?:\s+(?:for|when|where|in))?)\s+(?P<body>.+?),\s+", core, I)
        if m:
            spans["exceptions"].append(f"{m.group('kw').strip()} {m.group('body').strip()}")
            core = core[m.end():].strip()
        m = re.search(r",\s*(or longer where .+)$", core, I)
        if m:
            spans["exceptions"].append(m[1])
            cut(m)
        # exceptions first (they swallow the tail of the sentence)
        m = EXCEPTION_SPAN_RE.search(core)
        if m and not re.match(r"^\s*(?:unless|except)", core, I):
            spans["exceptions"].append(f"{m.group('kw').strip()} {m.group('body').strip()}")
            cut(m)
        # purposes
        m = PURPOSE_RE.search(core)
        if m:
            spans["purposes"].append(m.group("p").strip())
            cut(m)
        # Keep compound event lists together up to the actual modal subject.
        start = re.match(r"^(?:when|if|where|at the end of|upon)\s+", core, I)
        modal = MODAL_RE.search(core)
        if start and modal:
            split_at = core.rfind(", ", 0, modal.start())
            if split_at > 0 and core[split_at+2:modal.start()].strip():
                spans["conditions"].append(core[:split_at])
                core = core[split_at+2:]
        # leading conditions
        scope = re.match(r"^(?:for|under)\s+[^,;]+,\s+", core, I)
        if scope:
            remainder = core[scope.end():]
            modal = MODAL_RE.search(remainder)
            if modal and modal.start() and not MODAL_RE.search(scope.group()):
                spans["conditions"].append(scope.group().rstrip(", "))
                core = remainder
        m = COND_LEAD_RE.match(core)
        if m:
            spans["conditions"].append(f"{m.group('kw').strip()} {m.group('body').strip()}")
            core = core[m.end():].strip()
        core = " " + core          # parameters may start the sentence ("Every 90 days."): give them a left boundary
        # "..., even when X" says the rule applies regardless of X: it is not a condition.
        m = re.search(r",?\s+even\s+(?:when|if|where|though|after)\s+[^;]+?(?=\s*;|\s*\.?\s*$)", core, I)
        if m:
            cut(m)
            core = " " + core
        # trailing conditions
        m = COND_TRAIL_RE.search(core)
        # Stative requirements keep their duration as part of the state.
        if m and m["kw"].lower() == "until" and not re.search(r"\b(?:must|shall|may|should)\s+not\b", core[:m.start()], I):
            m = None
        if m and not re.search(r"\b(?:within|by)\s*$", core[: m.start()], I):
            spans["conditions"].append(f"{m.group('kw').strip()} {m.group('body').strip()}")
            cut(m)
        searchable = re.search(r",\s*(with (?:at least )?\d+ days? (?:readily )?searchable)\b", core, I)
        if searchable:
            spans["conditions"].append(searchable[1])
            cut(searchable)
        # retention period (+ start point); verb check happens later when segments are known
        m = RETENTION_PERIOD_RE.search(core)
        if m:
            dur = m.group("d") or m.group("d2") or m.group("d3")
            start = clean_phrase(m.group("start") or "")
            spans["retention"] = {"duration": dur.strip(), "start": start, "text": m.group(0).strip(" ,"), "span": (m.start(), m.end())}
            cut(m)
        # approvals "approved by X"
        m = APPROVAL_RE.search(core)
        if m:
            spans["approval"] = {"kw": m.group("kw"), "who": clean_phrase(m.group("who")), "text": m.group(0).strip()}
            kw = m.group("kw")
            if kw.lower().endswith(("ed", "off")) or kw.lower().startswith("signed"):
                core = (core[: m.start()] + " " + kw + " " + core[m.end():]).strip()   # keep the verb, drop "by X"
                core = re.sub(r"\s{2,}", " ", core)
            else:
                cut(m)
        # references introduced by "as per ..." (kept as refs, removed from the core)
        m = AS_PER_RE.search(core)
        if m:
            spans["as_per"].append(m.group("r").strip())
            cut(m)
        # Capture compound limits before the general deadline matcher.
        m = re.search(r"\s+(?P<d>without undue delay and no later than " + DURATION +
                      r"(?: after .+)?|by the end of (?:that|the same) (?:business |calendar )?day|"
                      r"on the day (?:it|they) (?:is|are) confirmed|(?:not exceeding|for no more than) " + DURATION + r")$", core, I)
        if not m:
            m = DEADLINE_RE.search(core)
        if m and re.match(r"within (?:the )?(?:authority|scope|limits? of)\b", m["d"], I):
            m = None
        if m:
            spans["deadline"] = clean_phrase(m.group("d"))
            cut(m)
        if re.search(r"\b(?:must|shall|may)\s+not\s+exceed\b", core, I):
            limit = re.search(r"\b" + DURATION + r"$", core, I)
            if limit:
                spans["deadline"] = limit[0]
        if re.search(r"\bno\s+[\w -]+may exceed\b", core, I):
            limit = re.search(r"\b" + DURATION + r"$", core, I)
            if limit:
                spans["deadline"] = limit[0]
        # ordering constraints
        # "only after X, Y and Z are documented" is one prerequisite list.
        m = re.search(r"\b(?P<d>only after [^;.]+, [^;.]+ (?:are|have been) \w+ed)$", core, I)
        m = m or DEPENDENCY_RE.search(core)
        if m:
            dependency = clean_phrase(m.group("d"))
            following_subject = bool(
                dependency and re.match(r"^following\b", dependency, I)
                and re.search(r"\b(?:must|shall|should|may|will)\b", dependency, I)
            )
            if not following_subject:
                spans["dependencies"].append(dependency)
                # In "must not be archived before X", X is the rule's time limit, not a condition.
                prohibition_limit = bool(re.match(r"^before\b", dependency or "", I)) and bool(
                    re.search(r"\b(?:must|shall|may)\s+not\b|\bcannot\b", core[: m.start()], I))
                if (dependency and not prohibition_limit
                        and re.match(r"^(?:only )?(?:before|after|following)\b", dependency, I)):
                    spans["conditions"].append(dependency)
                    interval = re.search(r"\band ((?:at least )?(?:annually|monthly|quarterly))\b", dependency, I)
                    if interval:
                        spans["freq"] = interval[1]
                cut(m)
                # A trailing conjunction left by "annually and after ..." blocks FREQ_RE.
                core = re.sub(r"\s+and\s*$", "", core, flags=I)
        # frequency
        m = re.search(r"\s+(?P<f>periodically|continuously)(?=\s+[a-z])", core, I) or FREQ_RE.search(core)
        if not m:
            m = re.search(
                r"\s+(?P<f>daily|weekly|monthly|quarterly|annual)(?=\s+(?:(?:vulnerability|security|compliance)\s+)?(?:reports?|assessments?|reviews?|audits?|checks?)\b)",
                core, I,
            )
        if m:
            spans["freq"] = clean_phrase(m.group("f"))
            cut(m)
        return core.strip(), spans

    # --- predicate grammar ---------------------------------------------------------------
    def _parse_predicate(self, pred: str, spans: Dict[str, object], pc: ParsedClause, subject: str) -> List[VerbSegment]:
        pred = pred.strip()
        segments: List[VerbSegment] = []
        if not pred:
            # "Shared accounts are prohibited": modal carries the verb
            if pc.modality == "must_not":
                seg = VerbSegment(surface="prohibited", lemma="prohibit", cls="access", voice="passive")
                self._assign_params(seg, spans, pc, whole=True)
                return [seg]
            return segments

        # wrapper: "is responsible for ensuring that <clause>"
        wm = GERUND_WRAPPER_RE.match(pred)
        if wm and (pc.wrapper or FINITE_WRAPPER_CLAUSE_RE.match(pred)):
            pc.wrapper = True
            inner = wm.group("rest").strip()
            inner_core, inner_spans = self._carve(inner)
            for k in ("conditions", "exceptions", "dependencies", "purposes"):
                getattr(pc, k).extend(inner_spans[k])  # type: ignore[arg-type]
            for k in ("freq", "deadline", "retention", "approval"):
                if inner_spans.get(k) and not spans.get(k):
                    spans[k] = inner_spans[k]
            inner_pc_segments = self._parse_inner_clause(inner_core, spans, pc)
            if not inner_pc_segments:
                verb_match = re.match(r"^(?P<v>ensure|verify|confirm|ensuring|verifying|confirming)\b", pred, I)
                surface = verb_match.group("v") if verb_match else "ensure"
                pc.wrapper = False
                action = self._make_segment(surface, "active")
                action.object = clean_phrase(inner)
                action.scope = action.object
                self._assign_params(action, spans, pc)
                return [action]
            wrapper_seg = VerbSegment(surface="ensure", lemma="ensure", cls="wrapper", voice="active")
            return [wrapper_seg] + inner_pc_segments

        if re.match(r"^(?:ensuring|ensure)\b", pred, I) is None and pc.wrapper:
            # "is responsible for <gerund> <object>" -> gerund is the verb
            gm = re.match(r"^(?P<v>[a-z]+ing)\s+(?P<rest>.+)$", pred, I | re.S)
            if gm:
                pred = f"{gm.group('v')} {gm.group('rest')}"
                pc.wrapper = False  # the gerund *is* the action; actor is still the subject
                pc.modality = pc.modality or "must"

        if pc.modal_text and re.search(r"\b(?:prohibited|forbidden)\b", pc.modal_text, I) and re.match(r"^(?:for|on|in|to)\b", pred, I):
            return [self._make_segment("prohibited", "passive")]
        pam = PASSIVE_AUX_RE.match(pred)
        if pam and pam["vbn"].lower() in {"attributable", "retrievable", "risk-based",
                                         "time-bound", "verifiable", "individual", "proportionate"}:
            state = self._make_segment(pam["vbn"], "passive")
            # Keep the literal state in the action field. The lemma identifies
            # the corresponding control activity for downstream grouping.
            if state.surface.lower() == "time-bound":
                state.lemma = "limit"
            elif state.surface.lower() == "verifiable":
                state.lemma = "verify"
            self._assign_params(state, spans, pc)
            if re.search(r"\band\b", pam["rest"], I):
                pc.review_reasons.append("Check the combined state and action in this obligation.")
            return [state]
        explicit_participle = (pam and subject and pc.modality_explicit
                               and pam["vbn"].lower().endswith(("ed", "en")))
        if pam and (is_known_verb(pam.group("vbn")) or explicit_participle or pam.group("vbn").lower() in {"prohibited", "forbidden", "banned", "disallowed"}):
            if explicit_participle and not is_known_verb(pam["vbn"]):
                pc.review_reasons.append(f"Verify unrecognized passive action '{pam['vbn']}'.")
            first = self._make_segment(pam.group("vbn"), "passive")
            rest = pam.group("rest").strip()
            segments.append(first)
            segments.extend(self._split_coordinated(rest, first, passive=True))
        else:
            first_word = pred.split(maxsplit=1)[0] if pred else ""
            if is_known_verb(first_word):
                gm2 = re.match(r"^(?P<v>[A-Za-z\-]+)\s*(?P<rest>.*)$", pred, I | re.S)
            else:
                gm2 = re.match(r"^(?:(?:also|then|always|\w+ly)\s+)*(?P<v>[A-Za-z\-]+)\s*(?P<rest>.*)$", pred, I | re.S)
            if not gm2:
                return segments
            first = self._make_segment(gm2.group("v"), "active")
            unknown = not is_known_verb(gm2.group("v"))
            if not subject and pc.modal_text and gm2["v"].lower() in COMMANDS:
                unknown = False
            if (unknown and first.lemma not in {"be", "have", "do", "get"}
                    and not pc.wrapper and subject and gm2.group("rest").strip()
                    and re.fullmatch(r"(?:must|shall|should)(?:\s+not)?", pc.modal_text or "", I)):
                pc.review_reasons.append(f"Verify unrecognized action '{first.surface}' after explicit modal.")
            elif first.lemma == "be" or unknown:
                words = pred.split()
                nominal_action = words[-1] if pc.wrapper and words and is_known_verb(words[-1]) else None
                if not nominal_action or nominal_action.lower() not in NOMINAL_TO_VERB:
                    return segments
                first = self._make_segment(nominal_action, "active")
                first.object = clean_phrase(" ".join(words[:-1]))
                first.scope = clean_phrase(pred)
                segments.append(first)
                return segments
            if first.lemma in self.RECEIVING_VERBS and self._is_role(strip_determiner(subject)):
                first.voice = "active"          # "Employees must undergo MFA": the employees act
            rest = gm2.group("rest").strip()
            segments.append(first)
            segments.extend(self._split_coordinated(rest, first, passive=(first.voice == "passive"), object_already=True))
            if first.voice == "passive" and first.lemma in self.RECEIVING_VERBS:
                first.complement = clean_phrase(rest)

        # agents / params / complements
        for s in segments:
            self._extract_agent(s)
        # attach carved spans to the correct verb segments
        self._distribute_spans(segments, spans, pc)
        return segments

    def _parse_inner_clause(self, inner: str, spans: Dict[str, object], pc: ParsedClause) -> List[VerbSegment]:
        """Parse the complement of 'ensure that ...' (may contain its own modal/passive)."""
        mm = MODAL_RE.search(inner)
        subj, pred = "", inner
        if mm:
            subj, pred = inner[: mm.start()].strip(), inner[mm.end():].strip()
        else:
            im = re.match(r"^(?P<s>.+?)\s+(?:is|are)\s+(?P<rest>[A-Za-z\-]+(?:ed|en)\b.*)$", inner, I | re.S)
            if im:
                subj, pred = im.group("s").strip(), "be " + im.group("rest")
        segs: List[VerbSegment] = []
        pam = PASSIVE_AUX_RE.match(pred)
        if pam:
            first = self._make_segment(pam.group("vbn"), "passive")
            first.object = strip_determiner(subj) or None
            first.scope = first.object
            segs.append(first)
            segs.extend(self._split_coordinated(pam.group("rest").strip(), first, passive=True))
            for segment in segs:
                if segment.voice == "passive":
                    segment.object = segment.object or strip_determiner(subj) or None
                    segment.scope = segment.scope or segment.object
        else:
            gm = re.match(r"^(?P<v>[A-Za-z\-]+)\s*(?P<rest>.*)$", pred, I | re.S)
            if gm and is_known_verb(gm.group("v")):
                first = self._make_segment(gm.group("v"), "active")
                first.agent = strip_determiner(subj) or None
                first.object, first.scope, first.complement = self._split_object(gm.group("rest"))
                segs.append(first)
        for s in segs:
            if s.lemma in self.STATIVE_VERBS:
                s.complement = s.complement or s.object
                s.stative_subject = strip_determiner(subj) or None
                s.object = s.stative_subject
                s.scope = s.object
                s.agent = None
            else:
                self._extract_agent(s)
        self._distribute_spans(segs, spans, pc)
        return segs

    RECEIVING_VERBS = {"undergo", "receive", "require", "need", "be subject to"}
    STATIVE_VERBS = {"remain", "become"}

    def _make_segment(self, surface: str, voice: str) -> VerbSegment:
        lem = verb_lemma(surface)
        if lem in self.RECEIVING_VERBS and voice == "active":
            voice = "passive"       # "accounts must undergo reviews": the accounts are acted upon
        return VerbSegment(surface=surface, lemma=lem, cls=verb_class(lem), voice=voice)

    COORD_RE = re.compile(r"(?:\s*,\s*(?:(?:and|or)\s+)?|\s+(?:and|or)\s+(?:then\s+|otherwise\s+(?:\w+ly\s+)?)?|\s+then\s+)(?P<v>[A-Za-z][A-Za-z\-]+)\b")

    _LIST_OBJECT_VERBS = {"record", "identify", "log", "capture", "contain", "include", "list", "provide"}
    _NOUN_HEAD_AFTER_MODIFIER = {"timestamp", "log", "logs", "record", "records", "register", "ticket", "notice", "procedure", "period", "date", "outcome", "reference"}
    _LIST_NOUN_HOMOGRAPHS = {"timestamp", "log", "record", "review", "outcome", "reference", "date", "register", "ticket", "notice", "reason"}

    def _coord_points(self, rest: str, passive: bool, first_lemma: str = "") -> List[Tuple[int, int, str]]:
        pts: List[Tuple[int, int, str]] = []
        # A list inside a subordinate clause ("... while considering continuity, evidence
        # preservation and customer impact") is the object of that clause, not new predicates.
        sub = re.search(r"\b(?:while|whilst|including|such as|considering|for example|e\.g\.)\s", rest, I)
        sub_start = sub.start() + 1 if sub else None  # +1: COORD_RE runs on " " + rest
        for m in self.COORD_RE.finditer(" " + rest):
            if sub_start is not None and m.start() >= sub_start:
                break
            v = m.group("v")
            lv = v.lower()
            after_str = rest[m.end() - 1:].lstrip()
            after = after_str.split(None, 1)
            next_tok = re.sub(r"[^a-z]", "", after[0].lower()) if after else ""
            if lv in {"including", "sponsoring"} or (lv == "access" and next_tok in {"to", "level", "privileges", "revocations", "status", "events"}):
                continue
            # Noun modifiers and adjectival participles in lists are not
            # additional predicates ("test results", "approved repositories").
            if next_tok in {
                "access": {"duration", "approvals", "controls", "need", "requests", "reviews"},
                "handling": {"exceptions", "requirements", "procedures"},
                "test": {"results", "reports", "records", "evidence"},
                "testing": {"evidence", "records"},
                "reporting": {"source", "channels"},
                "evidence": {"provenance"},
                "patch": {"management", "version", "status"},
                "alert": {"tickets", "thresholds"},
                "approval": {"records", "date", "reference"},
                "approving": {"authority", "officer", "manager"},
                "approved": {"repositories", "methods", "tools"},
                "affected": {"information", "systems", "services"},
                "unauthorized": {"activity", "access"},
                "authorized": {"personnel", "users", "staff"},
                "unprotected": {"scripts", "files"},
            }.get(lv, ()):
                continue
            if passive and lv == "approved" and next_tok in {"with", "or", "reclassification"}:
                continue
            if next_tok in self._NOUN_HEAD_AFTER_MODIFIER and (not passive or lv == "approved"):
                continue
            if not passive and first_lemma in self._LIST_OBJECT_VERBS and not lv.endswith("ing"):
                if lv in self._LIST_NOUN_HOMOGRAPHS or not after_str or after_str[0] in ",.;:)":
                    continue
            if passive:
                ok = is_known_verb(v) and lv.endswith(("ed", "en", "wn", "t")) or (lv.endswith("ed") and verb_lemma(v) != lv)
            else:
                base_form = lv == verb_lemma(v) and not (lv.endswith("s") and not lv.endswith("ss"))
                gerund_form = lv.endswith("ing") and is_known_verb(v) and verb_lemma(v) != lv
                ok = is_known_verb(v) and (base_form or gerund_form)
            if ok:
                pts.append((max(m.start() - 1, 0), m.end() - 1, v))   # offsets relative to `rest`
        return pts

    def _split_coordinated(self, rest: str, first: VerbSegment, passive: bool, object_already: bool = False) -> List[VerbSegment]:
        """Split 'documented and retained as per Section 8' / 'review alerts and escalate them'.

        The text between the first verb and the first coordinated verb belongs to ``first``; every later
        coordinated verb opens a new segment that owns the text up to the next one.
        """
        rest = (rest or "").strip()
        out: List[VerbSegment] = []
        pts = self._coord_points(rest, passive, first.lemma)
        first_text = rest[: pts[0][0]] if pts else rest
        if passive:
            first.complement = clean_phrase(first_text)
        else:
            first.object, first.scope, first.complement = self._split_object(first_text)
        for i, (st, en, v) in enumerate(pts):
            seg_text = rest[en: pts[i + 1][0]] if i + 1 < len(pts) else rest[en:]
            seg = self._make_segment(v, "passive" if passive else "active")
            if passive:
                seg.complement = clean_phrase(seg_text)
            else:
                seg.object, seg.scope, seg.complement = self._split_object(seg_text)
            out.append(seg)
        return out

    def _split_object(self, text: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        text = (text or "").strip(" ,")
        if not text:
            return None, None, None
        # complement = prepositional tail that names a recipient / destination (to/into/in ...)
        m = re.search(r"\s+(?=(?:to|into|in|on|at|across|through|via|using|with)\s)", text, I)
        np = text
        comp: Optional[str] = None
        if m:
            np, comp = text[: m.start()].strip(), text[m.start():].strip()
        obj = strip_determiner(np) or None
        scope = obj
        if obj and comp and re.search(r"\baccess$", obj, I) and re.match(r"^to\s+", comp, I):
            # The access target is essential to distinguish separate review populations.
            scope = f"{obj} {comp}"
        if comp and obj and re.match(r"^(?:on|across|for|in)\b", comp, I) and not self._is_role(comp.split(None, 1)[-1] if len(comp.split()) > 1 else ""):
            # scope-limiting prepositional phrase: "apply patches [to production systems]"
            scope = f"{obj} {comp}"
            comp = None
        return obj, scope, clean_phrase(comp)

    def _extract_agent(self, seg: VerbSegment) -> None:
        """Pull a trailing 'by <NP>' out of the complement and turn recipient phrases into part of the action."""
        comp = seg.complement or ""
        m = re.search(r"\bby\s+(?P<who>[^,;.]+?)(?=\s+(?:and|or)\s+(?=[a-z])|$|[,;.])", comp, I)
        if m and seg.voice == "passive":
            by_match = re.search(r"\bby\s+", comp, I)
            by_phrase = comp[by_match.end():].strip() if by_match else ""
            if by_match and seg.lemma == "support" and re.match(
                    r"^(?:an? |the )?(?:approved contractual\b|risk assessment\b|compensating monitoring\b|[\w-]+ record\b)", by_phrase, I):
                seg.params["evidence_requirement"] = clean_phrase(by_phrase)
                comp = comp[:by_match.start()].strip()
            elif by_match and re.match(r"^(?:[A-Za-z][\w-]*ing\b|(?:strong |multi-factor )?authentication\b)", by_phrase, I):
                seg.params["method"] = clean_phrase(by_phrase) or by_phrase
                comp = comp[: by_match.start()].strip()
            else:
                seg.agent = clean_phrase(strip_determiner(re.split(r"\s+(?:to\s+(?=determine\b|ensure\b|verify\b|[A-Z])|in consultation with\s+)", m.group("who"), flags=I)[0]))
                comp = (comp[: m.start()] + " " + comp[m.end():]).strip()
        seg.complement = clean_phrase(comp)
        if seg.complement:
            method = re.fullmatch(r"(?:using|via|through)\s+(.+)", seg.complement, I)
            if method and not re.match(r"(?:the )?(?:end|start|close)\b|\d", method[1], I):
                seg.params.setdefault("method", method[1])
            if seg.voice == "passive" and re.match(r"^(?:against|according to|in accordance with|"
                                                   r"based on|subject to|under)\s+", seg.complement, I):
                seg.scope_extra = seg.complement
        if seg.voice == "passive" and seg.complement:
            # "to production systems" for 'applied' -> scope; "to the Incident Manager" -> recipient
            cm = re.match(r"^(?P<prep>to|on|across|for|in|into)\s+(?P<np>.+)$", seg.complement, I)
            if cm and seg.cls in ("activity", "access", "request"):
                np = cm.group("np")
                if cm.group("prep").lower() in ("on", "across", "in", "for") or (cm.group("prep").lower() == "to" and not self._is_role(np)):
                    seg.scope_extra = seg.complement
                    seg.complement = None

    def _assign_params(self, seg: VerbSegment, spans: Dict[str, object], pc: ParsedClause, whole: bool = False) -> None:
        if spans.get("freq"):
            seg.params.setdefault("frequency", str(spans["freq"]))
        if spans.get("deadline"):
            seg.params.setdefault("deadline", str(spans["deadline"]))

    def _distribute_spans(self, segs: List[VerbSegment], spans: Dict[str, object], pc: ParsedClause) -> None:
        if not segs:
            return
        target_segs = [s for s in segs if s.cls != "wrapper"] or segs
        classes = {s.cls: s for s in reversed(target_segs)}
        last = target_segs[-1]
        # retention period -> the retention-class segment if there is one, else the last verb ("kept for 3 days")
        ret = spans.get("retention")
        if ret:
            seg = classes.get("retention") or last
            seg.params["retention_period"] = ret["duration"]
            if ret.get("start"):
                seg.params["retention_start_point"] = str(ret["start"])
            seg.params["_retention_text"] = ret["text"]
        # approval -> approval-class segment; otherwise attribute to the last verb
        appr = spans.get("approval")
        if appr:
            seg = classes.get("approval") or target_segs[0]
            seg.params["approval_requirement"] = f"{appr['kw'].lower()} by {appr['who']}" if appr.get("who") else appr["text"]
            seg.params["approver"] = appr.get("who") or ""
            if seg.cls == "approval" and seg.voice == "passive" and seg.agent is None:
                seg.agent = None
        # frequency / deadline: bound to the verbs that do not already own a verb-specific span
        # ("approved by the Risk Committee and reviewed every six months" -> frequency belongs to *review*)
        owners = {id(s) for s in target_segs if "approval_requirement" in s.params or "retention_period" in s.params}
        free = [s for s in target_segs if id(s) not in owners] or target_segs
        for key, val in (("frequency", spans.get("freq")), ("deadline", spans.get("deadline"))):
            if val:
                for s in free:
                    s.params.setdefault(key, str(val))
        # coordinated active verbs share an object stated only once ("review and approve schema changes")
        shared = next((s for s in reversed(target_segs) if s.object), None)
        if shared:
            for s in target_segs:
                if s.voice == "active" and not s.object:
                    s.object, s.scope = shared.object, shared.scope
        # as-per references go to the segment whose complement mentions them (else the last verb)
        for r in spans.get("as_per", []):  # type: ignore[union-attr]
            refs = self.find_refs(r)
            seg = None
            for s in target_segs:
                if s.cls in ("retention", "evidence"):
                    seg = s
            seg = seg or last
            seg.refs.extend(refs)
            seg.params.setdefault("reference", r)
        # evidence location: "recorded in the ticketing system"
        for s in target_segs:
            if s.cls == "evidence" and s.complement:
                s.params.setdefault("evidence_requirement", f"{s.surface} {s.complement}")
            elif s.cls == "evidence":
                s.params.setdefault("evidence_requirement", s.surface)

    # --- helpers -------------------------------------------------------------------------
    def _split_conjuncts(self, np: str) -> List[str]:
        np = np.strip()
        if not np:
            return []
        if re.search(r"\b(?:that|which|whose|because of|including)\b", np, I) or re.match(
                r"^(?:an? |any |the )?(?:material )?(?:changes?|expansion|amendments?) (?:to|in|of)\b", np, I):
            return [strip_determiner(np)]
        if re.search(r"\bor\b", np, I) and not any(self._is_role(x) for x in re.split(r"\s+or\s+", np, flags=I)):
            return [strip_determiner(np)]
        infinitive = re.search(r"\bto\s+(?P<verb>[A-Za-z][A-Za-z-]*)\b", np, I)
        if infinitive and is_known_verb(infinitive.group("verb")):
            return [strip_determiner(np)]
        if re.search(r"\b(?:including|such\s+as|e\.g\.|for\s+example|in\s+particular)\b", np, I):
            return [strip_determiner(np)]
        parts = re.split(r"\s*,\s*(?:and\s+|or\s+)?|\s+(?:and|or)\s+", np)
        parts = [strip_determiner(p).strip() for p in parts if p.strip()]
        # do not split when it would produce verb-like or too-short fragments, or "X and Y" is a compound term
        if len(parts) < 2:
            return [strip_determiner(np)] if np else []
        if any(len(p.split()) == 0 for p in parts):
            return [strip_determiner(np)]
        if any(is_known_verb(p.split()[0]) and p.split()[0].lower().endswith(("ed", "ing")) for p in parts):
            return [strip_determiner(np)]
        # "Legal and Compliance Team" -> single role phrase (second part carries the head noun, first is a bare modifier)
        if len(parts) == 2 and len(parts[0].split()) == 1 and parts[0][:1].isupper() and self._is_role(parts[1]) and not self._is_role(parts[0]):
            return [strip_determiner(np)]
        return parts

    def analyze_np(self, np: str) -> "NPInfo":
        """Describe one noun phrase: head, whether it names a by-product of an activity, which activities."""
        phrase = strip_determiner(np.strip())
        info = NPInfo(text=phrase)
        if not phrase:
            return info
        info.anaphors = self.find_anaphors(phrase)
        head_phrase = re.split(r"\s+(?=(?:of|for|from|produced|generated|created|under|in)\b)", phrase, maxsplit=1, flags=I)
        core_np = head_phrase[0]
        toks = re.findall(r"[A-Za-z][A-Za-z\-]*", core_np)
        if not toks:
            return info
        head = toks[-1].lower()
        info.head = head
        if head in DERIVED_NOUNS:
            info.derived_head = head
            stems: Set[str] = {concept_stem(t) for t in toks[:-1] if t.lower() not in {"the", "a", "an"}}
            if len(head_phrase) > 1 and head_phrase[1].lower().startswith("of"):
                stems |= content_stems(head_phrase[1][2:])
            if head in ("approval", "approvals", "authorization", "authorizations"):
                stems.add(concept_stem("approve"))
            info.derived_stems = {x for x in stems if x}
        return info

    def _detect_derived(self, pc: ParsedClause, subject: str, segments: List[VerbSegment]) -> None:
        conj = pc.subject_conjuncts or ([strip_determiner(subject)] if subject else [])
        pc.conjunct_info = [self.analyze_np(c) for c in conj]
        if pc.conjunct_info:
            first = pc.conjunct_info[0]
            pc.derived_head = first.derived_head
            pc.derived_stems = set(first.derived_stems)
