"""Relation-aware association of supporting fragments to obligations (Stage H core).

Word overlap alone cannot tell "Exceptions for Critical findings must be approved
by the CISO" (supports "Critical findings must be remediated within 7 days") from
"Exceptions for High findings ..." (does not), and it connects any two sentences
that mention the same topic words. This module replaces that with three steps,
all local and deterministic (no LLM, no API):

1. **Sentence frames** (spaCy dependency parse): subject head and its modifiers,
   nouns attached to the subject ("Exceptions *for Critical findings*"), verbs,
   objects, agent ("approved *by the CISO*"), and the sentence's relation type:
   exception, condition, deadline, approval, closure, escalation, constraint,
   evidence or plain obligation. Types come from syntax (an adverbial clause
   introduced by if/where/when, "within N days", a passive agent, negation) and
   a small cue lexicon, not from shared words.

2. **Pair features** between an obligation A and a candidate fragment T:
   - topic alignment: T is *about* what A is about (T's subject or its attached
     nouns or object equal A's subject or object head);
   - action alignment: T names A's activity, as a verb or a derived noun
     ("remediate" / "remediation");
   - qualifier agreement or conflict: both mention a concept with a distinguishing
     modifier (critical vs high findings, privileged vs standard access); a
     conflict with no agreeing qualifier vetoes the pair outright;
   - rarity-weighted shared terms, semantic similarity (local MiniLM embeddings
     when the model is installed, otherwise character n-gram similarity, which
     only captures word forms), relation type, section role, same section, and
     whether T is a separate obligation by a different actor doing a different thing;
   - competition: how A ranks among all obligations for T, and T among all
     fragments for A.

3. **Scoring and acceptance**: a logistic model over those features, trained on
   the tuning policies only (bench/train_association.py writes the weights to
   association_weights.json), then two acceptance rules: a probability threshold,
   and a competition rule that attaches a fragment only to obligations scoring
   close to its best one, so one supporting rule is not spread across unrelated
   obligations.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

WEIGHTS_PATH = Path(__file__).with_name("association_weights.json")  # word-shape similarity fallback


def weights_path(similarity_kind: str) -> Path:
    """Weights are trained separately for each similarity backend, because the 'sem'
    feature has a different scale with MiniLM embeddings than with character n-grams."""
    if similarity_kind == "minilm":
        return Path(__file__).with_name("association_weights_minilm.json")
    return WEIGHTS_PATH

RELATION_TYPES = ("exception", "approval", "closure", "condition", "deadline", "escalation",
                  "constraint", "evidence", "related")
MODIFIER_SECTION_RE = re.compile(
    r"exception|exemption|waiver|approv|authori|evidence|record|monitor|escalat|report|clos|verif|"
    r"timeline|deadline|sla|hold|condition", re.I)
TIME_UNITS = {"day", "hour", "week", "month", "year", "minute", "business", "calendar", "working"}
FREQUENCY_WORDS = {"annually", "quarterly", "monthly", "weekly", "daily", "annual", "every", "periodically",
                   "six-monthly", "yearly"}
CONDITION_MARKS = {"if", "where", "when", "whenever", "once", "provided", "until", "after", "before", "following"}
EXCEPTION_LEMMAS = {"exception", "exemption", "waiver", "deviation", "unless", "except", "exempt", "override",
                    "overrides", "exclude", "waive"}
APPROVAL_LEMMAS = {"approve", "approval", "authorise", "authorize", "authorisation", "authorization", "sign-off",
                   "endorse", "ratify"}
CLOSURE_LEMMAS = {"close", "closure", "closed"}
ESCALATION_LEMMAS = {"escalate", "escalation", "notify", "notification", "report", "inform", "alert"}
EVIDENCE_LEMMAS = {"evidence", "record", "log", "document", "documentation", "retain", "attach", "screenshot",
                   "report", "ticket", "inventory"}

# Improvement stages, each switchable so it can be evaluated on its own (bench/association_ablation.py).
#   veto        hard qualifier veto only for genuine sibling categories; other conflicts are a soft penalty
#   stage       evidence-stage classification (existence / execution / approval / review / completion)
#   dependency  does the fragment depend on the obligation, or is it a separate obligation on the same subject
#   approval    approval frames: what is approved and by whom, matched to the obligation
#   clause      relation typing per clause ("...; retrospective approval must be obtained within 2 days")
#   backref     cautious resolution of definite back-references ("The incident record must ...")
#   actor_swap  the old different-actor penalty is replaced by the dependency test's sibling signal
ALL_STAGES = ("veto", "stage", "dependency", "approval", "clause", "backref", "actor_swap")
ENABLED: Set[str] = set(ALL_STAGES)
if __import__("os").environ.get("CONTROL_ASSOC_STAGES") is not None:   # e.g. "veto,stage"; "" = none
    ENABLED = {x.strip() for x in __import__("os").environ["CONTROL_ASSOC_STAGES"].split(",") if x.strip()} & set(ALL_STAGES)

# Modifier families that name genuine sibling categories. A conflict inside one of these
# ("Critical findings" vs "High findings") is a hard veto; other differing modifiers
# ("required approval" vs "final disposal approval") are only a soft penalty.
CATEGORY_FAMILIES = [
    {"critical", "high", "medium", "low", "moderate", "minor", "major", "severe"},
    {"public", "internal", "confidential", "restricted", "secret", "sensitive"},
    {"standard", "normal", "emergency"},
    {"privileged", "standard", "administrative", "temporary", "emergency"},
]
NON_CATEGORY_MODIFIERS = {
    "require", "required", "final", "approve", "approved", "authorized", "authorised", "authorize", "formal",
    "relevant", "applicable", "appropriate", "document", "documented", "new", "other", "additional", "current",
    "written", "retrospective", "prior", "initial", "independent", "accountable", "designated", "affected",
    "specific", "same", "original", "complete", "valid", "regular", "annual", "material", "minimum"}

# Evidence stages: what an evidence item proves, and what an obligation's action needs.
EVIDENCE_STAGE_WORDS = {
    "existence": {"plan", "policy", "procedure", "inventory", "configuration", "schedule", "register", "standard",
                  "catalogue", "catalog", "setting", "design", "architecture", "diagram", "current", "baseline",
                  "contact", "list", "version", "definition", "framework"},
    "execution": {"record", "log", "result", "attendance", "ticket", "output", "notification", "history",
                  "timestamp", "scan", "test", "exercise", "activity", "action", "transfer", "hash", "collection",
                  "triage", "containment", "eradication", "recovery", "deployment", "implementation", "request",
                  "performed", "generation", "rotation", "revocation", "export", "health", "change"},
    "approval": {"approval", "authorisation", "authorization", "sign-off", "approver", "approved", "authorised",
                 "authorized", "exception"},
    "review": {"review", "recertification", "assessment", "attestation", "monitoring", "report", "audit",
               "analysis", "evaluation", "metric", "reporting"},
    "completion": {"closure", "validation", "remediation", "post-incident", "verification", "completion",
                   "lesson", "corrective", "follow-up", "resolution", "disposal", "decommissioning", "mitigation"},
}
OBLIGATION_STAGE_VERBS = {
    "existence": {"maintain", "document", "define", "establish", "store", "keep", "publish", "develop", "retain",
                  "include", "describe", "identify", "inventory", "classify"},
    "execution": {"perform", "exercise", "test", "scan", "rotate", "disable", "record", "forward", "generate",
                  "encrypt", "log", "collect", "triage", "implement", "patch", "revoke", "remove", "provision",
                  "assign", "preserve", "notify", "transfer", "archive", "delete", "dispose", "back", "restrict",
                  "synchronize", "protect", "run", "execute", "apply", "deploy", "replace", "create", "use",
                  "prepare", "submit", "raise", "follow", "contain", "escalate", "calculate"},
    "approval": {"approve", "authorise", "authorize", "sign", "endorse"},
    "review": {"review", "monitor", "recertify", "assess", "report", "audit", "analyse", "analyze", "evaluate",
               "investigate", "consider", "reassess", "attest"},
    "completion": {"close", "remediate", "validate", "verify", "complete", "resolve", "confirm", "mitigate",
                   "retire", "destroy", "decommission"},
}
GENERIC_VERBS = {"be", "have", "include", "use", "ensure", "make", "require", "need", "apply", "follow", "take",
                 "provide", "support", "consider", "do", "remain", "obtain", "record", "document", "maintain"}
# Derivation keys shared by a verb and its nouns; groups of words with the same meaning here.
_IRREGULAR_KEYS = {"revocation": "revok", "revoke": "revok", "verify": "verif", "verification": "verif",
                   "recertify": "recertif", "recertification": "recertif", "analysis": "analy", "analyse": "analy",
                   "analyze": "analy", "deletion": "dispos", "delete": "dispos", "destroy": "dispos",
                   "destruction": "dispos", "disposal": "dispos", "dispose": "dispos", "erase": "dispos",
                   "purge": "dispos", "authorise": "approv", "authorize": "approv", "authorisation": "approv",
                   "authorization": "approv", "sign-off": "approv", "approval": "approv", "approve": "approv",
                   "exemption": "except", "waiver": "except", "deviation": "except", "exception": "except",
                   "failure": "fail", "fail": "fail"}
_SUFFIXES = ("ification", "isation", "ization", "ment", "ance", "ence", "ure", "ion", "al", "ing", "ed", "e", "s")


def derivation_key(word: str) -> str:
    """'rotation'/'rotate' -> 'rotat', 'closure'/'close' -> 'clos', 'approval'/'approve' -> 'approv'."""
    w = word.lower().strip()
    if w in _IRREGULAR_KEYS:
        return _IRREGULAR_KEYS[w]
    for suf in _SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 4 and not (suf == "s" and w.endswith("ss")):
            return w[: -len(suf)] + ("ify" if suf == "ification" else "")
    return w


GENERIC_NOUN_KEYS = {"requirement", "policy", "record", "information", "data", "system", "process", "bank", "control",
                    "evidence", "time", "date", "day", "period", "owner", "team", "person", "user"}
SECTION_REF_RE = re.compile(r"\b(?:section|clause|paragraph)\s+(\d+(?:\.\d+)*)", re.I)
DEFINITE_DETS = {"the", "this", "that", "such", "these", "those"}


# --------------------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _nlp():
    import spacy
    return spacy.load("en_core_web_sm", disable=["ner"])


def _concept(token_or_word, terms_fn) -> Optional[str]:
    word = token_or_word if isinstance(token_or_word, str) else token_or_word.lemma_
    t = terms_fn(word)
    return next(iter(t)) if t else None


@dataclass
class Frame:
    subj: Set[str] = field(default_factory=set)          # subject head concept(s)
    subj_attached: Set[str] = field(default_factory=set)  # nouns attached to the subject ("for Critical findings")
    verbs: Set[str] = field(default_factory=set)
    objects: Set[str] = field(default_factory=set)
    agent: Set[str] = field(default_factory=set)
    mods: Dict[str, Set[str]] = field(default_factory=lambda: defaultdict(set))  # noun concept -> modifier words
    nouns: Set[str] = field(default_factory=set)
    relations: Set[str] = field(default_factory=set)
    negated: bool = False
    # Added for the dependency, evidence-stage, approval and back-reference features.
    mod_groups: List[Set[str]] = field(default_factory=list)  # modifiers coordinated together ("Critical or High")
    verb_keys: Set[str] = field(default_factory=set)          # derivation keys of the main verbs (non-generic)
    noun_keys: Set[str] = field(default_factory=set)          # derivation keys of every noun
    subj_keys: Set[str] = field(default_factory=set)
    subj_pass_keys: Set[str] = field(default_factory=set)     # passive subject: the thing acted on
    obj_keys: Set[str] = field(default_factory=set)           # active objects, incl. coordinated ones
    modal_main: bool = False                                   # main verb carries must/shall/should/may
    ev_stages: Set[str] = field(default_factory=set)          # what the sentence would prove as evidence
    req_stages: Set[str] = field(default_factory=set)         # what evidence the obligation's action needs
    approved: Set[str] = field(default_factory=set)           # keys of what an approval frame approves
    approver: Set[str] = field(default_factory=set)
    mentions_approval: bool = False
    definite_subj: Optional[str] = None                        # concept of a "the/this X" subject
    section_refs: Set[str] = field(default_factory=set)
    clauses: List[Tuple[Set[str], Set[str]]] = field(default_factory=list)  # (terms, relations) per clause

    @property
    def topic(self) -> Set[str]:
        return self.subj | self.subj_attached | self.objects

    @property
    def topic_keys(self) -> Set[str]:
        return self.subj_keys | self.obj_keys


def _relations(doc) -> Set[str]:
    """Relation types of one sentence or clause, from syntax and cue words."""
    R: Set[str] = set()
    root = next((t for t in doc if t.dep_ == "ROOT"), None)
    lemmas = {t.lemma_.lower() for t in doc}
    lower = doc.text.lower()
    negated = any(t.dep_ == "neg" for t in doc)
    agent = any(t.dep_ == "pobj" and t.head.dep_ == "agent" for t in doc)
    main = {root.lemma_.lower()} | {t.lemma_.lower() for t in doc if t.dep_ in ("nsubj", "nsubjpass") and t.head == root} \
        if root is not None else set()
    root_lemma = root.lemma_.lower() if root is not None else ""
    subj_lemmas = {t.lemma_.lower() for t in doc if t.dep_ in ("nsubj", "nsubjpass") and t.head == root}
    if lemmas & EXCEPTION_LEMMAS or re.search(
            r"\blegal hold|\bdoes not (?:remove|change|reset|apply)|\bnot apply\b|\binterruption\b|\bsuspension\b"
            r"|\b(?:could not|cannot|can not) be (?:completed|met|followed|achieved)\b", lower):
        R.add("exception")
    # The sentence's main predicate decides between overlapping cues:
    # "Exceptions ... require approval from X" is an approval rule about exceptions;
    # "Evidence must include ..." / "... retained as evidence" is an evidence rule.
    if root_lemma in APPROVAL_LEMMAS or re.search(r"\brequires? (?:\w+ )?approval|\bmust (?:\w+ )?approve\b", lower):
        R.add("approval_main")
    if "evidence" in subj_lemmas or re.search(r"\b(?:retained|kept|recorded) as evidence\b|\bevidence (?:must|should) include\b", lower):
        R.add("evidence_main")
    if any(t.dep_ == "advcl" and any(ch.lower_ in CONDITION_MARKS for ch in t.children) for t in doc) or \
            re.match(r"\s*(if|where|when|once|for)\b", lower) or "calculated from" in lower:
        R.add("condition")
    if re.search(r"\bwithin\s+\w+", lower) and (lemmas & TIME_UNITS) or re.search(r"\bno later than\b|\bby the next\b", lower) \
            or (lemmas & FREQUENCY_WORDS) or re.search(r"\bat least (?:once|every)\b", lower):
        R.add("deadline")
    if lemmas & APPROVAL_LEMMAS and (agent or re.search(r"approv\w* (?:from|by|of)|requires? (?:\w+ )?approval", lower)):
        R.add("approval")
    # The clause itself is about an approval: its subject or object is an approval, or its
    # main verb is approve ("retrospective approval must be obtained within 2 days").
    if root is not None and (root.lemma_.lower() in _APPROVAL_VERBS or any(
            t.lemma_.lower() in _APPROVAL_NOUNS and t.dep_ in ("nsubj", "nsubjpass", "dobj") and t.head == root for t in doc)):
        R.add("approval_core")
    # A closure rule is one whose main predicate or subject is closing, not one that
    # merely mentions closure in a side clause ("reopened after closure").
    if main & CLOSURE_LEMMAS or "marked remediated" in lower or "marked as closed" in lower:
        R.add("closure")
    if lemmas & ESCALATION_LEMMAS and re.search(r"escalat|report\w* to|notif|inform", lower):
        # With clause typing on, escalation needs an escalating verb (or the noun "escalation"),
        # not a noun used as a label ("notification arrangements are documented").
        if "clause" not in ENABLED or any(
                (t.pos_ == "VERB" and t.lemma_.lower() in ("escalate", "notify", "report", "inform", "alert")
                 and t.dep_ not in ("amod", "compound")) or t.lemma_.lower() == "escalation" for t in doc):
            R.add("escalation")
    if negated or re.search(r"\bprohibited\b|\bnot sufficient\b|\bmay not\b|\bcannot\b|\bexceed\b|\bmaximum\b"
                           r"|\bprotected against\b", lower):
        R.add("constraint")
    return R


_APPROVAL_NOUNS = {"approval", "authorisation", "authorization", "sign-off", "signoff"}
_APPROVAL_VERBS = {"approve", "authorise", "authorize", "endorse", "ratify"}


def _approval_frame(doc, f: Frame) -> None:
    """What is approved and by whom: "X must be approved by Y", "approval of X from Y",
    "X disposal approval must be obtained from Y", "Exceptions require approval from Y"."""
    def keys(tok):
        out = {derivation_key(tok.lemma_)}
        for ch in tok.children:
            if ch.dep_ in ("compound", "amod", "nmod") and ch.lemma_.lower() not in NON_CATEGORY_MODIFIERS \
                    and ch.pos_ in ("NOUN", "PROPN", "ADJ"):
                out.add(derivation_key(ch.lemma_))
        return out

    def agent_of(tok):
        out = set()
        for ch in tok.children:
            if ch.dep_ == "agent" or (ch.dep_ == "prep" and ch.lower_ in ("by", "from")):
                for g in ch.children:
                    if g.dep_ == "pobj":
                        out |= keys(g)
        return out

    for t in doc:
        lem = t.lemma_.lower()
        if lem in _APPROVAL_VERBS and t.pos_ == "VERB" and t.dep_ not in ("amod", "compound"):
            f.mentions_approval = True
            for ch in t.children:
                if ch.dep_ in ("nsubjpass", "dobj"):
                    f.approved |= keys(ch)
                    for cj in ch.conjuncts:
                        f.approved |= keys(cj)
            f.approver |= agent_of(t)
        elif lem in _APPROVAL_NOUNS and t.pos_ in ("NOUN", "PROPN"):
            f.mentions_approval = True
            f.approved |= {k for k in keys(t) if k != "approv"}
            for ch in t.children:
                if ch.dep_ == "prep" and ch.lower_ in ("of", "for"):
                    for g in ch.children:
                        if g.dep_ == "pobj":
                            f.approved |= keys(g)
            f.approver |= agent_of(t) | agent_of(t.head)
            # "Exceptions require approval": the subject of require/need is what is approved.
            if t.dep_ == "dobj" and t.head.lemma_.lower() in ("require", "need"):
                for ch in t.head.children:
                    if ch.dep_ in ("nsubj", "nsubjpass"):
                        f.approved |= keys(ch)


def _split_clauses(doc) -> List[str]:
    """Split at semicolons and at coordinated main clauses that have their own subject."""
    cuts = set()
    root = next((t for t in doc if t.dep_ == "ROOT"), None)
    for t in doc:
        if t.text == ";":
            cuts.add(t.i)
    if root is not None:
        for cj in root.conjuncts:
            if cj.i > root.i and cj.pos_ in ("VERB", "AUX") and any(c.dep_ in ("nsubj", "nsubjpass") for c in cj.children):
                start = min(x.i for x in cj.subtree)
                cc = [x for x in doc[max(start - 2, 0):start] if x.dep_ == "cc" or x.text == ","]
                cuts.add(cc[0].i if cc else start)
    if not cuts:
        return [doc.text]
    out, prev = [], 0
    for c in sorted(cuts):
        seg = doc[prev:c].text.strip(" ;,")
        if seg:
            out.append(seg)
        prev = c + 1 if doc[c].text in (";", ",") or doc[c].dep_ == "cc" else c
    seg = doc[prev:].text.strip(" ;,")
    if seg:
        out.append(seg)
    return out if len(out) > 1 else [doc.text]


_GENERIC_EVIDENCE_HEADS = {"result", "record", "report", "log", "evidence", "output", "document", "file", "history",
                           "ticket"}
_ACTIVITY_VERBS = {"perform", "conduct", "carry", "complete", "undertake", "execute", "require", "need", "obtain",
                   "do", "have"}


def _stages(words: Set[str], table: Dict[str, Set[str]]) -> Set[str]:
    return {stage for stage, ws in table.items() if words & ws}


def parse_frames(texts: Sequence[str], terms_fn) -> List[Frame]:
    nlp = _nlp()
    frames = []
    clause_jobs: List[Tuple[int, List[str]]] = []
    for idx, doc in enumerate(nlp.pipe([t[:600] for t in texts], batch_size=64)):
        f = Frame()
        root = next((t for t in doc if t.dep_ == "ROOT"), None)
        for tok in doc:
            c = None
            if tok.pos_ in ("NOUN", "PROPN"):
                c = _concept(tok, terms_fn)
                f.noun_keys.add(derivation_key(tok.lemma_))
                if c:
                    f.nouns.add(c)
                    for ch in tok.children:
                        if ch.dep_ in ("amod", "compound", "nmod") and ch.pos_ in ("ADJ", "NOUN", "PROPN", "VERB"):
                            # "Medium or Low exceptions": coordinated modifiers all apply
                            group = [ch] + [x for x in ch.subtree if x.dep_ == "conj" and x.head.i in (ch.i,)]
                            for mt in group:
                                m = mt.lemma_.lower()
                                if len(m) > 2:
                                    f.mods[c].add(m)
                            if len(group) >= 2:
                                f.mod_groups.append({mt.lemma_.lower() for mt in group})
            if tok.dep_ in ("nsubj", "nsubjpass") and tok.head == root and tok.pos_ in ("NOUN", "PROPN"):
                if c:
                    f.subj.add(c)
                    if any(ch.dep_ == "det" and ch.lower_ in DEFINITE_DETS for ch in tok.children):
                        f.definite_subj = c
                f.subj_keys.add(derivation_key(tok.lemma_))
                for d in tok.subtree:
                    if d is not tok and d.pos_ in ("NOUN", "PROPN") and d.dep_ in ("pobj", "compound", "conj"):
                        dc = _concept(d, terms_fn)
                        if dc:
                            f.subj_attached.add(dc)
            if tok.pos_ in ("VERB", "AUX") and (tok == root or (tok.head == root and tok.dep_ in ("conj", "xcomp"))):
                if tok.pos_ == "VERB":
                    vc = _concept(tok, terms_fn)
                    if vc:
                        f.verbs.add(vc)
                    if tok.lemma_.lower() not in GENERIC_VERBS:
                        f.verb_keys.add(derivation_key(tok.lemma_))
                if any(ch.dep_ == "aux" and ch.lower_ in ("must", "shall", "should", "may") for ch in tok.children):
                    f.modal_main = True
            # The thing acted on: any passive subject ("ensure that test results are recorded"),
            # or the subject of "must be <participle>" ("Alerts must be triaged").
            if tok.pos_ in ("NOUN", "PROPN") and (tok.dep_ == "nsubjpass" or (
                    tok.dep_ == "nsubj" and tok.head.lemma_ == "be"
                    and any(ch.dep_ == "acomp" and ch.tag_ == "VBN" for ch in tok.head.children))):
                f.subj_pass_keys.add(derivation_key(tok.lemma_))
                for ch in tok.children:
                    if ch.dep_ == "compound":
                        f.subj_pass_keys.add(derivation_key(ch.lemma_))
            if tok.dep_ in ("dobj", "attr") and tok.head.pos_ in ("VERB", "AUX") and tok.pos_ in ("NOUN", "PROPN"):
                if c:
                    f.objects.add(c)
                f.obj_keys.add(derivation_key(tok.lemma_))
                for cj in tok.conjuncts:
                    f.obj_keys.add(derivation_key(cj.lemma_))
            if tok.dep_ == "pobj" and tok.head.dep_ == "agent":
                if c:
                    f.agent.add(c)
            if tok.dep_ == "neg":
                f.negated = True
        f.relations = _relations(doc)
        # What an item proves is named by its head nouns and their adjectives ("Current ... plans",
        # "corrective action tracking"), not by nouns used as modifiers ("disaster recovery plans").
        words = {t.lemma_.lower() for t in doc if t.pos_ in ("NOUN", "PROPN") and t.dep_ not in ("compound", "nmod")} | \
            {x for t in doc if t.pos_ in ("ADJ", "VERB") and t.dep_ in ("amod", "ROOT", "conj")
             for x in (t.lemma_.lower(), t.lower_)}
        # A generic head ("verification results", "remediation tickets") takes its stage from its modifier.
        for t in doc:
            if t.pos_ in ("NOUN", "PROPN") and t.lemma_.lower() in _GENERIC_EVIDENCE_HEADS:
                words |= {ch.lemma_.lower() for ch in t.children if ch.dep_ in ("compound", "amod", "nmod")}
        f.ev_stages = _stages(words, EVIDENCE_STAGE_WORDS)
        main_verbs = {t.lemma_.lower() for t in doc if t.pos_ == "VERB"
                      and (t == root or (t.head == root and t.dep_ in ("conj", "xcomp")) or
                           (root is not None and t.head.head == root and t.dep_ == "conj"))}
        f.req_stages = _stages(main_verbs, OBLIGATION_STAGE_VERBS)
        # "The eligibility assessment must be performed", "changes require impact assessment and
        # approval": with a generic verb the activity is named by its subject or object noun.
        if main_verbs & _ACTIVITY_VERBS or not f.req_stages:
            acts = {t.lemma_.lower() for t in doc if t.pos_ in ("NOUN", "PROPN") and t.head is not None
                    and ((t.dep_ in ("nsubjpass", "dobj") and t.head.lemma_.lower() in main_verbs)
                         or (t.dep_ == "conj" and t.head.dep_ in ("nsubjpass", "dobj")))}
            f.req_stages |= _stages(acts, EVIDENCE_STAGE_WORDS)
        _approval_frame(doc, f)
        if f.mentions_approval and "approval" not in f.req_stages and "approv" not in f.approved:
            # An obligation that itself requires approval ("... before the required approval") needs approval evidence.
            f.req_stages.add("approval")
        f.section_refs = set(SECTION_REF_RE.findall(doc.text))
        clauses = _split_clauses(doc)
        if len(clauses) > 1:
            clause_jobs.append((idx, clauses))
        frames.append(f)
    if clause_jobs:
        flat = [c for _, cs in clause_jobs for c in cs]
        parsed = iter(nlp.pipe(flat, batch_size=64))
        for idx, cs in clause_jobs:
            for c in cs:
                cd = next(parsed)
                frames[idx].clauses.append((terms_fn(c), _relations(cd)))
    return frames


def primary_relation(relations: Set[str], kind: str, anchor_relations: Optional[Set[str]] = None) -> str:
    if kind == "evidence" or "evidence_main" in relations:
        return "evidence"
    if "approval_main" in relations or ("approval" in ENABLED and "approval_core" in relations):
        return "approval"
    for r in RELATION_TYPES:
        # A fragment of the same kind as the obligation itself (another exception rule
        # for an exception obligation) elaborates it rather than excusing it.
        if anchor_relations is not None and r in ("exception", "closure") and r in relations \
                and primary_relation(anchor_relations, "requirement") == r:
            return "related"
        if r in relations:
            return r
    return "related"


# --------------------------------------------------------------------------------------
# Similarity
# --------------------------------------------------------------------------------------
class Similarity:
    """Semantic similarity from local MiniLM embeddings when installed; otherwise
    character n-gram TF-IDF cosine over the document's own units."""

    def __init__(self, texts: Sequence[str]):
        self.kind = "char_ngram"
        self.matrix = None
        provider = None
        try:
            from .local_embeddings import local_provider
            provider = local_provider()
        except Exception:
            provider = None
        if provider is not None:
            self.kind = "minilm"
            self.matrix = provider.encode_batch([t[:600] for t in texts], batch_size=8)
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)
            m = vec.fit_transform(texts)
            self.matrix = m

    def pairwise(self) -> np.ndarray:
        if self.kind == "minilm":
            return np.clip(self.matrix @ self.matrix.T, 0, 1)
        return (self.matrix @ self.matrix.T).toarray()


# --------------------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------------------
FEATURES = [
    "bias", "lex", "lex_gated", "n_shared", "topic_align", "action_align", "agent_align", "qual_match",
    "qual_conflict", "family_conflict", "sem", "rel_exception", "rel_approval", "rel_condition", "rel_deadline", "rel_closure",
    "rel_escalation", "rel_constraint", "rel_evidence", "modifier_section", "same_section", "other_obligation",
    "anchor_rank_for_target", "target_rank_for_anchor", "relative_to_best",
    "sem_rank_for_anchor", "sem_rank_for_target", "sem_z",
    # proposal 5: uncertain qualifier conflicts are a soft penalty, not a veto
    "qual_conflict_soft",
    # proposal 2: evidence stages
    "stage_match", "stage_mismatch", "evidence_object_match",
    # proposal 1 (+4): dependency test
    "dep_object", "dep_nominal", "dep_qualifies", "dep_explicit_ref", "dep_backref", "sibling_obligation",
    # proposal 4: approval frames
    "approval_object_match", "approval_needed",
]


def modifier_families(disc: Dict[str, Set[str]]) -> List[Set[str]]:
    """Groups of modifiers that distinguish siblings of the same concept, merged when they
    overlap: {critical, high, medium, low} for findings and for exceptions alike."""
    fams: List[Set[str]] = []
    for ms in disc.values():
        ms = set(ms)
        merged = [f for f in fams if f & ms]
        for f in merged:
            ms |= f
            fams.remove(f)
        fams.append(ms)
    return [f for f in fams if len(f) >= 2]


def discriminating_modifiers(frames: Iterable[Frame]) -> Dict[str, Set[str]]:
    """Modifiers that separate instances of a concept within the document, e.g. finding:
    {critical, high, medium}; a modifier seen with only one value is not distinguishing."""
    seen: Dict[str, Counter] = defaultdict(Counter)
    for f in frames:
        for c, ms in f.mods.items():
            for m in ms:
                seen[c][m] += 1
    return {c: {m for m in cnt} for c, cnt in seen.items() if len(cnt) >= 2}


_TABLE_CELL_RE = re.compile(r"(?:^|;\s*)([A-Za-z][\w /-]{1,30}):\s*([A-Za-z][\w-]*)")


def sibling_categories(frames: Sequence[Frame], texts: Sequence[str]) -> List[Set[str]]:
    """Modifier sets that name genuine sibling categories in this document: values listed
    in parallel (table rows "Severity: Critical; ...", coordinated "Critical or High"),
    or a known category family (severity, data classification, change type)."""
    groups: List[Set[str]] = [set(f) for f in CATEGORY_FAMILIES]
    by_key: Dict[str, Set[str]] = defaultdict(set)
    for t in texts:
        for k, v in _TABLE_CELL_RE.findall(t):
            by_key[k.strip().lower()].add(v.lower())
    groups += [v for v in by_key.values() if len(v) >= 2]
    for f in frames:
        groups += [g for g in f.mod_groups if len(g) >= 2]
    return [{m for m in g if m not in NON_CATEGORY_MODIFIERS} for g in groups]


@dataclass
class PairContext:
    idf: Dict[str, float]
    disc: Dict[str, Set[str]]
    families: List[Set[str]]
    sim: np.ndarray
    index: Dict[str, int]
    categories: List[Set[str]] = field(default_factory=list)
    backref: Dict[Tuple[str, str], float] = field(default_factory=dict)
    sections: Dict[str, Optional[str]] = field(default_factory=dict)


_CUE_RELATIONS = {"exception", "condition", "approval", "deadline", "closure", "escalation", "evidence"}


def _section_matches(ref: str, section: Optional[str]) -> bool:
    sec = (section or "").rstrip(".")
    return bool(sec) and (sec == ref or sec.startswith(ref + "."))


def dependency_features(a, b, fa: Frame, fb: Frame, ctx: "PairContext", rel: str, topic: bool,
                        action: bool) -> Dict[str, float]:
    """Proposals 1, 2 and 4: does fragment b depend on obligation a, and does its kind of
    evidence or approval fit a's action. All zero for a stage that is switched off."""
    out = {n: 0.0 for n in ("stage_match", "stage_mismatch", "evidence_object_match", "dep_object", "dep_nominal",
                            "dep_qualifies", "dep_explicit_ref", "dep_backref", "sibling_obligation",
                            "approval_object_match", "approval_needed")}
    is_evidence = rel == "evidence"
    if "stage" in ENABLED and is_evidence and fa.req_stages and fb.ev_stages:
        out["stage_match"] = float(bool(fa.req_stages & fb.ev_stages))
        out["stage_mismatch"] = float(not (fa.req_stages & fb.ev_stages))
        a_things = fa.obj_keys | fa.subj_keys | fa.verb_keys
        out["evidence_object_match"] = float(bool(a_things & fb.noun_keys))
    backref = ctx.backref.get((a.uid, b.uid), 0.0) if "backref" in ENABLED else 0.0
    out["dep_backref"] = backref
    if "dependency" in ENABLED:
        # b is about what a acts on or introduces: a's object; a's passive subject named inside b
        # ("verified by recalculating the hash"); or b's subject is a thing a mentions outside its
        # own subject ("covered by an approved exception" -> "An exception must identify ...").
        dep_object = bool(fb.topic_keys & fa.obj_keys) or bool((fb.noun_keys - fb.subj_keys) & fa.subj_pass_keys) \
            or bool(fb.subj_keys & (fa.noun_keys - fa.subj_keys - GENERIC_NOUN_KEYS))
        dep_nominal = bool(fa.verb_keys & fb.noun_keys)
        explicit = any(_section_matches(r, a.section) for r in fb.section_refs) or \
            any(_section_matches(r, b.section) for r in fa.section_refs)
        qualifies = rel in _CUE_RELATIONS and (action or topic or dep_object or dep_nominal)
        out.update(dep_object=float(dep_object), dep_nominal=float(dep_nominal),
                   dep_explicit_ref=float(explicit), dep_qualifies=float(qualifies))
        depends = dep_object or dep_nominal or explicit or qualifies or backref > 0
        same_thing = bool(fa.topic_keys & fb.topic_keys) or topic
        # Both must be obligations in their own right (a table row is not a separate duty).
        if (b.kind == "requirement" and fb.modal_main and fa.modal_main and not depends and same_thing
                and not (fa.verb_keys & fb.verb_keys) and rel in ("related", "constraint", "escalation")):
            out["sibling_obligation"] = 1.0   # its own duty on the same subject, not support for a's
    if "approval" in ENABLED and fb.approved | fb.approver or ("approval" in ENABLED and rel == "approval"):
        a_things = {_canon(k) for k in (fa.obj_keys | fa.subj_keys | fa.verb_keys | fa.noun_keys)}
        out["approval_object_match"] = float(bool({_canon(k) for k in fb.approved} & a_things - {"approv"}))
        out["approval_needed"] = float(fa.mentions_approval and rel == "approval")
    return out


def _canon(k: str) -> str:
    return _IRREGULAR_KEYS.get(k, k)


def raw_pair(a, b, fa: Frame, fb: Frame, ctx: PairContext, core_gate) -> Dict[str, float]:
    shared = a.terms & b.terms
    lex = sum(max(ctx.idf.get(t, 0.0), 1.0) * (1.5 if t in a.core else 1.0) for t in shared)
    gated = lex if (shared & a.core and shared & b.core) else 0.0
    a_topic = fa.subj | fa.objects | (a.core & fa.nouns)
    topic = len(a_topic & fb.topic) > 0
    a_action = fa.verbs | (a.core - fa.nouns)
    action = len(a_action & (fb.verbs | fb.nouns)) > 0
    agent = len((fa.agent | fa.subj) & fb.agent) > 0 and bool(fa.agent)
    qual_match = qual_conflict = soft_conflict = 0.0
    for c in (fa.nouns & fb.nouns):
        d = ctx.disc.get(c)
        if not d:
            continue
        ma, mb = fa.mods.get(c, set()) & d, fb.mods.get(c, set()) & d
        if ma and mb:
            if ma & mb:
                qual_match = 1.0
            elif "veto" not in ENABLED:
                qual_conflict = 1.0
            elif any(ma & g and mb & g for g in ctx.categories):
                qual_conflict = 1.0     # "Critical findings" vs "High findings": a genuine sibling
            elif (ma - NON_CATEGORY_MODIFIERS) and (mb - NON_CATEGORY_MODIFIERS):
                soft_conflict = 1.0     # different, but not known to be sibling categories
    # The same distinguishing family on different heads ("Critical findings" vs "Medium or
    # Low exceptions") still separates the two sentences.
    all_a = set().union(*fa.mods.values()) if fa.mods else set()
    all_b = set().union(*fb.mods.values()) if fb.mods else set()
    family_conflict = 0.0
    for fam in (ctx.families if "veto" not in ENABLED else ctx.categories):
        ma, mb = all_a & fam, all_b & fam
        if ma and mb:
            if ma & mb:
                qual_match = max(qual_match, 0.5)
            elif not qual_match:
                family_conflict = 1.0
    sem = float(ctx.sim[ctx.index[a.uid], ctx.index[b.uid]])
    rel_set = fb.relations
    if "clause" in ENABLED and fb.clauses:
        # Type the clause that is about this obligation, not the sentence as a whole.
        best = max(fb.clauses, key=lambda c: len(c[0] & a.terms))
        # Only a clause with its own relation cue overrides the sentence's type.
        if best[0] & a.terms and best[1] - {"constraint"}:
            rel_set = best[1] | ({"evidence_main"} & fb.relations)
    rel = primary_relation(rel_set, b.kind, fa.relations)
    other = 0.0
    if b.kind == "requirement" and b.req is not None and a.req is not None and "actor_swap" not in ENABLED:
        actors_differ = bool(a.req.actor and b.req.actor and a.req.actor.casefold() != b.req.actor.casefold())
        if rel == "related" and not action and (actors_differ or not topic):
            other = 1.0
    extra = dependency_features(a, b, fa, fb, ctx, rel, topic, action)
    feats = {
        "lex": math.log1p(lex), "lex_gated": math.log1p(gated), "n_shared": min(len(shared), 8) / 8.0,
        "topic_align": float(topic), "action_align": float(action), "agent_align": float(agent),
        "qual_match": qual_match, "qual_conflict": qual_conflict, "family_conflict": family_conflict, "sem": sem,
        "modifier_section": float(bool(b.section_title and MODIFIER_SECTION_RE.search(b.section_title))),
        "same_section": float((a.section or "").rstrip(".") == (b.section or "").rstrip(".") and bool(a.section)),
        "other_obligation": other,
        "qual_conflict_soft": soft_conflict,
    }
    feats.update(extra)
    for r in RELATION_TYPES[:-1]:
        feats[f"rel_{r}"] = float(rel == r)
    feats["_rel"] = rel
    feats["_shared"] = sorted(shared)
    feats["_lexraw"] = lex
    return feats


def add_competition(pairs: Dict[Tuple[str, str], Dict[str, float]], key="lex") -> None:
    """Rank features: where A stands among all obligations for T, and T among all fragments for A."""
    by_t: Dict[str, List[Tuple[float, str]]] = defaultdict(list)
    by_a: Dict[str, List[Tuple[float, str]]] = defaultdict(list)
    for (a, t), f in pairs.items():
        v = f[key] + 0.5 * f["sem"]
        by_t[t].append((v, a))
        by_a[a].append((v, t))
    rank_t = {}
    best_t = {}
    for t, lst in by_t.items():
        lst.sort(reverse=True)
        best_t[t] = lst[0][0] or 1e-9
        for i, (_, a) in enumerate(lst):
            rank_t[(a, t)] = i + 1
    rank_a = {}
    for a, lst in by_a.items():
        lst.sort(reverse=True)
        for i, (_, t) in enumerate(lst):
            rank_a[(a, t)] = i + 1
    # Semantic ranks and a within-anchor z-score: raw cosines differ in scale between
    # documents and backends, their order and spread are what carries meaning.
    sem_a: Dict[str, List[Tuple[float, str]]] = defaultdict(list)
    sem_t: Dict[str, List[Tuple[float, str]]] = defaultdict(list)
    for (a, t), f in pairs.items():
        sem_a[a].append((f["sem"], t))
        sem_t[t].append((f["sem"], a))
    for a, lst in sem_a.items():
        lst.sort(reverse=True)
        vals = np.array([v for v, _ in lst])
        mu, sd = float(vals.mean()), float(vals.std()) or 1.0
        for i, (v, t) in enumerate(lst):
            pairs[(a, t)]["sem_rank_for_anchor"] = 1.0 / (i + 1)
            pairs[(a, t)]["sem_z"] = max(min((v - mu) / sd, 4.0), -4.0) / 4.0
    for t, lst in sem_t.items():
        lst.sort(reverse=True)
        for i, (v, a) in enumerate(lst):
            pairs[(a, t)]["sem_rank_for_target"] = 1.0 / (i + 1)
    for (a, t), f in pairs.items():
        f["anchor_rank_for_target"] = 1.0 / rank_t[(a, t)]
        f["target_rank_for_anchor"] = 1.0 / rank_a[(a, t)]
        f["relative_to_best"] = (f[key] + 0.5 * f["sem"]) / best_t[t]


def vector(f: Dict[str, float]) -> np.ndarray:
    return np.array([1.0 if n == "bias" else float(f.get(n, 0.0)) for n in FEATURES])


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------
@dataclass
class AssociationModel:
    weights: np.ndarray
    threshold: float = 0.5
    competition: float = 0.6
    max_links: int = 8
    meta: dict = field(default_factory=dict)

    def prob(self, f: Dict[str, float]) -> float:
        # Hard rule: the same concept explicitly qualified for a different sibling category
        # ("High findings" vs "Critical findings") never supports the obligation.
        if f.get("qual_conflict") and f.get("qual_match", 0) < 1:
            return 0.0
        z = float(vector(f) @ self.weights)
        return 1.0 / (1.0 + math.exp(-max(min(z, 30), -30)))

    @classmethod
    def load(cls, path: Path = WEIGHTS_PATH) -> Optional["AssociationModel"]:
        if not path.exists():
            return None
        d = json.loads(path.read_text(encoding="utf-8"))
        if d.get("features") != FEATURES:
            return None
        return cls(np.array(d["weights"]), d["threshold"], d["competition"], d["max_links"], d.get("meta", {}))

    def save(self, path: Path = WEIGHTS_PATH) -> None:
        path.write_text(json.dumps({
            "features": FEATURES, "weights": [round(float(w), 5) for w in self.weights],
            "threshold": self.threshold, "competition": self.competition, "max_links": self.max_links,
            "meta": self.meta}, indent=2), encoding="utf-8")


def select_links(probs: Dict[Tuple[str, str], float], model: AssociationModel) -> Dict[str, List[Tuple[str, float]]]:
    """Accept a pair if it clears the threshold and is close to the fragment's best obligation."""
    best_t: Dict[str, float] = defaultdict(float)
    for (a, t), p in probs.items():
        best_t[t] = max(best_t[t], p)
    out: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
    for (a, t), p in probs.items():
        if p >= model.threshold and p >= model.competition * best_t[t]:
            out[a].append((t, p))
    for a in out:
        out[a].sort(key=lambda x: -x[1])
        del out[a][model.max_links:]
    return out


def resolve_backrefs(units, frames: Dict[str, Frame]) -> Dict[Tuple[str, str], float]:
    """A fragment whose subject is a definite noun phrase ("The incident record must ...")
    refers to the obligation in the same section that introduces that noun. When several
    obligations there introduce it, the reference is ambiguous: each gets an equal share
    instead of guessing one."""
    out: Dict[Tuple[str, str], float] = {}
    for b in units:
        fb = frames[b.uid]
        c = fb.definite_subj
        if not c or not b.section:
            continue
        cands = [a for a in units if a.uid != b.uid and a.kind == "requirement" and a.section == b.section
                 and c in frames[a.uid].nouns
                 and frames[a.uid].definite_subj != c]
        if not cands:
            continue
        share = 1.0 / len(cands)
        for a in cands:
            out[(a.uid, b.uid)] = share
    return out


def build_pairs(anchors, targets, units, idf) -> Tuple[Dict[Tuple[str, str], Dict[str, float]], Dict[str, Frame], str]:
    """All anchor x target feature dicts for one document."""
    from .cross_section import terms as terms_fn
    frames_list = parse_frames([u.text for u in units], terms_fn)
    frames = {u.uid: f for u, f in zip(units, frames_list)}
    sim = Similarity([u.text for u in units])
    disc = discriminating_modifiers(frames_list)
    ctx = PairContext(idf=idf, disc=disc, families=modifier_families(disc), sim=sim.pairwise(),
                      index={u.uid: i for i, u in enumerate(units)},
                      categories=sibling_categories(frames_list, [u.text for u in units]),
                      backref=resolve_backrefs(units, frames) if "backref" in ENABLED else {})
    pairs = {}
    for a in anchors:
        for t in targets:
            if t.uid == a.uid or t.parent_uid == a.uid or (a.frag_ids & t.frag_ids):
                continue
            if t.text == a.text:
                continue
            pairs[(a.uid, t.uid)] = raw_pair(a, t, frames[a.uid], frames[t.uid], ctx, None)
    add_competition(pairs)
    return pairs, frames, sim.kind


def explain_pair(anchor: str, target: str, *, anchor_section: str = "1", target_section: str = "1",
                 target_kind: str = "requirement", context: Sequence[str] = ()) -> Dict[str, float]:
    """Pair features for two sentences, for tests and debugging. `context` adds other
    sentences of the same section (they matter for back-references and sibling categories)."""
    from .cross_section import Unit, terms as terms_fn
    texts = [anchor, target, *context]
    kinds = ["requirement", target_kind] + ["requirement"] * len(context)
    secs = [anchor_section, target_section] + [target_section] * len(context)
    units = [Unit(uid=f"U{i}", doc=None, text=t, kind=k, section=s, section_title=None,
                  terms=terms_fn(t), core=terms_fn(t)) for i, (t, k, s) in enumerate(zip(texts, kinds, secs))]
    frames_list = parse_frames(texts, terms_fn)
    frames = {u.uid: f for u, f in zip(units, frames_list)}
    disc = discriminating_modifiers(frames_list)
    ctx = PairContext(idf={}, disc=disc, families=modifier_families(disc), sim=np.zeros((len(units), len(units))),
                      index={u.uid: i for i, u in enumerate(units)},
                      categories=sibling_categories(frames_list, texts),
                      backref=resolve_backrefs(units, frames) if "backref" in ENABLED else {})
    return raw_pair(units[0], units[1], frames["U0"], frames["U1"], ctx, None)
