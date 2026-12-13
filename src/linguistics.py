"""Deterministic, dependency-free linguistic helpers used by the clause parser and associator.

Nothing in here calls an LLM or needs a statistical model.  Everything is rule/lexicon based so the
behaviour is reproducible and auditable (every extracted value can be traced back to a pattern).
"""
from __future__ import annotations

import re
from typing import Iterable, List, Optional, Set

# --------------------------------------------------------------------------------------
# Numbers, units
# --------------------------------------------------------------------------------------
NUMBER_WORDS = (
    "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
    "seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|a|an"
)
NUM = rf"(?:\d+(?:[.,]\d+)?|(?:{NUMBER_WORDS})(?:[-\s](?:one|two|three|four|five|six|seven|eight|nine))?)"
UNIT = (
    r"(?:(?:business|calendar|working|consecutive)\s+)?"
    r"(?:seconds?|minutes?|hours?|days?|weeks?|fortnights?|months?|quarters?|years?)"
)
DURATION = rf"{NUM}[-\s]+{UNIT}"

# --------------------------------------------------------------------------------------
# Modal / deontic expressions  ->  modality
# --------------------------------------------------------------------------------------
# Ordered: first match wins at a given start position (longest/most specific first).
MODAL_PATTERNS = [
    (r"cannot(?=\s+(?:approve|authorize|authorise|review|execute|delete|access|release|modify|submit|process|grant|perform|export|share)\b)", "must_not"),
    (r"(?:must|shall|should|may|can|will)\s+not", "must_not"),
    (r"(?:is|are)\s+(?:strictly\s+)?(?:prohibited|forbidden)(?:\s+from)?", "must_not"),
    (r"(?:is|are)\s+not\s+(?:permitted|allowed)(?:\s+to)?", "must_not"),
    (r"(?:is|are)\s+(?:not\s+)?(?:to\s+be)", "must"),
    (r"(?:is|are)\s+(?:strictly\s+)?(?:required|obliged|obligated|mandated)\s+to", "must"),
    (r"(?:is|are)\s+(?:also\s+)?(?:responsible|accountable)\s+for", "must"),
    (r"(?:is|are)\s+expected\s+to", "should"),
    (r"(?:is|are)\s+(?:permitted|allowed|authori[sz]ed|entitled)\s+to", "may"),
    (r"(?:has|have)\s+to", "must"),
    (r"(?:needs?|need)\s+to", "must"),
    (r"must", "must"),
    (r"shall", "must"),
    (r"should", "should"),
    (r"(?:is|are)\s+recommended\s+to", "should"),
    (r"may", "may"),
    (r"will", "must"),
]
MODAL_RE = re.compile(
    r"\b(?P<modal>" + "|".join(f"(?:{p})" for p, _ in MODAL_PATTERNS) + r")\b", re.IGNORECASE
)


def classify_modal(modal_text: str) -> str:
    t = re.sub(r"\s+", " ", modal_text.strip().lower())
    if t == "cannot":
        return "must_not"
    for pat, label in MODAL_PATTERNS:
        if re.fullmatch(pat, t):
            return label
    return "must"


# Verbs after which a bare "will" is not a prediction but a commitment ("will review ...").
# Passive/pre-modal participles that signal obligation without a modal verb ("are prohibited").
PROHIBITION_PARTICIPLES = {"prohibited", "forbidden", "banned", "disallowed", "restricted"}

# --------------------------------------------------------------------------------------
# Verb lexicon
# --------------------------------------------------------------------------------------
# Control-domain verb lemmas, grouped by the *semantic class* of the obligation they express.
VERB_CLASS = {
    # retention / disposal of records
    "disconnect": "activity", "alter": "activity", "route": "activity", "mark": "activity",
    "represent": "activity", "permit": "approval", "re-approve": "approval", "exceed": "activity",
    "handle": "activity", "mitigate": "activity", "challenge": "activity", "track": "activity", "sponsor": "activity",
    "occur": "activity", "anonymize": "activity", "anonymise": "activity",
    "address": "activity", "forward": "activity", "engage": "activity", "triage": "activity",
    "retire": "activity", "embed": "activity", "proceed": "activity", "write": "activity",
    "copy": "activity", "coordinate": "activity", "rotate": "activity", "rescan": "activity",
    "define": "activity", "revoke": "activity", "prevent": "activity",
    "retain": "retention", "keep": "retention", "preserve": "retention", "archive": "retention",
    "store": "retention", "maintain": "retention", "delete": "disposal", "destroy": "disposal",
    "dispose": "disposal", "purge": "disposal", "erase": "disposal", "wipe": "disposal",
    # evidence / documentation
    "document": "evidence", "record": "evidence", "log": "evidence", "report": "evidence",
    "register": "evidence", "capture": "evidence", "evidence": "evidence", "track": "evidence",
    "minute": "evidence", "timestamp": "evidence", "attest": "evidence", "sign": "evidence",
    # approval / authorisation
    "approve": "approval", "authorize": "approval", "authorise": "approval", "endorse": "approval",
    "ratify": "approval", "sanction": "approval", "countersign": "approval", "certify": "approval",
    # notification / escalation
    "escalate": "notification", "notify": "notification", "inform": "notification",
    "alert": "notification", "communicate": "notification", "report to": "notification",
    # access-lifecycle
    "grant": "access", "revoke": "access", "provision": "access", "deprovision": "access",
    "disable": "access", "remove": "access", "suspend": "access", "terminate": "access",
    "restrict": "access", "limit": "access", "share": "access", "issue": "access",
    # review / assurance activities
    "review": "activity", "verify": "activity", "validate": "activity", "test": "activity",
    "monitor": "activity", "audit": "activity", "assess": "activity", "inspect": "activity",
    "check": "activity", "reconcile": "activity", "scan": "activity", "evaluate": "activity",
    "investigate": "activity", "analyse": "activity", "analyze": "activity", "examine": "activity",
    # operational activities
    "apply": "activity", "perform": "activity", "conduct": "activity", "execute": "activity",
    "implement": "activity", "configure": "activity", "enable": "activity", "install": "activity",
    "patch": "activity", "update": "activity", "upgrade": "activity", "back up": "activity",
    "backup": "activity", "encrypt": "activity", "collect": "activity", "segregate": "activity",
    "classify": "activity", "complete": "activity", "resolve": "activity", "remediate": "activity",
    "ensure": "wrapper", "undergo": "activity", "obtain": "activity", "request": "request",
    "submit": "request", "raise": "request", "use": "activity", "protect": "activity",
    "secure": "activity", "deploy": "activity", "assign": "activity", "define": "activity",
    "establish": "activity", "operate": "activity", "provide": "activity", "manage": "activity",
    "centralize": "activity", "centralise": "activity", "rotate": "activity", "change": "activity",
    "authenticate": "activity", "identify": "activity", "detect": "activity", "prevent": "activity",
    "respond": "activity", "restore": "activity", "recover": "activity", "train": "activity",
    "comply": "activity", "adhere": "activity", "follow": "activity", "treat": "activity",
    "mask": "activity", "segment": "activity", "separate": "activity", "sanitize": "activity",
    "sanitise": "activity", "replace": "activity", "decommission": "activity", "close": "activity",
    "open": "activity", "create": "activity", "generate": "activity", "send": "activity",
    "accept": "activity", "confirm": "activity", "sign off": "approval", "release": "activity",
    "satisfy": "activity", "export": "activity", "transfer": "activity", "transmit": "activity", "disclose": "activity", "access": "activity",
    "have": "activity", "enforce": "activity", "return": "activity", "run": "activity",
    "extend": "activity", "categorize": "activity", "categorise": "activity", "bypass": "activity",
    "become": "activity", "remain": "activity", "govern": "activity",
    "include": "activity", "calculate": "activity", "consider": "activity", "exclude": "activity",
    "initiate": "activity", "prepare": "activity", "reassess": "activity", "require": "activity",
}

# irregular / frequent inflected forms -> lemma
IRREGULAR_LEMMA = {
    "inventoried": "inventory", "minimized": "minimize", "prioritized": "prioritize",
    "exercised": "exercise", "enrolled": "enroll", "processed": "process",
    "authenticated": "authenticate", "dispositioned": "disposition", "controlled": "control",
    "anonymized": "anonymize", "anonymised": "anonymise", "risk-assessed": "assess",
    "kept": "keep", "held": "hold", "made": "make", "given": "give", "sent": "send", "taken": "take",
    "written": "write", "done": "do", "run": "run", "began": "begin", "begun": "begin",
    "lost": "lose", "set": "set", "put": "put", "left": "leave", "shown": "show", "seen": "see",
    "backed": "back up", "undergone": "undergo", "undergoing": "undergo", "undergoes": "undergo",
    "logged": "log", "logging": "log", "granted": "grant", "applied": "apply", "applies": "apply",
    "verified": "verify", "notified": "notify", "classified": "classify", "identified": "identify",
    "retained": "retain", "retaining": "retain", "retains": "retain",
    "approved": "approve", "approving": "approve", "approves": "approve",
    "reviewed": "review", "reviewing": "review", "reviews": "review",
    "revoked": "revoke", "revoking": "revoke", "revokes": "revoke",
    "performed": "perform", "performing": "perform",
    "escalated": "escalate", "escalating": "escalate",
    "centrally": "centralize", "encrypted": "encrypt",
    "stored": "store", "storing": "store", "deleted": "delete", "deleting": "delete",
    "disposed": "dispose", "purged": "purge", "erased": "erase",
    "created": "create", "removed": "remove", "provisioned": "provision",
    "documented": "document", "recorded": "record", "recording": "record",
    "reported": "report", "reporting": "report", "tested": "test", "testing": "test",
    "monitored": "monitor", "monitoring": "monitor", "scanned": "scan", "scanning": "scan",
    "completed": "complete", "restored": "restore", "restoring": "restore",
    "disabled": "disable", "ensured": "ensure", "ensuring": "ensure", "ensures": "ensure",
}

# nominalisation -> verb lemma (so "approval" and "approved", "retention" and "retained" match)
NOMINAL_TO_VERB = {
    "approval": "approve", "approvals": "approve", "authorization": "authorize", "authorisation": "authorize",
    "authorizations": "authorize", "retention": "retain", "revocation": "revoke", "deletion": "delete",
    "review": "review", "reviews": "review", "reviewer": "review", "reviewers": "review",
    "escalation": "escalate", "notification": "notify", "notifications": "notify",
    "termination": "terminate", "verification": "verify", "validation": "validate",
    "monitoring": "monitor", "encryption": "encrypt", "backup": "back up", "backups": "back up",
    "logging": "log", "logs": "log", "log": "log", "testing": "test", "tests": "test", "test": "test",
    "disposal": "dispose", "removal": "remove", "creation": "create", "provisioning": "provision",
    "recording": "record", "records": "record", "record": "record", "assessment": "assess",
    "assessments": "assess", "audit": "audit", "audits": "audit", "reconciliation": "reconcile",
    "reconciliations": "reconcile", "patching": "patch", "patches": "patch", "patch": "patch",
    "governance": "govern",
    "inspection": "inspect", "investigation": "investigate", "remediation": "remediate",
    "certification": "certify", "attestation": "attest", "restoration": "restore", "restore": "restore",
    "exception": "except", "exceptions": "except", "request": "request", "requests": "request",
    "evidence": "evidence", "documentation": "document", "report": "report", "reports": "report",
    "classification": "classify", "grant": "grant", "access": "access",
}

# Nouns that name a *by-product* of an activity (records, results, evidence, outcome ...).
DERIVED_NOUNS = {
    "result", "results", "outcome", "outcomes", "record", "records", "evidence", "log", "logs",
    "report", "reports", "output", "outputs", "documentation", "minutes", "finding", "findings",
    "artifact", "artifacts", "artefact", "artefacts", "trail", "trails", "approval", "approvals",
    "decision", "decisions", "proof", "copy", "copies",
}

# --------------------------------------------------------------------------------------
# Role / actor detection
# --------------------------------------------------------------------------------------
ROLE_HEAD_NOUNS = {
    "team", "teams", "officer", "officers", "manager", "managers", "owner", "owners", "administrator",
    "administrators", "admin", "admins", "committee", "committees", "board", "department", "departments",
    "function", "functions", "group", "groups", "lead", "leads", "head", "director", "directors",
    "auditor", "auditors", "analyst", "analysts", "engineer", "engineers", "custodian", "custodians",
    "approver", "approvers", "reviewer", "reviewers", "supervisor", "supervisors", "controller",
    "sponsor", "steward", "stewards", "authority", "unit", "office", "personnel", "staff", "employee",
    "employees", "contractor", "contractors", "vendor", "vendors", "user", "users", "developer",
    "developers", "operator", "operators", "executive", "executives", "management", "council", "panel",
    "specialist", "specialists", "coordinator", "architect", "provider", "providers", "supplier",
    "suppliers", "individual", "individuals", "holder", "holders", "assessor", "assessors", "dba",
    "bank", "company", "organisation", "organization", "firm", "institution", "regulator",
    "requester", "requestor", "requesters", "line", "resource", "resources", "party", "parties",
    "workforce", "customers", "customer", "client", "clients", "third", "tester", "testers",
}
# organisation-level nouns that are only actors when they stand alone as the subject
ORG_NOUNS = {"bank", "company", "organisation", "organization", "firm", "institution", "management"}

ROLE_ACRONYM_RE = re.compile(r"\b[A-Z]{2,6}s?\b")
DETERMINERS = {"the", "a", "an", "each", "every", "all", "any", "some", "these", "those", "this", "that", "such", "both", "their", "its", "our", "your"}

PRONOUNS = {"it", "they", "them", "this", "that", "these", "those", "which", "who", "he", "she", "such"}


def strip_determiner(np: str) -> str:
    words = np.strip().split()
    while words and words[0].lower() in DETERMINERS:
        words = words[1:]
    return " ".join(words)


def head_noun(np: str) -> str:
    """Last token of the first base noun phrase (before of/for/in/under/with/on/to/by/at/from)."""
    s = re.split(r"\b(?:of|for|in|under|with|on|to|by|at|from|within|during|that|which|who|classified|rated)\b", np.strip(), maxsplit=1, flags=re.I)[0]
    toks = re.findall(r"[A-Za-z][A-Za-z\-]*", s)
    return toks[-1] if toks else ""


def looks_like_role(np: str, known_roles: Optional[Iterable[str]] = None) -> bool:
    """True when the noun phrase plausibly names a person / team / function (an *agent*)."""
    s = strip_determiner(np).strip()
    if not s:
        return False
    low = s.lower()
    if known_roles:
        kr = {r.lower() for r in known_roles}
        if low in kr:
            return True
    # head noun is a role noun:  "IT Security Team", "System Owner", "line managers"
    head = head_noun(s).lower()
    if head in ROLE_HEAD_NOUNS:
        return True
    # all-caps acronym used as a subject: CISO, CIO, DBA, SOC
    if ROLE_ACRONYM_RE.fullmatch(s) and s.upper() == s and len(s) <= 6:
        return True
    toks = s.split()
    # "SOC Team", "Risk Committee" are covered by head noun; "the CISO's office" etc. as well.
    if toks and toks[0].isupper() and len(toks[0]) >= 2 and len(toks) <= 3 and toks[-1].lower() in ROLE_HEAD_NOUNS:
        return True
    return False


# --------------------------------------------------------------------------------------
# Lemmatisation / stemming
# --------------------------------------------------------------------------------------
_CONS = "bcdfghjklmnpqrstvwxyz"


def _candidate_bases(w: str) -> List[str]:
    out: List[str] = []
    if w.endswith("ies") and len(w) > 4:
        out.append(w[:-3] + "y")
    if w.endswith("ied") and len(w) > 4:
        out.append(w[:-3] + "y")
    for suf in ("ing", "ed", "es", "s", "d"):
        if w.endswith(suf) and len(w) > len(suf) + 2:
            base = w[: -len(suf)]
            out.append(base)
            out.append(base + "e")
            if len(base) > 2 and base[-1] == base[-2] and base[-1] in _CONS:
                out.append(base[:-1])
    out.append(w)
    return out


def verb_lemma(word: str) -> str:
    """Map an inflected control verb to its lemma; falls back to a conservative suffix strip."""
    w = word.lower().strip()
    if w in IRREGULAR_LEMMA:
        return IRREGULAR_LEMMA[w]
    for base in _candidate_bases(w):
        if base in VERB_CLASS:
            return base
    for base in _candidate_bases(w):
        if base in NOMINAL_TO_VERB and base == w:
            return NOMINAL_TO_VERB[base]
    # conservative fallback
    for suf in ("ing", "ed"):
        if w.endswith(suf) and len(w) > len(suf) + 2:
            base = w[: -len(suf)]
            if len(base) > 2 and base[-1] == base[-2] and base[-1] in _CONS:
                base = base[:-1]
            return base
    return w


def is_known_verb(word: str) -> bool:
    return verb_lemma(word) in VERB_CLASS


def verb_class(lemma: str) -> str:
    return VERB_CLASS.get(lemma, "activity")


def concept_stem(word: str) -> str:
    """Stem used to compare nouns and verbs of the *same concept* (review/reviews/reviewed; approval/approve)."""
    w = word.lower().strip("-_ ")
    if not w:
        return w
    if w in NOMINAL_TO_VERB:
        w = NOMINAL_TO_VERB[w]
    elif w in IRREGULAR_LEMMA:
        w = IRREGULAR_LEMMA[w]
    else:
        lem = verb_lemma(w)
        if lem in VERB_CLASS:
            w = lem
        elif w.endswith("ies") and len(w) > 4:
            w = w[:-3] + "y"
        elif w.endswith("s") and not w.endswith("ss") and len(w) > 3:
            w = w[:-1]
    if w.endswith("e") and len(w) > 3:
        w = w[:-1]
    return w


STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "for", "on", "with", "by", "must", "shall",
    "should", "may", "not", "be", "is", "are", "was", "were", "these", "this", "that", "such", "from",
    "as", "at", "it", "its", "their", "they", "have", "has", "each", "every", "all", "any", "per",
    "under", "within", "which", "who", "than", "also", "only", "other", "same", "using", "into",
}


def content_stems(text: str, drop: Optional[Set[str]] = None) -> Set[str]:
    toks = re.findall(r"[A-Za-z][A-Za-z\-]{2,}", text.lower())
    out: Set[str] = set()
    for t in toks:
        if t in STOP or (drop and t in drop):
            continue
        out.add(concept_stem(t))
    return out


# --------------------------------------------------------------------------------------
# Misc normalisers
# --------------------------------------------------------------------------------------
def clean_phrase(s: Optional[str]) -> Optional[str]:
    if s is None:
        return None
    s = re.sub(r"\s+", " ", s).strip(" \t,;:-–—")
    s = s.rstrip(".")
    return s or None


def sentence_case_join(parts: List[str]) -> str:
    return " ".join(p for p in parts if p)


def parse_duration_text(s: str) -> Optional[str]:
    m = re.search(DURATION, s, flags=re.I)
    return m.group(0) if m else None


def split_sentences(text: str) -> List[str]:
    """Rule-based sentence segmentation tuned for policy text.

    * does not split on clause numbers (``5.1.2``), abbreviations (``e.g.``, ``i.e.``, ``etc.``, ``No.``),
      decimals, or ``Section 3.`` style references
    * *does* start a new sentence at an inline clause number (``... retained. 3.2 The outcome ...``)
    """
    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return []
    protected = text
    abbrevs = ["e.g.", "i.e.", "etc.", "vs.", "No.", "no.", "Fig.", "approx.", "Inc.", "Ltd.", "Dr.", "St.", "cf."]
    for i, a in enumerate(abbrevs):
        protected = protected.replace(a, a.replace(".", f"§{i}§"))
    # protect dotted numbers
    protected = re.sub(r"(\d)\.(\d)", r"\1§D§\2", protected)
    # break before an inline clause number that follows sentence-ending punctuation
    protected = re.sub(r"([.!?;])\s+(?=\d+§D§\d+(?:§D§\d+)*\s+[A-Z\"“(])", r"\1\n", protected)
    protected = re.sub(r"([.!?])\s+(?=[A-Z\"“(\[]|\d+§D§)", r"\1\n", protected)
    parts = [p.strip() for p in protected.split("\n") if p.strip()]
    out: List[str] = []
    for p in parts:
        p = p.replace("§D§", ".")
        for i, a in enumerate(abbrevs):
            p = p.replace(a.replace(".", f"§{i}§"), a)
        out.append(p)
    return out
