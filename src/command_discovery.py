"""Recognize policy commands before the declarative clause parser runs."""
import re

from .linguistics import MODAL_RE, VERB_CLASS, verb_lemma
from .models import BlockType


COMMANDS = set(VERB_CLASS) | set("""
activate analyze analyse back classify collect communicate conduct configure create
determine disable distinguish distribute enable encrypt enforce generate implement
include inspect install investigate limit notify perform plan prioritize provision prohibit
reassess recertify reconcile recover refer refresh remove reset run separate set
support synchronize take test train update use validate verify
""".split())
BACKGROUND = re.compile(
    r"^(?:purpose|scope|definitions?|overview|background|examples?|glossary|"
    r"objectives?|references?|observations?|audit findings|test results)\b", re.I)
CONTEXT = re.compile(r"\b(?:controls?|requirements?|obligations?|procedures?|duties|"
                     r"responsibilities|instructions|standards?|guidance|recommendations?)\b", re.I)
ROLE_DUTY = re.compile(
    r"(?P<role>(?:the )?(?:[\w/&-]+ ){0,6}(?:owners?|teams?|officers?|functions?|managers?|"
    r"administrators?|analysts?|supervisors?|departments?|staff|employees?|editors?|"
    r"technicians?|coordinators?|operators?|directors?|inspectors?|leads?|specialists?)) "
    r"(?P<duty>(?:maintain|implement|execute|provide|review|approve|monitor|manage|verify|ensure|"
    r"record|inspect|validate|confirm|coordinate|report|assign|perform|prepare|check|"
    r"collect|publish(?:es)?|schedule|document|track|retain|submit|issue)s? .+)", re.I)


def role_duty(text, title):
    if re.search(r"\b(?:roles|responsibilities|duties)\b", title or "", re.I):
        return ROLE_DUTY.fullmatch(text)
    return None


PRESENT_DUTY = re.compile(
    r"(?P<actor>(?:the |each |all )?(?:[\w/&-]+ ){0,4}(?:organi[sz]ation|company|bank|"
    r"staff|personnel|employees?|owners?|operators?|officers?|managers?|teams?|administrators?|"
    r"analysts?|reviewers?|coordinators?|auditors?|supervisors?|custodians?|directors?|"
    r"departments?|technicians?|contractors?|vendors?|providers?|committee|inspectors?)) "
    r"(?P<neg>does not |do not |never )?(?P<verb>[a-z-]+) (?P<rest>.+)", re.I)


def implicit_duty(text, block):
    """Recover indicative duties. A bare assertion alone cannot establish force."""
    title = block.section_title or ""
    if (BACKGROUND.match(title) or MODAL_RE.search(text) or role_duty(text, title)
            or re.search(r"\b(?:results?|findings|history|examples?|observations?|summary|overview)\b", title, re.I)
            or re.search(r"\b(?:currently|previously|historically|typically|usually|yesterday)\b", text, re.I)
            or text.endswith(("?", ":"))):
        return None
    advisory = re.search(r"\b(?:guidance|recommendations?|best practices?)\b", title, re.I)
    modal = "should" if advisory else "must"
    normative = bool(CONTEXT.search(title) or advisory)
    actor = PRESENT_DUTY.fullmatch(text)
    if actor:
        verb = actor["verb"].lower()
        lemma = verb_lemma(verb)
        if (lemma not in COMMANDS or verb not in {lemma, lemma + "s", lemma + "es", lemma[:-1] + "ies"}
                or lemma in {"have", "be", "access", "occur", "remain"}):
            return None
        if not normative and (lemma != "ensure" or actor["neg"]):
            return None
        if actor["neg"]:
            if advisory:
                return None
            modal += " not"
        return f"{actor['actor']} {modal} {lemma} {actor['rest']}", modal if normative else "unknown"
    passive = re.fullmatch(r"(.+?) (?:is|are) ([a-z-]+(?:ed|en))(\b.*)", text, re.I)
    if normative and passive and verb_lemma(passive[2]) in VERB_CLASS:
        return f"{passive[1]} {modal} be {passive[2]}{passive[3]}", modal
    return None


def command(text, block):
    """Return parser input and the basis of inference. Source text stays unchanged."""
    title = block.section_title or ""
    if BACKGROUND.match(title) or role_duty(text, title):
        return None
    if re.search(r"\b(?:evidence|artifacts?|supporting documents?)\b", title, re.I) and re.fullmatch(
            r"\w+ (?:logs?|forms?|reports?|records?|certificates?|results?|receipts?)\.?", text, re.I):
        return None
    listed = block.block_type == BlockType.LIST_ITEM
    if not CONTEXT.search(title) and not (listed and title):
        return None
    match = re.fullmatch(
        r"((?:where|when|if|unless) [^,]+, )?(do not |never )?([a-z-]+),? (.+)", text, re.I)
    if not match or match[3].lower() not in COMMANDS:
        return None
    rest = match[4]
    if re.search(r"\b(?:must|shall|should|may|can|will|would)\b", text, re.I):
        return None
    if match[3].lower() in {"be", "have", "occur", "remain", "exist", "access"}:
        return None
    if re.match(r"(?:cycle|date|id|frequency|type|name|number|status|version)\s*:", rest, re.I):
        return None
    if re.search(r"^(?:[\w-]+ ){0,3}(?:is|are|was|were|has|have|includes?|means?|requires?|applies)\b", rest, re.I):
        return None
    if text.endswith((':', '?')) or not re.search(r"[a-z]", rest, re.I):
        return None
    advisory = re.search(r"\b(?:guidance|recommendations?|best practices?)\b", title, re.I)
    modal = "should" if advisory else "must"
    if match[2]:
        if advisory:  # Do not silently strengthen an advisory prohibition.
            return None
        modal += " not"
    body = text[match.start(3):]
    return f"{match[1] or ''}{modal} {body[0].lower()}{body[1:]}", modal


def semantic_score(provider, text, title):
    """Rank omitted statements for review only. Cosine is not a probability."""
    if provider is None or BACKGROUND.match(title or ""):
        return None
    return max(provider.similarity(text, example) for example in (
        "Implement required safeguards and verify compliance with controls.",
        "Review records and report exceptions within the required timeframe.",
        "Protect sensitive information and restrict unauthorized access.",
    ))
