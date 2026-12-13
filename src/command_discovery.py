"""Recognize policy commands before the declarative clause parser runs."""
import re

from .linguistics import VERB_CLASS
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


def command(text, block):
    """Return parser input and the basis of inference. Source text stays unchanged."""
    title = block.section_title or ""
    if BACKGROUND.match(title):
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
