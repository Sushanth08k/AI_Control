from __future__ import annotations

import re
from typing import Callable, Literal, Optional, Tuple

from .evidence import SpeechAct

QUOTED_REPLY_SPLIT_RE = re.compile(
    r"(?:^|\n)(?:On\s+.+?wrote:|-----Original Message-----|From:\s+.+?\n(?:Sent|Date):)",
    re.IGNORECASE,
)

NON_APPROVAL_RE = re.compile(
    r"\b(not\s+an\s+approval|acknowledg(?:e|ement)|receipt\s+confirmed|received\s+(?:your|the)|"
    r"will\s+review|under\s+review|do\s+not\s+treat\s+as\s+(?:active|approved)|pending\s+(?:review|approval)|"
    r"for\s+awareness\s+only)\b",
    re.IGNORECASE,
)

CONDITIONAL_RE = re.compile(
    r"\b(once\s+(?:the\s+)?|subject\s+to\b|provided\s+(?:that|we)\b|"
    r"if\s+(?:the\s+)?compensating|only\s+if\b|as\s+long\s+as\b|"
    r"on\s+condition\b|conditional(?:ly)?\s+(?:upon|on)\b|unless\b|"
    r"contingent\s+(?:upon|on)\b|happy\s+for\s+this\s+to\s+go\s+ahead\s+once)\b",
    re.IGNORECASE,
)

DENIAL_RE = re.compile(
    r"\b(rejected|denied|not\s+approved|declined|refused)\b",
    re.IGNORECASE,
)

REQUEST_RE = re.compile(
    r"\b(please\s+(?:approve|review|confirm)|requesting\s+(?:approval|exception)|seeking\s+approval)\b",
    re.IGNORECASE,
)

APPROVAL_RE = re.compile(
    r"\b(hereby\s+approv(?:e|ed)|formally\s+approv(?:e|ed)|approved,?\s+go\s+ahead|"
    r"exception\s+(?:is\s+)?approved|disposition\s+(?:is\s+)?approved|approval\s+granted|granted\s+exception)\b",
    re.IGNORECASE,
)


def strip_quoted_replies(text: str) -> str:
    """Keep only the primary (top) message, stripping quoted reply history."""
    boundary = next(
        (
            match.start()
            for match in QUOTED_REPLY_SPLIT_RE.finditer(text)
            if match.start() > 0 and text[:match.start()].strip()
        ),
        None,
    )
    top = text[:boundary] if boundary is not None else text
    lines = [ln for ln in top.splitlines() if not ln.lstrip().startswith(">")]
    return "\n".join(lines).strip()


class SpeechActClassifier:
    """Classifies text passages into SpeechAct (rules, nli, llm, or hybrid)."""

    def __init__(
        self,
        mode: Literal["rules", "nli", "llm", "hybrid"] = "rules",
        nli_fn: Optional[Callable[[str], Tuple[SpeechAct, float]]] = None,
        llm_fn: Optional[Callable[[str], Tuple[SpeechAct, float]]] = None,
    ) -> None:
        self.mode = mode
        self.nli_fn = nli_fn
        self.llm_fn = llm_fn

    def classify(self, text: str) -> Tuple[SpeechAct, float, str]:
        top_text = strip_quoted_replies(text)
        if not top_text:
            return SpeechAct.UNKNOWN, 0.0, "Empty message after stripping quoted replies."

        if self.mode == "nli" and self.nli_fn:
            act, conf = self.nli_fn(top_text)
            return act, conf, "NLI classifier prediction"

        if self.mode == "llm" and self.llm_fn:
            act, conf = self.llm_fn(top_text)
            return act, conf, "LLM classifier prediction"

        # Deterministic rules (also safety-checked in hybrid mode)
        rule_act, rule_conf, reason = self._classify_rules(top_text)
        if self.mode == "hybrid":
            # In hybrid mode, rules-based non-approval / conditional / denial guards NEVER get overridden to APPROVAL
            if rule_act in (SpeechAct.ACKNOWLEDGEMENT, SpeechAct.CONDITIONAL_CONSENT, SpeechAct.DENIAL):
                return rule_act, rule_conf, f"Hybrid safety guard: {reason}"
            if self.llm_fn:
                return self.llm_fn(top_text)[0], rule_conf, "Hybrid LLM + rule guard"
        return rule_act, rule_conf, reason

    @staticmethod
    def _classify_rules(text: str) -> Tuple[SpeechAct, float, str]:
        if DENIAL_RE.search(text):
            return SpeechAct.DENIAL, 0.95, "Explicit denial/rejection phrase detected."
        if NON_APPROVAL_RE.search(text):
            return SpeechAct.ACKNOWLEDGEMENT, 0.95, "Acknowledgement or non-approval caveat detected."
        if CONDITIONAL_RE.search(text):
            return SpeechAct.CONDITIONAL_CONSENT, 0.90, "Conditional consent ('once'/'subject to') is not unconditional approval."
        if REQUEST_RE.search(text) and not APPROVAL_RE.search(text):
            return SpeechAct.REQUEST, 0.90, "Approval request detected, not an approval."
        if APPROVAL_RE.search(text):
            return SpeechAct.APPROVAL, 0.92, "Explicit unconditional approval phrase detected."
        return SpeechAct.OBSERVATION, 0.70, "Descriptive statement without approval/acknowledgement speech act."
