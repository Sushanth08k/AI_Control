"""Match the requirements of two versions of one policy and report what changed.

Matching is deterministic: identical wording first, then the most similar remaining
pairs (wording and content words) above a threshold, one-to-one. A matched pair keeps
one stable ID across versions; the report lists each pair as unchanged or changed (with
the fields that differ), and the leftovers as added or removed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Dict, List, Optional, Sequence, Tuple

# Fields compared when a requirement is matched across versions, with display names.
DIFF_FIELDS: Tuple[Tuple[str, str], ...] = (
    ("modality", "Strength"),
    ("actor", "Who"),
    ("action", "Action"),
    ("object", "Object"),
    ("frequency", "Frequency"),
    ("deadline", "Deadline"),
    ("retention_period", "Retention period"),
    ("retention_start_point", "Retention starts"),
    ("condition", "Condition"),
    ("exception", "Exception"),
    ("approval_requirement", "Approval"),
    ("evidence_requirement", "Evidence"),
    ("method", "Method"),
)
MATCH_THRESHOLD = 0.55
_STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "for", "on", "by", "with", "be", "is", "are",
    "must", "shall", "should", "may", "not", "each", "every", "all", "any", "its", "their", "that",
    "this", "from", "at", "as", "it", "will",
}


@dataclass
class RequirementSnapshot:
    """The parts of a requirement that version comparison needs."""
    requirement_id: str
    text: str
    fields: Dict[str, str] = field(default_factory=dict)
    section: str = ""
    stable_id: Optional[str] = None

    @classmethod
    def from_requirement(cls, req) -> "RequirementSnapshot":
        fields = {}
        for name, _ in DIFF_FIELDS:
            value = getattr(req, name, None)
            value = getattr(value, "value", value)
            if value not in (None, "", [], {}):
                fields[name] = str(value)
        section = ""
        if req.source_fragments:
            ref = req.source_fragments[0]
            section = " ".join(x for x in (ref.section or "", ref.section_title or "") if x).strip()
        return cls(req.requirement_id, req.requirement_text, fields, section, getattr(req, "stable_id", None))


@dataclass
class FieldChange:
    field: str
    label: str
    old: Optional[str]
    new: Optional[str]


@dataclass
class RequirementChange:
    status: str  # unchanged | changed | added | removed
    stable_id: Optional[str]
    old: Optional[RequirementSnapshot] = None
    new: Optional[RequirementSnapshot] = None
    similarity: Optional[float] = None
    field_changes: List[FieldChange] = field(default_factory=list)


@dataclass
class VersionDiff:
    old_label: str
    new_label: str
    changes: List[RequirementChange]

    def count(self, status: str) -> int:
        return sum(1 for c in self.changes if c.status == status)

    @property
    def summary(self) -> Dict[str, int]:
        return {s: self.count(s) for s in ("added", "removed", "changed", "unchanged")}


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.casefold())).strip()


def _content_words(text: str) -> set:
    return {w for w in normalize(text).split() if w not in _STOP and len(w) > 1}


def similarity(a: str, b: str) -> float:
    """Half character-level wording, half shared content words."""
    na, nb = normalize(a), normalize(b)
    if na == nb:
        return 1.0
    wa, wb = _content_words(a), _content_words(b)
    jacc = len(wa & wb) / len(wa | wb) if wa | wb else 0.0
    return round(0.5 * SequenceMatcher(None, na, nb).ratio() + 0.5 * jacc, 4)


def match(old: Sequence[RequirementSnapshot], new: Sequence[RequirementSnapshot],
          threshold: float = MATCH_THRESHOLD) -> List[Tuple[int, int, float]]:
    """One-to-one (old_index, new_index, score) pairs: identical wording first, then best scores."""
    pairs: List[Tuple[int, int, float]] = []
    used_old, used_new = set(), set()
    by_text: Dict[str, List[int]] = {}
    for i, o in enumerate(old):
        by_text.setdefault(normalize(o.text), []).append(i)
    for j, n in enumerate(new):
        bucket = by_text.get(normalize(n.text))
        if bucket:
            i = bucket.pop(0)
            pairs.append((i, j, 1.0))
            used_old.add(i)
            used_new.add(j)
    scored = []
    for i, o in enumerate(old):
        if i in used_old:
            continue
        for j, n in enumerate(new):
            if j in used_new:
                continue
            s = similarity(o.text, n.text)
            if s >= threshold:
                # ties broken by position so the result does not depend on dict order
                scored.append((-s, abs(i - j), i, j, s))
    for _, _, i, j, s in sorted(scored):
        if i in used_old or j in used_new:
            continue
        pairs.append((i, j, s))
        used_old.add(i)
        used_new.add(j)
    return sorted(pairs, key=lambda p: p[1])


def word_diff(old: str, new: str) -> List[Tuple[str, str]]:
    """(kind, text) runs: kind is "same", "removed" or "added"; words keep their punctuation."""
    a, b = old.split(), new.split()
    out: List[Tuple[str, str]] = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            out.append(("same", " ".join(a[i1:i2])))
            continue
        if i2 > i1:
            out.append(("removed", " ".join(a[i1:i2])))
        if j2 > j1:
            out.append(("added", " ".join(b[j1:j2])))
    return out


def field_changes(old: RequirementSnapshot, new: RequirementSnapshot) -> List[FieldChange]:
    out = []
    for name, label in DIFF_FIELDS:
        a, b = old.fields.get(name), new.fields.get(name)
        if normalize(a or "") != normalize(b or ""):
            out.append(FieldChange(name, label, a, b))
    return out


def diff(old: Sequence[RequirementSnapshot], new: Sequence[RequirementSnapshot],
         old_label: str = "old", new_label: str = "new") -> VersionDiff:
    pairs = match(old, new)
    changes: List[RequirementChange] = []
    matched_old = {i for i, _, _ in pairs}
    matched_new = {j: (i, s) for i, j, s in pairs}
    for j, n in enumerate(new):
        if j in matched_new:
            i, s = matched_new[j]
            o = old[i]
            same_text = normalize(o.text) == normalize(n.text)
            fc = field_changes(o, n)
            status = "unchanged" if same_text and not fc else "changed"
            changes.append(RequirementChange(status, n.stable_id or o.stable_id, o, n, s, fc))
        else:
            changes.append(RequirementChange("added", n.stable_id, None, n))
    for i, o in enumerate(old):
        if i not in matched_old:
            changes.append(RequirementChange("removed", o.stable_id, o, None))
    return VersionDiff(old_label, new_label, changes)
