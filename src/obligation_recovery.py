"""Stage H.0: recover obligations that the sentence/table grammar left out or misread.

Runs on a finished ExtractionResult, before cross-section assembly:

1. Table rows with no introductory sentence. A table whose column headers name a
   required control, outcome, escalation, handling rule, approval authority or
   evidence states mandatory content even without "The following ... apply:".
   Its unresolved rows become requirements (modality unknown, flagged for review).
2. Roles and Responsibilities lines without bullets ("Security Operations Detects,
   triages ...") that ended up in unclassified statements become role duties.
3. Binding sentences without a modal verb ("An exception does not ... reset the
   remediation clock", "... is not sufficient evidence", "... overrides ...") become
   requirements. Their modality stays unknown (the project rule is never to invent a
   modal verb) unless the wording is an explicit prohibition ("cannot be", "is
   prohibited"), which becomes must_not.
4. Evidence-list items misread as commands ("Triage, containment ... records.")
   are moved back to unclassified statements, where the cross-section pass treats
   them as evidence items.

Every recovered or changed requirement is flagged for review with the reason.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional

from .models import (
    ConfidenceBreakdown,
    ControlRequirement,
    ExtractionResult,
    ModalityType,
    SourceFragmentRef,
    UnclassifiedStatement,
)

OBLIGATION_HEADER_RE = re.compile(
    r"requirement|control|handling|escalation|approv|authority|evidence|outcome|action|treatment|"
    r"minimum|frequency|target|deadline|timeline|response|retention", re.I)
ROLE_SECTION_RE = re.compile(r"\brole|responsib", re.I)
EVIDENCE_SECTION_RE = re.compile(r"evidence|record|monitor|lessons", re.I)
BACKGROUND_SECTION_RE = re.compile(r"^\s*(purpose|scope|introduction|background|definitions?)\b", re.I)
MODAL_RE = re.compile(r"\b(must|shall|should|may|required|requires|prohibited|cannot)\b", re.I)
EVIDENCE_NOUN_RE = re.compile(
    r"\b(records?|reports?|logs?|results?|evidence|assessments?|tracking|approvals?|notifications?|tickets?|inventory)\.?$", re.I)

REQUIRES_MAIN_RE = re.compile(r"^(?:[A-Z][\w\-']*)(?:[ \w\-,'/]{0,80}?)\s(?:requires?|is required to|are required to)\s+\w", re.I)
# Explicit prohibitions: the wording itself states must_not.
EXPLICIT_PROHIBITION = re.compile(
    r"\bcannot be\b|\bmay not be\b|\b(?:is|are) prohibited\b|\b(?:is|are) not (?:permitted|allowed)\b", re.I)
NEGATIVE_NONMODAL = re.compile(
    r"\b(?:does not|do not) (?:change|remove|reset|waive|replace|extend)\b|\b(?:is|are) not (?:sufficient|permitted|acceptable|allowed)\b"
    r"|\b(?:is|are) prohibited\b|\bcannot be\b|\bmay not be\b|\b(?:is|are) incomplete\b", re.I)
POSITIVE_NONMODAL = re.compile(
    r"\boverrides?\b|^(?:the bank|the organi[sz]ation|we)\s+(?:follows|maintains|retains|applies|requires)\b", re.I)


def _split_role_line(text: str):
    from .cross_section import _split_role_line as split
    return split(text)


class ObligationRecovery:
    def recover(self, result: ExtractionResult) -> ExtractionResult:
        num_by_title = {s.title.strip().casefold(): s.number for s in result.sections if s.number}
        tables = {t.table_id: t for t in result.tables}
        counter = [max([int(m.group(1)) for r in result.requirements
                        for m in [re.match(r"REQ-(\d+)$", r.requirement_id)] if m] or [0])]

        def new_id() -> str:
            counter[0] += 1
            return f"REQ-{counter[0]:03d}"

        recovered: List[ControlRequirement] = []

        # A table with the same headers in the same section that HAS a lead-in sentence shows the
        # author introduces binding tables explicitly; a sibling without one ("For illustration only:")
        # is then not treated as binding.
        led_tables = {sf.table_id for r in result.requirements for sf in r.source_fragments
                      if sf.table_id and sf.attribute and "lead" in sf.attribute}
        led_tables |= {r.source_fragments[0].table_id for r in result.requirements
                       if r.source_fragments and r.source_fragments[0].table_id and r.modality != ModalityType.UNKNOWN
                       and len(r.source_fragments) > 1}
        led_shapes = {(t.section_number, tuple(t.headers)) for tid, t in tables.items() if tid in led_tables}

        def eligible(table) -> bool:
            return (table is not None and table.table_id not in led_tables
                    and (table.section_number, tuple(table.headers)) not in led_shapes)

        # 1. Table rows without an introductory sentence.
        keep_unresolved = []
        for f in result.unresolved_fragments:
            table = tables.get(f.table_id) if f.table_id else None
            headers = (table.headers if table else None) or f.column_headers or []
            if not eligible(table) or not (f.section_number or f.section_title) or len(headers) < 2 or not any(OBLIGATION_HEADER_RE.search(h) for h in headers[1:]):
                keep_unresolved.append(f)
                continue
            cells = self._row_cells(f.text, headers)
            label = cells.get(headers[0]) or f.row_header or ""
            parts = [f"{h.lower()}: {v}" for h, v in cells.items() if h != headers[0] and v]
            if not label or not parts:
                keep_unresolved.append(f)
                continue
            text = f"For {headers[0].lower()} '{label}', the policy requires " + "; ".join(parts) + "."
            ref = SourceFragmentRef(
                fragment_id=f.fragment_id, text=f.text, page=f.page, section=f.section_number,
                section_title=f.section_title, section_hierarchy=f.section_hierarchy, document_id=f.document_id,
                document_name=f.document_name, block_id=f.block_id, table_id=f.table_id, row_index=f.row_index,
                extraction_method="table_row_recovery", attribute="action_and_scope")
            recovered.append(self._make(
                new_id(), text, f.text, ModalityType.UNKNOWN, ref, obj=label, scope=f"{headers[0]}: {label}",
                reason=(f"Table row recovered: table in section {f.section_number} has no introductory sentence, "
                        f"but its headers ({', '.join(headers)}) state required controls. Probably mandatory; "
                        f"modality left unknown because no modal verb is stated.")))
        result.unresolved_fragments = keep_unresolved
        recovered_ids = {r.source_fragments[0].fragment_id for r in recovered}
        result.validation_issues = [
            v for v in result.validation_issues
            if v.fragment_id not in recovered_ids and not any(f"'{fid}'" in v.message for fid in recovered_ids)]

        # 2-3. Unclassified statements: role duties and non-modal binding rules.
        keep_stmts = []
        for s in result.unclassified_statements:
            title = s.section_title or ""
            text = re.sub(r"\s+", " ", s.text).strip()
            sec = num_by_title.get(title.strip().casefold())
            ref = SourceFragmentRef(
                fragment_id=s.block_id, text=s.text, page=s.page, section=sec, section_title=title or None,
                section_hierarchy=[f"{sec}. {title}" if sec else title], document_id=s.document_id,
                document_name=s.document_name, block_id=s.block_id, extraction_method="statement_recovery",
                attribute="action_and_scope")
            if title and ROLE_SECTION_RE.search(title) and len(text.split()) >= 3:
                split = _split_role_line(text)
                role, duty = split if split else (None, text)
                rendered = f"{duty} Actor: {role}." if role else duty
                req = self._make(new_id(), rendered, text, ModalityType.MANDATORY, ref,
                                 reason="Role duty recovered from an unbulleted Roles and Responsibilities line.")
                req.actor = role
                recovered.append(req)
                continue
            # "Exceptions to this policy require a documented justification ..." states an
            # obligation with "require(s)" as its main verb; the clause grammar only reads
            # modal verbs, so such sentences were left unclassified.
            if (title and not BACKGROUND_SECTION_RE.search(title) and REQUIRES_MAIN_RE.match(text)
                    and not re.search(r"\b(must|shall|should)\b", text, re.I)):
                recovered.append(self._make(
                    new_id(), text, text, ModalityType.MANDATORY, ref,
                    reason="Obligation stated with 'require(s)' as the main verb; recovered from an unclassified statement."))
                continue
            if title and not BACKGROUND_SECTION_RE.search(title) and not MODAL_RE.search(text):
                if NEGATIVE_NONMODAL.search(text) or POSITIVE_NONMODAL.search(text):
                    explicit = bool(EXPLICIT_PROHIBITION.search(text))
                    modality = ModalityType.PROHIBITION if explicit else ModalityType.UNKNOWN
                    hint = "must_not" if NEGATIVE_NONMODAL.search(text) else "must"
                    recovered.append(self._make(
                        new_id(), text, text, modality, ref,
                        reason=("Explicit prohibition without 'must'." if explicit else
                                f"Binding rule without a modal verb (probably {hint}); modality left unknown.")))
                    continue
            keep_stmts.append(s)
        result.unclassified_statements = keep_stmts

        for r in result.requirements:
            if r.modality != ModalityType.UNKNOWN:
                continue
            text = r.original_requirement_text or r.requirement_text
            if EXPLICIT_PROHIBITION.search(text):
                r.modality = ModalityType.PROHIBITION
                self._flag(r, "Modality 'must_not' taken from an explicit prohibition ('cannot be', 'is prohibited').")

        # 4. Evidence-list items misread as commands.
        frag_by_id = {f.fragment_id: f for f in result.fragments}
        kept = []
        for r in result.requirements:
            sf = r.source_fragments[0] if r.source_fragments else None
            frag = frag_by_id.get(sf.fragment_id) if sf else None
            text = (frag.text if frag else (r.original_requirement_text or r.requirement_text)).strip()
            if (sf and frag and EVIDENCE_SECTION_RE.search(sf.section_title or "")
                    and getattr(frag.block_type, "value", frag.block_type) == "list_item"
                    and len(text.split()) <= 12 and not MODAL_RE.search(text) and EVIDENCE_NOUN_RE.search(text)
                    and any("imperative" in reason for reason in r.review_reasons)):
                result.unclassified_statements.append(UnclassifiedStatement(
                    document_id=sf.document_id, document_name=sf.document_name or "", block_id=sf.block_id or sf.fragment_id,
                    section_title=sf.section_title, page=sf.page, text=text))
                continue
            kept.append(r)
        result.requirements = kept + recovered

        md = result.metadata
        md.num_requirements = len(result.requirements)
        md.num_unresolved_fragments = len(result.unresolved_fragments)
        md.num_review_required = sum(1 for r in result.requirements if r.review_required)
        return result

    # ----------------------------------------------------------------------------------
    @staticmethod
    def _row_cells(text: str, headers: List[str]) -> Dict[str, str]:
        """'Severity: Critical; Initial escalation: Incident lead ...' -> {header: value}."""
        cells: Dict[str, str] = {}
        flat = re.sub(r"\s+", " ", text)
        positions = []
        for h in headers:
            m = re.search(re.escape(h) + r"\s*:", flat)
            if m:
                positions.append((m.start(), m.end(), h))
        positions.sort()
        for i, (st, en, h) in enumerate(positions):
            end = positions[i + 1][0] if i + 1 < len(positions) else len(flat)
            cells[h] = flat[en:end].strip(" ;")
        return cells

    @staticmethod
    def _flag(r: ControlRequirement, reason: str) -> None:
        r.review_required = True
        if reason not in r.review_reasons:
            r.review_reasons.append(reason)

    @staticmethod
    def _make(rid: str, text: str, original: str, modality: ModalityType, ref: SourceFragmentRef,
              obj: Optional[str] = None, scope: Optional[str] = None, reason: str = "") -> ControlRequirement:
        return ControlRequirement(
            requirement_id=rid, requirement_text=text, original_requirement_text=original,
            normalized_requirement_text=text, modality=modality, object=obj, scope=scope,
            confidence=0.6, confidence_breakdown=ConfidenceBreakdown(overall=0.6),
            review_required=True, review_reasons=[reason], source_fragments=[ref],
            attribute_provenance={"action": [ref.model_copy(update={"attribute": "action"})]},
            document_ids=[ref.document_id] if ref.document_id else [],
            document_names=[ref.document_name] if ref.document_name else [],
            section_hierarchy=ref.section_hierarchy)
