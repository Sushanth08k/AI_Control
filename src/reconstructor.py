from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .associator import AssociationCandidate, CrossContextAssociator
from .context_graph import ContextGraphBuilder
from .dependency_graph import RequirementDependencyBuilder
from .graph_evaluation import GraphQualityEvaluator
from .models import (
    AttributeContradiction,
    BlockType,
    CompletenessReport,
    ConfidenceBreakdown,
    ControlRequirement,
    ExtractedTable,
    ExtractionMetadata,
    ExtractionResult,
    ExtractionStatus,
    ModalityType,
    ParsedDocument,
    PolicyDocumentMetadata,
    RequirementFragment,
    SourceFragmentRef,
    TerminologyMapping,
)
from .validator import RequirementValidator

SINGLE_ATTR_KEYS = (
    "source_identifier",
    "actor",
    "object",
    "scope",
    "frequency",
    "time_period",
    "retention_period",
    "retention_start_point",
    "condition",
    "deadline",
    "exception",
    "approval_requirement",
    "evidence_requirement",
    "method",
    "dependency",
    "purpose",
)


class RequirementReconstructor:
    fragment_to_requirement: Dict[str, str] = {}

    """Stage E: Anchor-based, constraint-aware, provenance-preserving requirement reconstruction."""

    _REFERENTIAL_DEADLINE_RE = re.compile(
        r"^(?:(?:within|by|before|no\s+later\s+than)\s+)?(?:the\s+)?(?:stated|established|required|applicable)?\s*deadline\b",
        re.IGNORECASE,
    )

    def reconstruct(
        self,
        fragments: List[RequirementFragment],
        associations: Dict[str, List[AssociationCandidate]],
        document_name: str = "",
        doc_name_map: Optional[Dict[str, str]] = None,
        promoted_anchors: Optional[List[RequirementFragment]] = None,
        consolidated_anchor_ids: Optional[Set[str]] = None,
    ) -> List[ControlRequirement]:
        frag_map = {f.fragment_id: f for f in fragments}
        pos = {f.fragment_id: i for i, f in enumerate(fragments)}
        consolidated_ids = consolidated_anchor_ids or set()
        anchors = [f for f in fragments if f.is_anchor and f.fragment_id not in consolidated_ids]
        seen = {a.fragment_id for a in anchors}
        for pa in promoted_anchors or []:
            if pa.fragment_id not in seen:
                anchors.append(pa)
                seen.add(pa.fragment_id)
        anchors.sort(key=lambda f: pos.get(f.fragment_id, 0))
        req_ids = {a.fragment_id: f"REQ-{i:03d}" for i, a in enumerate(anchors, start=1)}
        doc_name_map = doc_name_map or {}
        requirements: List[ControlRequirement] = []

        for anchor in anchors:
            req_id = req_ids[anchor.fragment_id]
            try:
                modality = ModalityType(anchor.attributes.get("modality", "must"))
            except ValueError:
                modality = ModalityType.MANDATORY

            action = anchor.attributes.get("action")
            if not action and anchor.fragment_kind != "table_row":
                action = anchor.text
            attrs: Dict[str, Optional[str]] = {"action": action}
            for k in SINGLE_ATTR_KEYS:
                attrs[k] = anchor.attributes.get(k)
            conditions_list = [attrs["condition"]] if attrs.get("condition") else []
            exceptions_list = [attrs["exception"]] if attrs.get("exception") else []
            anchor_doc_name = anchor.document_name or doc_name_map.get(anchor.document_id or "", document_name) or None
            source_refs: List[SourceFragmentRef] = [self._make_source_ref(anchor, anchor_doc_name, anchor.primary_attribute.value)]
            provenance: Dict[str, List[SourceFragmentRef]] = {}
            for k, val in attrs.items():
                if val:
                    self._add_attribute_provenance(provenance, k, anchor, anchor_doc_name)
            term_mappings: List[TerminologyMapping] = list(anchor.terminology_mappings)
            seen_terms = {(m.original_term.lower(), m.taxonomy_concept_id) for m in term_mappings}
            doc_ids = [anchor.document_id] if anchor.document_id else []
            doc_names = [anchor_doc_name] if anchor_doc_name else []
            sec_hierarchy = list(anchor.section_hierarchy)
            explanation: List[str] = []
            review_reasons: List[str] = list(anchor.review_reasons)
            contradictions: List[AttributeContradiction] = []
            scores: List[float] = [anchor.obligation_strength if anchor.obligation_strength else (0.0 if anchor.fragment_kind == "table_row" else 0.85)]
            definitions: Dict[str, str] = {}
            evidence_items: List[str] = []
            cell_sources: List[RequirementFragment] = [anchor]
            table_instance_donor: Optional[RequirementFragment] = None

            for cand in associations.get(anchor.fragment_id, []):
                supp = frag_map.get(cand.fragment_id)
                if not supp:
                    continue
                scores.append(cand.score)
                supp_doc_name = supp.document_name or doc_name_map.get(supp.document_id or "", document_name) or None
                source_refs.append(self._make_source_ref(supp, supp_doc_name, supp.primary_attribute.value))
                if supp.document_id and supp.document_id not in doc_ids:
                    doc_ids.append(supp.document_id)
                if supp_doc_name and supp_doc_name not in doc_names:
                    doc_names.append(supp_doc_name)
                for sh in supp.section_hierarchy:
                    if sh not in sec_hierarchy:
                        sec_hierarchy.append(sh)
                for tm in supp.terminology_mappings:
                    key_tm = (tm.original_term.lower(), tm.taxonomy_concept_id)
                    if key_tm not in seen_terms:
                        term_mappings.append(tm)
                        seen_terms.add(key_tm)
                explanation.append(
                    f"Fragment {supp.fragment_id} ({cand.relationship_type.value}, section {supp.section_number or supp.section_id or 'N/A'}) "
                    f"associated via {', '.join(cand.reasons)}."
                )
                review_reasons.extend(cand.contradictory_signals)
                if supp.fragment_kind == "table_row" and supp.fragment_id != anchor.fragment_id:
                    cell_sources.append(supp)

                # ---- context donors: the anchor inherits attributes --------------------------------
                if "table_instance" in cand.flags:
                    table_instance_donor = supp
                    if modality == ModalityType.UNKNOWN and supp.attributes.get("modality") in ("must", "should", "may", "must_not"):
                        modality = ModalityType(supp.attributes["modality"])
                    if not attrs["actor"] and supp.attributes.get("actor"):
                        attrs["actor"] = supp.attributes["actor"]
                        self._add_attribute_provenance(provenance, "actor", supp, supp_doc_name)
                    if not anchor.attributes.get("action") and supp.attributes.get("action"):
                        attrs["action"] = supp.attributes["action"]
                        attrs["object"] = supp.attributes.get("object")
                        row_scope = anchor.attributes.get("scope")
                        donor_scope = supp.attributes.get("scope") or supp.attributes.get("object")
                        attrs["scope"] = f"{donor_scope} ({row_scope})" if (row_scope and donor_scope) else (donor_scope or row_scope)
                        # the row's own parameter that replaces the donor's pointer ("within the timelines in Table 1")
                        for k in ("deadline", "time_period"):
                            if anchor.attributes.get(k):
                                attrs[k] = anchor.attributes[k]
                elif cand.inherit:
                    if "actor" in cand.inherit and not attrs["actor"] and supp.attributes.get("actor"):
                        attrs["actor"] = supp.attributes["actor"]
                        self._add_attribute_provenance(provenance, "actor", supp, supp_doc_name)
                        if "actor_inherited" in cand.flags:
                            msg = f"actor inherited from {req_ids.get(supp.fragment_id, supp.fragment_id)}"
                            review_reasons.append(msg)
                            explanation.append(msg)
                    if "scope" in cand.inherit and supp.attributes.get("object"):
                        head = anchor.derived_head or "results"
                        derived_scope = f"{supp.attributes['object']} {supp.action_lemma or ''} {head}".replace("  ", " ").lower()
                        attrs["scope"] = attrs["object"] = derived_scope
                    if modality == ModalityType.UNKNOWN and supp.attributes.get("modality") in ("must", "should", "may", "must_not"):
                        modality = ModalityType(supp.attributes["modality"])
                    if "derived_object" in cand.flags or "role_assignment" in cand.flags:
                        continue

                if "definition" in (cand.attrs or []):
                    if supp.definition_term:
                        definitions[supp.definition_term] = supp.definition_text or ""
                    continue
                if modality == ModalityType.UNKNOWN and supp.attributes.get("modality") in ("must", "should", "may", "must_not") and cand.attrs is None:
                    modality = ModalityType(supp.attributes["modality"])

                # ---- attribute merge (whitelisted) ------------------------------------------------
                allowed = cand.attrs
                is_cond_or_exc = supp.is_exception or supp.primary_attribute.value in ("condition", "exception")
                if "evidence_items" in (allowed or []):
                    evidence_item = supp.attributes.get("evidence_item")
                    if evidence_item and evidence_item not in evidence_items:
                        evidence_items.append(evidence_item)
                        self._add_attribute_provenance(provenance, "evidence_items", supp, supp_doc_name)
                for key in SINGLE_ATTR_KEYS:
                    if allowed is not None and key not in allowed:
                        continue
                    if allowed is None and is_cond_or_exc and key in ("object", "scope", "action", "actor"):
                        continue
                    val = supp.attributes.get(key)
                    if not val:
                        continue
                    if key == "condition":
                        if val not in conditions_list:
                            conditions_list.append(val)
                        attrs["condition"] = attrs["condition"] or val
                        self._add_attribute_provenance(provenance, key, supp, supp_doc_name)
                        continue
                    if key == "exception":
                        if val not in exceptions_list:
                            exceptions_list.append(val)
                        attrs["exception"] = attrs["exception"] or val
                        self._add_attribute_provenance(provenance, key, supp, supp_doc_name)
                        continue
                    if attrs[key] is None:
                        attrs[key] = val
                        self._add_attribute_provenance(provenance, key, supp, supp_doc_name)
                    elif attrs[key].lower() != val.lower():
                        if key in ("deadline", "time_period") and "table" in attrs[key].lower():
                            attrs[key] = val  # pointer ("per Table 1") replaced by the concrete value
                            self._add_attribute_provenance(provenance, key, supp, supp_doc_name)
                            continue
                        if key in ("deadline", "time_period") and self._REFERENTIAL_DEADLINE_RE.match(val.strip()):
                            # Resolve anaphoric/referential deadline ("within the deadline") to established deadline
                            self._add_attribute_provenance(provenance, key, supp, supp_doc_name)
                            explanation.append(f"Resolved referential {key} '{val}' to established '{attrs[key]}'.")
                            continue
                        if key in ("deadline", "time_period") and self._REFERENTIAL_DEADLINE_RE.match(attrs[key].strip()):
                            attrs[key] = val
                            self._add_attribute_provenance(provenance, key, supp, supp_doc_name)
                            continue
                        self._add_attribute_provenance(provenance, key, supp, supp_doc_name)
                        existing = next((c for c in contradictions if c.attribute == key), None)
                        if existing:
                            if val not in existing.values:
                                existing.values.append(val)
                            if supp.fragment_id not in existing.source_fragment_ids:
                                existing.source_fragment_ids.append(supp.fragment_id)
                            if supp.document_id and supp.document_id not in existing.document_ids:
                                existing.document_ids.append(supp.document_id)
                        else:
                            contradictions.append(AttributeContradiction(
                                attribute=key, values=[attrs[key], val], source_fragment_ids=[anchor.fragment_id, supp.fragment_id],
                                document_ids=[d for d in (anchor.document_id, supp.document_id) if d],
                                explanation=f"Conflicting {key}: '{attrs[key]}' vs '{val}'."))
                        review_reasons.append(f"Conflicting {key}: '{attrs[key]}' vs '{val}' (from {supp.fragment_id}).")

            table_requirement_text = (
                anchor.attributes.get("requirement_text")
                if anchor.fragment_kind == "table_row"
                else None
            )
            req_text = table_requirement_text or self._build_requirement_text(anchor.text, attrs)
            norm_text = self._build_normalized_text(req_text, term_mappings)
            if table_requirement_text:
                self._add_attribute_provenance(provenance, "requirement_text", anchor, anchor_doc_name)
            actor_conf = 0.9 if attrs["actor"] else 0.4
            action_conf = 0.9 if attrs["action"] else 0.3
            scope_conf = 0.9 if (attrs["scope"] or attrs["object"]) else 0.4
            freq_conf = 0.9 if attrs["frequency"] else 0.5
            cond_conf = round(min(scores[1:] or [1.0]), 3)
            exc_conf = 0.9 if attrs["exception"] else 1.0
            raw_conf = sum(scores) / max(len(scores), 1)
            calibrated = round(min(0.35 * raw_conf + 0.20 * actor_conf + 0.20 * action_conf + 0.15 * scope_conf + 0.10 * cond_conf,
                                   0.80 if attrs["actor"] is None else 1.0), 3)
            breakdown = ConfidenceBreakdown(
                text_extraction=1.0, table_extraction=1.0, actor_identification=actor_conf, action_identification=action_conf,
                scope_identification=scope_conf, frequency_identification=freq_conf,
                requirement_classification=anchor.obligation_strength if anchor.obligation_strength else (0.0 if anchor.fragment_kind == "table_row" else 0.8), condition_association=cond_conf,
                exception_classification=exc_conf, overall=calibrated)

            # structured per-column parameters from table cells (anchor row or merged rows)
            retention_periods: Dict[str, str] = {}
            deadlines: Dict[str, str] = {}
            for src in cell_sources:
                for cell in src.attribute_cells.get("retention_period", []):
                    hdr = cell.header or ""
                    lbl = hdr.split("/")[-1].strip().lower() if "/" in hdr else hdr.strip().lower()
                    if lbl and cell.value:
                        retention_periods[lbl] = cell.value
                for cell in src.attribute_cells.get("deadline", []) + src.attribute_cells.get("time_period", []):
                    lbl = (cell.header or "").split("/")[-1].strip()
                    if lbl and cell.value:
                        deadlines[lbl] = cell.value
            if len(deadlines) == 1 and not table_instance_donor:
                deadlines = {}
            if not table_requirement_text and anchor.block_type and anchor.block_type.value == "table_row" and retention_periods and (attrs.get("scope") or attrs.get("object")):
                subj = attrs.get("scope") or attrs.get("object")
                mod_verb = "must be" if modality == ModalityType.MANDATORY else "should be"
                ret_str = " and ".join(f"{v} {k}" for k, v in retention_periods.items())
                req_text = f"{subj} {mod_verb} retained {ret_str}."
                if attrs.get("actor"):
                    req_text = f"{req_text.rstrip('.')}. Actor: {attrs['actor']}."
                if attrs.get("exception"):
                    req_text = f"{req_text.rstrip('.')}. Exception: {attrs['exception'].rstrip('.')}."
                norm_text = self._build_normalized_text(req_text, term_mappings)
            elif not table_requirement_text and anchor.fragment_kind == "table_row" and (attrs.get("action") or attrs.get("scope")):
                base = f"{attrs['action']} {attrs['scope']}" if attrs.get("action") and attrs.get("scope") and attrs["action"] != attrs["scope"] else (attrs.get("scope") or attrs["action"])
                mod_word = {"must": "must", "should": "should", "may": "may", "must_not": "must not"}.get(modality.value)
                if mod_word and attrs.get("actor"):
                    base = f"{attrs['actor']} {mod_word} {base}"
                elif mod_word:
                    base = f"{mod_word.capitalize()}: {base}"
                if deadlines:
                    base += " within " + " / ".join(f"{v} ({k})" for k, v in deadlines.items())
                    attrs["deadline"] = attrs["deadline"] or "; ".join(f"{v} ({k})" for k, v in deadlines.items())
                req_text = self._build_requirement_text(base, {**attrs, "actor": None, "deadline": None if deadlines else attrs.get("deadline")})
                norm_text = self._build_normalized_text(req_text, term_mappings)

            if attrs.get("deadline") and self._REFERENTIAL_DEADLINE_RE.match(attrs["deadline"].strip()):
                review_reasons.append(f"Unresolved deadline reference: '{attrs['deadline']}'.")
            dedup_reasons = list(dict.fromkeys(review_reasons))
            requirements.append(ControlRequirement(
                requirement_id=req_id, source_identifier=attrs["source_identifier"], clause_id=anchor.clause_id, requirement_text=req_text,
                original_requirement_text=anchor.text, normalized_requirement_text=norm_text, modality=modality,
                action=attrs["action"], actor=attrs["actor"], object=attrs["object"], scope=attrs["scope"],
                frequency=attrs["frequency"], time_period=attrs["time_period"], retention_period=attrs["retention_period"],
                retention_periods=retention_periods, retention_start_point=attrs["retention_start_point"],
                condition=attrs["condition"], conditions=conditions_list, deadline=attrs["deadline"], deadlines=deadlines,
                exception=attrs["exception"], exceptions=exceptions_list, approval_requirement=attrs["approval_requirement"],
                evidence_requirement=attrs["evidence_requirement"], evidence_items=evidence_items,
                method=attrs["method"], action_lemma=anchor.action_lemma, grammatical_subject=anchor.grammatical_subject,
                dependency=attrs["dependency"], purpose=attrs["purpose"],
                definitions=definitions, terminology_mappings=term_mappings, confidence=calibrated, confidence_breakdown=breakdown,
                review_required=bool(dedup_reasons), review_reasons=dedup_reasons, source_fragments=source_refs,
                attribute_provenance=provenance, contradictions=contradictions, document_ids=doc_ids, document_names=doc_names,
                section_hierarchy=sec_hierarchy,
                association_explanation=" ".join(explanation) if explanation else "Single-fragment requirement; no cross-section associations needed."))
        requirements = self._deduplicate_same_doc_requirements(requirements, req_ids)
        self.fragment_to_requirement = req_ids
        return requirements

    @staticmethod
    def _norm_field(val: Optional[str]) -> str:
        return re.sub(r"\s+", " ", (val or "").strip().lower()).rstrip(".")

    @classmethod
    def _deduplicate_same_doc_requirements(
        cls,
        requirements: List[ControlRequirement],
        req_ids: Dict[str, str],
    ) -> List[ControlRequirement]:
        """Merge repeated extractions of the exact same source block/table obligation while preserving distinct sections/blocks."""
        kept: List[ControlRequirement] = []
        seen_keys: Dict[tuple, ControlRequirement] = {}
        for req in requirements:
            norm_txt = re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", cls._norm_field(req.requirement_text))
            has_table = any(sf.table_id is not None for sf in req.source_fragments)
            frag_sig = tuple(sorted({sf.fragment_id for sf in req.source_fragments}))
            key = (
                tuple(sorted(req.document_ids)),
                req.modality.value,
                cls._norm_field(req.actor),
                cls._norm_field(req.action),
                cls._norm_field(req.object),
                cls._norm_field(req.scope),
                cls._norm_field(req.frequency),
                cls._norm_field(req.deadline),
                cls._norm_field(req.condition),
                cls._norm_field(req.exception),
                norm_txt,
            )
            prev = seen_keys.get(key)
            prev_has_table = any(sf.table_id is not None for sf in prev.source_fragments) if prev else False
            prev_frag_sig = tuple(sorted({sf.fragment_id for sf in prev.source_fragments})) if prev else ()
            should_merge = prev is not None and (
                frag_sig == prev_frag_sig or (has_table != prev_has_table)
            )
            if should_merge and prev is not None:
                canon = prev
                existing_fids = {sf.fragment_id for sf in canon.source_fragments}
                for sf in req.source_fragments:
                    if sf.fragment_id not in existing_fids:
                        canon.source_fragments.append(sf)
                        existing_fids.add(sf.fragment_id)
                for attr_k, refs in req.attribute_provenance.items():
                    bucket = canon.attribute_provenance.setdefault(attr_k, [])
                    seen_r = {(r.fragment_id, r.col_index, r.text) for r in bucket}
                    for r in refs:
                        rk = (r.fragment_id, r.col_index, r.text)
                        if rk not in seen_r:
                            bucket.append(r)
                            seen_r.add(rk)
                for fid, rid in list(req_ids.items()):
                    if rid == req.requirement_id:
                        req_ids[fid] = canon.requirement_id
                canon.association_explanation = (
                    f"{canon.association_explanation} Merged duplicate extraction ({[sf.fragment_id for sf in req.source_fragments]})."
                ).strip()
            else:
                seen_keys[key] = req
                kept.append(req)
        return kept

    @classmethod
    def _add_attribute_provenance(
        cls,
        provenance: Dict[str, List[SourceFragmentRef]],
        attribute: str,
        frag: RequirementFragment,
        doc_name: Optional[str],
    ) -> None:
        refs = cls._make_attribute_refs(frag, doc_name, attribute)
        bucket = provenance.setdefault(attribute, [])
        existing_keys = {(r.fragment_id, r.col_index, r.text) for r in bucket}
        for ref in refs:
            key = (ref.fragment_id, ref.col_index, ref.text)
            if key not in existing_keys:
                bucket.append(ref)
                existing_keys.add(key)

    @classmethod
    def _make_attribute_refs(
        cls,
        frag: RequirementFragment,
        doc_name: Optional[str],
        attribute: str,
    ) -> List[SourceFragmentRef]:
        cells = frag.attribute_cells.get(attribute)
        if cells:
            return [
                SourceFragmentRef(
                    fragment_id=frag.fragment_id,
                    text=cell.value,
                    page=frag.page,
                    section=frag.section_number or frag.section_id,
                    section_title=frag.section_title,
                    section_hierarchy=list(frag.section_hierarchy),
                    document_id=frag.document_id,
                    document_name=doc_name,
                    block_id=frag.block_id,
                    table_id=frag.table_id,
                    row_index=cell.row_index,
                    col_index=cell.col_index,
                    column_header=cell.header,
                    extraction_method=frag.extraction_method,
                    attribute=attribute,
                )
                for cell in cells
            ]
        return [cls._make_source_ref(frag, doc_name, attribute)]

    @staticmethod
    def _make_source_ref(
        frag: RequirementFragment,
        doc_name: Optional[str],
        attribute: str,
    ) -> SourceFragmentRef:
        col_hdr: Optional[str] = None
        col_idx: Optional[int] = frag.col_index
        cells = frag.attribute_cells.get(attribute)
        if cells:
            col_hdr = cells[0].header
            col_idx = cells[0].col_index
        elif frag.column_headers and attribute:
            for idx, hdr in enumerate(frag.column_headers):
                if attribute.split("_")[0] in hdr.lower():
                    col_hdr = hdr
                    col_idx = idx
                    break
        return SourceFragmentRef(
            fragment_id=frag.fragment_id,
            text=frag.text,
            page=frag.page,
            section=frag.section_number or frag.section_id,
            section_title=frag.section_title,
            section_hierarchy=list(frag.section_hierarchy),
            document_id=frag.document_id,
            document_name=doc_name,
            block_id=frag.block_id,
            table_id=frag.table_id,
            row_index=frag.row_index,
            col_index=col_idx,
            column_header=col_hdr,
            extraction_method=frag.extraction_method,
            attribute=attribute,
        )

    @staticmethod
    def _build_requirement_text(anchor_text: str, attrs: Dict[str, Optional[str]]) -> str:
        parts = [anchor_text.rstrip(".")]
        lower_anchor = anchor_text.lower()

        if attrs.get("actor") and attrs["actor"].lower() not in lower_anchor:
            parts.append(f"Actor: {attrs['actor']}")
        if attrs.get("frequency") and attrs["frequency"].lower() not in lower_anchor:
            parts.append(f"Frequency: {attrs['frequency']}")
        if attrs.get("retention_period") and attrs["retention_period"].lower() not in lower_anchor:
            parts.append(f"Retention: {attrs['retention_period']}")
        if attrs.get("deadline") and attrs["deadline"].lower() not in lower_anchor:
            parts.append(f"Deadline: {attrs['deadline']}")
        if attrs.get("condition") and attrs["condition"].lower() not in lower_anchor:
            parts.append(f"Condition: {attrs['condition'].rstrip('.')}")
        if attrs.get("exception") and attrs["exception"].lower() not in lower_anchor:
            parts.append(f"Exception: {attrs['exception'].rstrip('.')}")

        if len(parts) == 1:
            return anchor_text
        return ". ".join(parts) + "."

    @staticmethod
    def _build_normalized_text(req_text: str, mappings: List[TerminologyMapping]) -> str:
        norm = req_text
        for m in mappings:
            if m.mapping_status.value == "accepted" and m.original_term and m.suggested_canonical_term:
                norm = re.sub(
                    rf"\b{re.escape(m.original_term)}\b",
                    m.suggested_canonical_term,
                    norm,
                    flags=re.IGNORECASE,
                )
        return norm


@dataclass
class DocumentExtractionPackage:
    """Per-document extraction artifacts preserved prior to cross-document reconstruction."""

    policy_metadata: PolicyDocumentMetadata
    parsed_doc: ParsedDocument
    fragments: List[RequirementFragment]
    single_doc_result: Optional[ExtractionResult] = None


def build_extracted_tables(
    parsed_doc: ParsedDocument,
    doc_name_map: Optional[Dict[str, str]] = None,
) -> List[ExtractedTable]:
    """Construct rich ExtractedTable records preserving headers, cell coordinates, captions, and footnotes."""
    doc_name_map = doc_name_map or {}
    meta_by_key: Dict[Tuple[Optional[str], Optional[str]], Dict[str, Any]] = {}
    for tm in (parsed_doc.metadata or {}).get("tables", []):
        meta_by_key[(tm.get("document_id"), tm.get("table_id"))] = tm

    tables: List[ExtractedTable] = []
    table_groups: Dict[Tuple[Any, ...], ExtractedTable] = {}
    for blk in parsed_doc.blocks:
        if blk.block_type != BlockType.TABLE_ROW:
            continue
        headers = blk.column_headers or (blk.table_data[0] if blk.table_data and len(blk.table_data) >= 1 else [])
        row_vals = blk.table_data[1] if blk.table_data and len(blk.table_data) >= 2 else [c.value for c in blk.cells]
        if not headers and not row_vals:
            continue

        tbl_id = blk.table_id or f"tbl-{len(table_groups) + 1}"
        key = (blk.document_id, blk.table_id) if blk.table_id else (blk.document_id, blk.section_id, blk.page, tuple(headers))
        tm = meta_by_key.get((blk.document_id, blk.table_id)) or meta_by_key.get((None, blk.table_id), {})
        if key not in table_groups:
            tbl = ExtractedTable(
                table_id=tbl_id,
                caption=tm.get("caption"),
                headers=headers,
                row_headers=[],
                rows=[],
                cells=[],
                footnotes=list(tm.get("footnotes", [])),
                section_id=blk.section_id,
                section_number=blk.section_number,
                section_title=blk.section_title,
                page=tm.get("page") if tm.get("page") is not None else blk.page,
                page_end=tm.get("page_end") if tm.get("page_end") is not None else blk.page,
                is_continuation=bool(tm.get("is_continuation", False)),
                document_id=blk.document_id,
                document_name=blk.document_name or doc_name_map.get(blk.document_id or "", parsed_doc.document_name),
                uncertain=bool(tm.get("uncertain", False)),
                uncertainty_reason=tm.get("uncertainty_reason"),
            )
            table_groups[key] = tbl
            tables.append(tbl)

        row_dict = {
            headers[i] if i < len(headers) and headers[i] else f"col_{i+1}": row_vals[i]
            for i in range(len(row_vals))
        }
        tbl_obj = table_groups[key]
        tbl_obj.rows.append(row_dict)
        if row_vals and row_vals[0]:
            tbl_obj.row_headers.append(row_vals[0])
        if blk.cells:
            tbl_obj.cells.extend(blk.cells)
        if blk.page is not None and (tbl_obj.page_end is None or blk.page > tbl_obj.page_end):
            tbl_obj.page_end = blk.page

    return tables


class MultiDocumentRequirementReconstructor:
    """
    Phase 5 Orchestrator: Accepts independently extracted per-document packages,
    preserves individual document metadata and boundaries, evaluates cross-document
    relationships, and reconstructs unified requirements with full provenance.
    """

    def __init__(
        self,
        graph_builder: Optional[ContextGraphBuilder] = None,
        associator: Optional[CrossContextAssociator] = None,
        reconstructor: Optional[RequirementReconstructor] = None,
        validator: Optional[RequirementValidator] = None,
        dependency_builder: Optional[RequirementDependencyBuilder] = None,
        graph_evaluator: Optional[GraphQualityEvaluator] = None,
    ) -> None:
        self.graph_builder = graph_builder or ContextGraphBuilder()
        self.associator = associator or CrossContextAssociator()
        self.reconstructor = reconstructor or RequirementReconstructor()
        self.validator = validator or RequirementValidator()
        self.dependency_builder = dependency_builder or RequirementDependencyBuilder()
        self.graph_evaluator = graph_evaluator or GraphQualityEvaluator()

    def reconstruct_documents(
        self,
        packages: Sequence[DocumentExtractionPackage],
    ) -> ExtractionResult:
        if not packages:
            raise ValueError("At least one DocumentExtractionPackage must be provided.")

        policy_meta_list: List[PolicyDocumentMetadata] = []
        doc_name_map: Dict[str, str] = {}
        all_sections = []
        all_blocks = []
        all_fragments: List[RequirementFragment] = []
        all_table_metas: List[Dict[str, Any]] = []
        doc_summaries: List[Dict[str, Any]] = []
        warnings: List[str] = []
        total_pages = 0
        has_pages = False
        order_offset = 0

        for idx, pkg in enumerate(packages, start=1):
            p_meta = pkg.policy_metadata.model_copy(deep=True)
            if p_meta.document_id in doc_name_map:
                p_meta.document_id = f"{p_meta.document_id}-{idx}"
            policy_meta_list.append(p_meta)
            doc_name_map[p_meta.document_id] = pkg.parsed_doc.document_name
            warnings.extend(pkg.parsed_doc.warnings)
            if pkg.parsed_doc.num_pages is not None:
                total_pages += pkg.parsed_doc.num_pages
                has_pages = True

            sec_id_map: Dict[str, str] = {}
            for sec in pkg.parsed_doc.sections:
                new_sec_id = f"{p_meta.document_id}:{sec.section_id}"
                sec_id_map[sec.section_id] = new_sec_id
                sec_copy = sec.model_copy(deep=True)
                sec_copy.section_id = new_sec_id
                if sec_copy.parent_id and sec_copy.parent_id in sec_id_map:
                    sec_copy.parent_id = sec_id_map[sec_copy.parent_id]
                all_sections.append(sec_copy)

            for tm in (pkg.parsed_doc.metadata or {}).get("tables", []):
                tm_copy = dict(tm)
                tm_copy["document_id"] = p_meta.document_id
                tm_copy["document_name"] = pkg.parsed_doc.document_name
                all_table_metas.append(tm_copy)

            for blk in pkg.parsed_doc.blocks:
                blk_copy = blk.model_copy(deep=True)
                blk_copy.block_id = f"{p_meta.document_id}:{blk.block_id}"
                blk_copy.order_index = blk.order_index + order_offset
                blk_copy.document_id = p_meta.document_id
                blk_copy.document_name = pkg.parsed_doc.document_name
                if blk_copy.section_id and blk_copy.section_id in sec_id_map:
                    blk_copy.section_id = sec_id_map[blk_copy.section_id]
                all_blocks.append(blk_copy)

            for frag in pkg.fragments:
                f_copy = frag.model_copy(deep=True)
                f_copy.fragment_id = f"{p_meta.document_id}:{frag.fragment_id}"
                f_copy.block_id = f"{p_meta.document_id}:{frag.block_id}"
                f_copy.document_id = p_meta.document_id
                f_copy.document_name = pkg.parsed_doc.document_name
                f_copy.order_index = frag.order_index + order_offset
                if f_copy.section_id and f_copy.section_id in sec_id_map:
                    f_copy.section_id = sec_id_map[f_copy.section_id]
                all_fragments.append(f_copy)

            doc_summaries.append(
                {
                    "document_id": p_meta.document_id,
                    "document_name": pkg.parsed_doc.document_name,
                    "version": p_meta.version,
                    "document_status": p_meta.document_status.value,
                    "num_sections": len(pkg.parsed_doc.sections),
                    "num_fragments": len(pkg.fragments),
                    "num_single_doc_requirements": (
                        len(pkg.single_doc_result.requirements) if pkg.single_doc_result else 0
                    ),
                }
            )
            order_offset += len(pkg.parsed_doc.blocks) + 100

        total_pages_processed = 0
        has_pages_processed = False
        all_empty_pages: List[str] = []
        for p in packages:
            p_meta_dict = p.parsed_doc.metadata or {}
            if "pages_processed" in p_meta_dict:
                has_pages_processed = True
                pp = p_meta_dict["pages_processed"]
                total_pages_processed += len(pp) if isinstance(pp, (list, tuple, set)) else int(pp)
            elif p.parsed_doc.num_pages:
                has_pages_processed = True
                total_pages_processed += len({b.page for b in p.parsed_doc.blocks if b.page is not None})
            for ep in p_meta_dict.get("empty_pages") or []:
                all_empty_pages.append(f"{p.parsed_doc.document_name}:p{ep}")

        combined_meta: Dict[str, Any] = {"tables": all_table_metas}
        if has_pages_processed:
            combined_meta["pages_processed"] = total_pages_processed
        if all_empty_pages:
            combined_meta["empty_pages"] = all_empty_pages

        combined_parsed = ParsedDocument(
            document_name=", ".join(p.parsed_doc.document_name for p in packages),
            file_type="multi_document",
            num_pages=total_pages if has_pages else None,
            sections=all_sections,
            blocks=all_blocks,
            warnings=warnings,
            metadata=combined_meta,
        )

        # Build context graph & evaluate cross-document fragment relationships
        graph = self.graph_builder.build(combined_parsed, all_fragments)
        associations, unresolved, frag_rels, promoted_anchors = self.associator.associate_detailed(
            all_fragments, graph
        )
        self.graph_builder.add_fragment_relationships(graph, frag_rels)
        graph_stats = self.graph_builder.get_stats(graph)

        # Reconstruct requirements across documents
        requirements = self.reconstructor.reconstruct(
            all_fragments,
            associations,
            document_name=combined_parsed.document_name,
            doc_name_map=doc_name_map,
            promoted_anchors=promoted_anchors,
            consolidated_anchor_ids=self.associator.consolidated_anchor_ids,
        )

        # Requirement interdependencies (cross-document duplicates, conflicts, exceptions, prerequisites)
        req_graph, dependencies, dep_graph_stats = self.dependency_builder.build(
            requirements,
            combined_parsed.sections,
            policy_metadata_list=policy_meta_list,
            structural_links=self.associator.requirement_links(self.reconstructor.fragment_to_requirement, all_fragments),
        )

        # Validation including cross-doc conflict & version ambiguity checks
        requirements, val_warnings, validation_issues = self.validator.validate_all(
            requirements=requirements,
            unresolved_fragments=unresolved,
            fragment_relationships=frag_rels,
            dependencies=dependencies,
            policy_metadata_list=policy_meta_list,
            parsed_doc=combined_parsed,
        )
        completeness = self.validator.validate_completeness(combined_parsed, requirements)
        if any(r.review_required for r in requirements) and completeness.extraction_status == ExtractionStatus.SUCCESSFULLY_EXTRACTED:
            completeness.extraction_status = ExtractionStatus.REVIEW_REQUIRED

        graph_quality = self.graph_evaluator.evaluate(
            context_graph=graph,
            requirement_graph=req_graph,
            fragments=all_fragments,
            requirements=requirements,
            dependencies=dependencies,
        )
        warnings.extend(val_warnings)
        warnings.extend(completeness.issues)

        tables = build_extracted_tables(combined_parsed, doc_name_map=doc_name_map)
        review_count = sum(1 for r in requirements if r.review_required)

        metadata = ExtractionMetadata(
            document_name=combined_parsed.document_name,
            file_type=combined_parsed.file_type,
            extraction_status=completeness.extraction_status,
            num_pages=combined_parsed.num_pages,
            num_sections=len(combined_parsed.sections),
            num_fragments=len(all_fragments),
            num_requirements=len(requirements),
            num_unresolved_fragments=len(unresolved),
            num_review_required=review_count,
            completeness=completeness,
            warnings=warnings,
            errors=[],
        )

        return ExtractionResult(
            metadata=metadata,
            policy_metadata=policy_meta_list[0] if policy_meta_list else None,
            policy_metadata_list=policy_meta_list,
            sections=combined_parsed.sections,
            tables=tables,
            fragments=all_fragments,
            fragment_relationships=frag_rels,
            requirements=requirements,
            dependencies=dependencies,
            unresolved_fragments=unresolved,
            validation_issues=validation_issues,
            document_results=doc_summaries,
            graph_stats=graph_stats,
            dependency_graph_stats=dep_graph_stats,
            graph_quality_report=graph_quality,
        )
