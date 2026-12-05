from __future__ import annotations

from typing import Dict, List, Optional

from .associator import AssociationCandidate
from .models import (
    ConfidenceBreakdown,
    ControlRequirement,
    ModalityType,
    RequirementFragment,
    SourceFragmentRef,
)


class RequirementReconstructor:
    """Stage E: Anchor-based, constraint-aware requirement reconstruction."""

    def reconstruct(
        self,
        fragments: List[RequirementFragment],
        associations: Dict[str, List[AssociationCandidate]],
        document_name: str = "",
        doc_name_map: Optional[Dict[str, str]] = None,
    ) -> List[ControlRequirement]:
        frag_map = {f.fragment_id: f for f in fragments}
        anchors = [f for f in fragments if f.is_anchor]
        requirements: List[ControlRequirement] = []
        doc_name_map = doc_name_map or {}

        for idx, anchor in enumerate(anchors, start=1):
            req_id = f"REQ-{idx:03d}"
            mod_str = anchor.attributes.get("modality", "must")
            try:
                modality = ModalityType(mod_str)
            except ValueError:
                modality = ModalityType.MANDATORY

            attrs: Dict[str, str | None] = {
                "action": anchor.attributes.get("action") or anchor.text,
                "actor": anchor.attributes.get("actor"),
                "scope": anchor.attributes.get("scope"),
                "frequency": anchor.attributes.get("frequency"),
                "time_period": anchor.attributes.get("time_period"),
                "retention_period": anchor.attributes.get("retention_period"),
                "retention_start_point": anchor.attributes.get("retention_start_point"),
                "condition": anchor.attributes.get("condition"),
                "deadline": anchor.attributes.get("deadline"),
                "exception": anchor.attributes.get("exception"),
                "approval_requirement": anchor.attributes.get("approval_requirement"),
                "evidence_requirement": anchor.attributes.get("evidence_requirement"),
                "dependency": anchor.attributes.get("dependency"),
                "purpose": anchor.attributes.get("purpose"),
            }

            anchor_doc_name = (
                doc_name_map.get(anchor.document_id or "", document_name) or None
            )
            source_refs: List[SourceFragmentRef] = [
                SourceFragmentRef(
                    fragment_id=anchor.fragment_id,
                    text=anchor.text,
                    page=anchor.page,
                    section=anchor.section_number or anchor.section_id,
                    section_title=anchor.section_title,
                    document_id=anchor.document_id,
                    document_name=anchor_doc_name,
                    attribute=anchor.primary_attribute.value,
                )
            ]

            explanation_parts: List[str] = []
            review_reasons: List[str] = []
            scores: List[float] = [anchor.obligation_strength]

            for cand in associations.get(anchor.fragment_id, []):
                supp = frag_map.get(cand.fragment_id)
                if not supp:
                    continue
                scores.append(cand.score)
                supp_doc_name = (
                    doc_name_map.get(supp.document_id or "", document_name) or None
                )
                source_refs.append(
                    SourceFragmentRef(
                        fragment_id=supp.fragment_id,
                        text=supp.text,
                        page=supp.page,
                        section=supp.section_number or supp.section_id,
                        section_title=supp.section_title,
                        document_id=supp.document_id,
                        document_name=supp_doc_name,
                        attribute=supp.primary_attribute.value,
                    )
                )
                explanation_parts.append(
                    f"Fragment {supp.fragment_id} (section {supp.section_number or supp.section_id or 'N/A'}) "
                    f"associated via {', '.join(cand.reasons)}."
                )

                # Attach compatible attributes without overwriting conflicts
                for key in (
                    "actor", "scope", "frequency", "time_period", "retention_period",
                    "retention_start_point", "condition", "deadline", "exception",
                    "approval_requirement", "evidence_requirement", "dependency", "purpose",
                ):
                    val = supp.attributes.get(key)
                    if not val:
                        continue
                    if attrs[key] is None:
                        attrs[key] = val
                    elif attrs[key].lower() != val.lower():
                        review_reasons.append(
                            f"Conflicting {key}: '{attrs[key]}' vs '{val}' (from {supp.fragment_id})."
                        )

            req_text = self._build_requirement_text(anchor.text, attrs)
            actor_conf = 0.9 if attrs["actor"] else 0.4
            action_conf = 0.9 if attrs["action"] else 0.3
            scope_conf = 0.9 if attrs["scope"] else 0.4
            freq_conf = 0.9 if attrs["frequency"] else 0.5
            cond_conf = round(min(scores[1:] or [1.0]), 3)
            exc_conf = 0.9 if attrs["exception"] else 1.0
            raw_conf = sum(scores) / max(len(scores), 1)
            calibrated_conf = round(
                min(
                    0.35 * raw_conf
                    + 0.20 * actor_conf
                    + 0.20 * action_conf
                    + 0.15 * scope_conf
                    + 0.10 * cond_conf,
                    1.0,
                ),
                3,
            )
            breakdown = ConfidenceBreakdown(
                text_extraction=1.0,
                table_extraction=1.0,
                actor_identification=actor_conf,
                action_identification=action_conf,
                scope_identification=scope_conf,
                frequency_identification=freq_conf,
                requirement_classification=anchor.obligation_strength,
                condition_association=cond_conf,
                exception_classification=exc_conf,
                overall=calibrated_conf,
            )

            requirements.append(
                ControlRequirement(
                    requirement_id=req_id,
                    requirement_text=req_text,
                    modality=modality,
                    action=attrs["action"],
                    actor=attrs["actor"],
                    scope=attrs["scope"],
                    frequency=attrs["frequency"],
                    time_period=attrs["time_period"],
                    retention_period=attrs["retention_period"],
                    retention_start_point=attrs["retention_start_point"],
                    condition=attrs["condition"],
                    deadline=attrs["deadline"],
                    exception=attrs["exception"],
                    approval_requirement=attrs["approval_requirement"],
                    evidence_requirement=attrs["evidence_requirement"],
                    dependency=attrs["dependency"],
                    purpose=attrs["purpose"],
                    confidence=calibrated_conf,
                    confidence_breakdown=breakdown,
                    review_required=bool(review_reasons),
                    review_reasons=review_reasons,
                    source_fragments=source_refs,
                    association_explanation=" ".join(explanation_parts)
                    if explanation_parts
                    else "Single-fragment requirement; no cross-section associations needed.",
                )
            )

        return requirements

    @staticmethod
    def _build_requirement_text(anchor_text: str, attrs: Dict[str, str | None]) -> str:
        # Start from anchor text, append key cross-section attributes if not already present
        parts = [anchor_text.rstrip(".")]
        lower_anchor = anchor_text.lower()

        if attrs.get("frequency") and attrs["frequency"].lower() not in lower_anchor:
            parts.append(f"Frequency: {attrs['frequency']}")
        if attrs.get("deadline") and attrs["deadline"].lower() not in lower_anchor:
            parts.append(f"Deadline: {attrs['deadline']}")
        if attrs.get("condition") and attrs["condition"].lower() not in lower_anchor:
            parts.append(f"Condition: {attrs['condition']}")
        if attrs.get("exception") and attrs["exception"].lower() not in lower_anchor:
            parts.append(f"Exception: {attrs['exception']}")

        if len(parts) == 1:
            return anchor_text
        return ". ".join(parts) + "."
