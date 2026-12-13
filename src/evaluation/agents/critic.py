from __future__ import annotations

from typing import List, Optional, Tuple

from ...file_connector import ExtractedContentUnit
from ..evidence import EvidenceAtom, EvidenceSourceRole
from .document_agent import DocumentEvidenceAgent
from .governance import CriticReport, GovernanceController


class EvidenceCritic:
    """Audits every EvidenceAtom before adjudication (injection scan, grounding, consistency)."""

    def __init__(self, governance: GovernanceController) -> None:
        self.governance = governance

    def audit_atoms(
        self,
        atoms: List[EvidenceAtom],
        source_chunks: Optional[List[ExtractedContentUnit]] = None,
        requirement_id: Optional[str] = None,
        entity_id: Optional[str] = None,
    ) -> Tuple[List[EvidenceAtom], List[CriticReport]]:
        self.governance.check_permission("critic", "injection_scan")
        reports: List[CriticReport] = []
        approved_atoms: List[EvidenceAtom] = []

        for atom in atoms:
            reasons: List[str] = []
            if requirement_id and atom.requirement_id and atom.requirement_id != requirement_id:
                reasons.append("Evidence atom belongs to a different requirement.")
            if entity_id and atom.entity_id not in (entity_id, "*"):
                reasons.append("Evidence atom is not associated with the evaluated entity.")
            if (
                atom.provenance.source_entity_id
                and atom.entity_id not in ("UNKNOWN_ENTITY", "*")
                and atom.provenance.source_entity_id != atom.entity_id
            ):
                reasons.append("Evidence entity differs from the original source entity.")
            if atom.source_role != atom.provenance.source_role:
                reasons.append("Evidence source role differs from its provenance.")
            if atom.aspect in ("PROOF", "ATTESTATION") and atom.source_role in (
                EvidenceSourceRole.POLICY,
                EvidenceSourceRole.PROCEDURE,
            ):
                reasons.append("Normative or procedural material cannot establish an approval event.")

            inj = self.governance.contains_prompt_injection(str(atom.value)) or self.governance.contains_prompt_injection(
                atom.provenance.quote or ""
            )
            if inj:
                reasons.append("Prompt-injection instruction detected in evidence text; atom rejected.")

            if source_chunks is not None and atom.aspect in ("PROOF", "ATTESTATION", "PROCEDURE"):
                ok_g, g_err = DocumentEvidenceAgent.verify_grounding(atom, source_chunks)
                if not ok_g:
                    reasons.append(g_err or "Grounding check failed.")

            if atom.reliability <= 0.0:
                reasons.append("Zero reliability / conflict marker.")

            approved = not bool(reasons)
            atom.approved_by_critic = approved
            atom.critic_notes.extend(reasons)
            reports.append(
                CriticReport(
                    atom_id=atom.atom_id,
                    approved=approved,
                    reasons=reasons,
                    injection_detected=inj,
                )
            )
            if approved:
                approved_atoms.append(atom)

        self.governance.record_step(
            "critic", "grounding_check", "audit_atoms", f"{len(atoms)} atoms", f"{len(approved_atoms)} approved"
        )
        return approved_atoms, reports
