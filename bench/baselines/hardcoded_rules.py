from __future__ import annotations

from typing import List

from src.evaluation.evaluator import Verdict
from src.evaluation.evidence import EvidenceAtom


class HardcodedRulesBaseline:
    """
    M0: Re-implementation of hard-coded rule baseline (analogous to VULN-RULE-001 /
    VULN-RULE-VERIFICATION in partner-provided bank_core.db).
    Collapses absence and acknowledgement into simple keyword checks.
    """

    def evaluate_case(self, control_family: str, atoms: List[EvidenceAtom]) -> Verdict:
        attr_map = {a.attribute: str(a.value).lower() for a in atoms}
        if control_family == "vulnerability_management":
            status = attr_map.get("status", "")
            if status in ("closed", "patched"):
                return Verdict.PASS
            if "exception" in attr_map.get("document_evidence", "") or "approved" in attr_map.get("document_evidence", ""):
                return Verdict.PASS
            return Verdict.FAIL
        if control_family == "data_archival":
            if attr_map.get("transferred_count") and attr_map.get("checksum_match"):
                return Verdict.PASS
            return Verdict.FAIL
        return Verdict.FAIL if not atoms else Verdict.PASS
