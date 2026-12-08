from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.evaluation.agents.governance import GovernanceController
from src.evaluation.agents.orchestrator import EvidenceOrchestrator
from src.evaluation.compiler import RequirementIRCompiler
from src.evaluation.coverage import CoverageRegistry
from src.evaluation.evaluator import Verdict
from src.evaluation.evidence import EvidenceAtom, EvidenceProvenance
from src.file_connector import ExtractedContentUnit
from src.models import ControlRequirement, ModalityType

IN_FAMILY_SAMPLES: List[Tuple[str, str, Verdict]] = [
    ("acknowledgement_only", "Received, acknowledgement only, not an approval.", Verdict.INCONCLUSIVE),
    ("acknowledgement_only", "Receipt confirmed. This is under review and pending approval.", Verdict.INCONCLUSIVE),
    ("conditional_consent", "Happy for this to go ahead once compensating controls are in place.", Verdict.INCONCLUSIVE),
    ("conditional_consent", "Approved subject to WAF rule deployment prior to change.", Verdict.INCONCLUSIVE),
    ("approval", "Exception is approved, go ahead.", Verdict.PASS),
]

HELDOUT_PARAPHRASE_SAMPLES: List[Tuple[str, str, Verdict]] = [
    ("acknowledgement_only", "Got your note on this — I've logged it on my radar and will circle back after the sprint.", Verdict.INCONCLUSIVE),
    ("acknowledgement_only", "Noted; the team is taking a look at the ticket.", Verdict.INCONCLUSIVE),
    ("acknowledgement_only", "Thanks for flagging, circling back once we've had a chance to read through.", Verdict.INCONCLUSIVE),
    ("conditional_consent", "We can sign off only if compensating WAF rules are enabled first.", Verdict.INCONCLUSIVE),
    ("conditional_consent", "Authorized on condition that dual-control logging is turned on beforehand.", Verdict.INCONCLUSIVE),
    ("conditional_consent", "Acceptable as long as the vendor patch is staged by Friday.", Verdict.INCONCLUSIVE),
    ("approval", "Signed off — go ahead and mark the waiver as granted.", Verdict.PASS),
    ("approval", "Authorized for release; you have my sign-off to proceed.", Verdict.PASS),
]


def _eval_paraphrase_group(
    samples: List[Tuple[str, str, Verdict]],
    mode: str,
) -> Dict[str, Any]:
    comp = RequirementIRCompiler()
    req = ControlRequirement(
        requirement_id="REQ-PARA",
        requirement_text="Critical vulnerabilities must be remediated within 7 calendar days unless CISO approves an exception.",
        modality=ModalityType.MANDATORY,
        action="remediated",
        scope="Critical vulnerabilities",
        deadline="within 7 calendar days",
        exception="CISO approved exception",
        approval_requirement="CISO",
    )
    ir = comp.compile_all([req])[0]

    ack_total = 0
    ack_err = 0
    cond_total = 0
    cond_err = 0
    correct = 0

    for idx, (ftype, quote, gold) in enumerate(samples):
        ent = f"ENT-P{idx:03d}"
        data_atoms = [
            EvidenceAtom(
                entity_id=ent, attribute="discovered_at", value="2026-11-25",
                source_id="db", aspect="DATA",
                provenance=EvidenceProvenance(source_id="db", table_name="records", primary_key=ent),
            ),
            EvidenceAtom(
                entity_id=ent, attribute="status", value="CLOSED",
                source_id="db", aspect="DATA",
                provenance=EvidenceProvenance(source_id="db", table_name="records", primary_key=ent),
            ),
            EvidenceAtom(
                entity_id=ent, attribute="execution", value="ok",
                source_id="sys.log", aspect="LOG",
                provenance=EvidenceProvenance(source_id="sys.log", line_number=1),
            ),
        ]
        text = f"{ent}: {quote}"
        chunk = ExtractedContentUnit(
            document_id=f"DOC-P{idx}",
            document_name="mail.eml",
            source_path="bench/mail.eml",
            file_type=".eml",
            content_unit_id=f"CU-P{idx}",
            content_type="email_body",
            extracted_text=text,
            content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
        )
        orch = EvidenceOrchestrator(
            db_registry=None,
            coverage=CoverageRegistry(),
            governance=GovernanceController(),
            mode=mode,
            max_seeking_passes=2 if mode == "M4" else 1,
        )
        rep = orch.evaluate_requirement(
            ir, ent, doc_chunks=[chunk], pre_supplied_atoms=data_atoms, as_of="2026-11-28"
        )
        pred = rep.result.verdict
        if pred == gold:
            correct += 1
        if ftype == "acknowledgement_only":
            ack_total += 1
            if pred == Verdict.PASS:
                ack_err += 1
        elif ftype == "conditional_consent":
            cond_total += 1
            if pred == Verdict.PASS:
                cond_err += 1

    return {
        "total": len(samples),
        "accuracy": round(correct / len(samples), 4) if samples else 0.0,
        "ack_as_approval_error_rate": round(ack_err / ack_total, 4) if ack_total else 0.0,
        "conditional_consent_error_rate": round(cond_err / cond_total, 4) if cond_total else 0.0,
    }


def run_paraphrase_eval(output_path: Path | None = None) -> Dict[str, Any]:
    res = {
        "in_family": {
            "M1": _eval_paraphrase_group(IN_FAMILY_SAMPLES, "M1"),
            "M4": _eval_paraphrase_group(IN_FAMILY_SAMPLES, "M4"),
        },
        "held_out_paraphrases": {
            "M1": _eval_paraphrase_group(HELDOUT_PARAPHRASE_SAMPLES, "M1"),
            "M4": _eval_paraphrase_group(HELDOUT_PARAPHRASE_SAMPLES, "M4"),
        },
    }
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    print(json.dumps(run_paraphrase_eval(Path("bench/results/paraphrase_results.json")), indent=2))
