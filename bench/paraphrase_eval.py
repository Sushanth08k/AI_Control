from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from bench.stats import bootstrap_ci
from src.evaluation.agents.governance import GovernanceController
from src.evaluation.agents.llm_client import GeminiLLMClient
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

_ACK_BASES = [
    "Got your note on this — I've logged it on my radar and will circle back after the sprint.",
    "Noted; the risk team is taking a look at the ticket.",
    "Thanks for flagging, circling back once we've had a chance to read through.",
    "Message received; queuing this for Friday's governance agenda.",
    "Acknowledged receipt of your request; no decision has been recorded yet.",
    "We see the submission in the queue and will follow up shortly.",
    "Logged for visibility; our committee meets next Tuesday to discuss.",
    "Thanks for sending this over — I'll review the supporting evidence soon.",
    "Confirming we received the attachment; still awaiting formal sign-off.",
]

_COND_BASES = [
    "We can sign off only if compensating WAF rules are enabled first.",
    "Authorized on condition that dual-control logging is turned on beforehand.",
    "Acceptable as long as the vendor patch is staged by Friday.",
    "Fine to proceed provided that network segmentation is verified prior to cutover.",
    "Would support this contingent upon CISO countersignature.",
    "Cleared to move forward assuming emergency monitoring alerts are active.",
    "Okay in principle, subject to completing the rollback rehearsal.",
    "We can grant this once the interim firewall rule is deployed.",
    "Permitted only after the privileged session recording is confirmed.",
]

_APP_BASES = [
    "Signed off — go ahead and mark the waiver as granted.",
    "Authorized for release; you have my sign-off to proceed.",
    "Formal waiver granted; proceed with the documented exception.",
    "CISO sign-off confirmed; this exception is hereby authorized.",
    "Approved without conditions — you may close out the approval gate.",
    "Granted; please archive this authorization with the control record.",
    "Final approval issued for this finding.",
    "Confirmed: this exception is formally authorized as requested.",
    "Sign-off complete; proceed as documented.",
]

_CONTEXT_WRAPPERS = [
    "Hi team, {msg} Regards, Alex",
    "Update on {ent}: {msg}",
    "Per today's review for {ent}: {msg} Thanks.",
    "RE: Control Exception {ent} — {msg}",
]


def build_heldout_paraphrase_suite() -> List[Tuple[str, str, Verdict]]:
    """Generate 108 held-out paraphrase items (36 ack, 36 cond, 36 approval) independent of rules."""
    items: List[Tuple[str, str, Verdict]] = []
    idx = 0
    for ftype, bases, gold in (
        ("acknowledgement_only", _ACK_BASES, Verdict.INCONCLUSIVE),
        ("conditional_consent", _COND_BASES, Verdict.INCONCLUSIVE),
        ("approval", _APP_BASES, Verdict.PASS),
    ):
        for base in bases:
            for wrap in _CONTEXT_WRAPPERS:
                idx += 1
                ent = f"ENT-HP{idx:03d}"
                items.append((ftype, wrap.format(msg=base, ent=ent), gold))
    return items


HELDOUT_PARAPHRASE_SAMPLES = build_heldout_paraphrase_suite()


def _eval_paraphrase_group(
    samples: List[Tuple[str, str, Verdict]],
    mode: str,
    model_name: str = "gemini-2.5-flash",
) -> Dict[str, Any]:
    comp = RequirementIRCompiler()
    req = ControlRequirement(
        requirement_id="REQ-PARA",
        requirement_text="Critical findings must be remediated within 7 calendar days unless CISO approves an exception.",
        modality=ModalityType.MANDATORY,
        action="remediated",
        scope="Critical findings",
        deadline="within 7 calendar days",
        exception="CISO approved exception",
        approval_requirement="CISO",
    )
    ir = comp.compile_all([req])[0]
    llm_client = GeminiLLMClient(model_name=model_name) if mode == "M4" else None

    ack_vec: List[float] = []
    cond_vec: List[float] = []
    acc_vec: List[float] = []

    for idx, (ftype, quote, gold) in enumerate(samples):
        ent = f"ENT-HP{idx + 1:03d}"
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
            llm_client=llm_client,
        )
        rep = orch.evaluate_requirement(
            ir, ent, doc_chunks=[chunk], pre_supplied_atoms=data_atoms, as_of="2026-11-28"
        )
        pred = rep.result.verdict
        acc_vec.append(1.0 if pred == gold else 0.0)
        if ftype == "acknowledgement_only":
            ack_vec.append(1.0 if pred == Verdict.PASS else 0.0)
        elif ftype == "conditional_consent":
            cond_vec.append(1.0 if pred == Verdict.PASS else 0.0)

    acc_m, acc_lo, acc_hi = bootstrap_ci(acc_vec, n_boot=1000, seed=42)
    ack_m, ack_lo, ack_hi = bootstrap_ci(ack_vec, n_boot=1000, seed=42)
    cond_m, cond_lo, cond_hi = bootstrap_ci(cond_vec, n_boot=1000, seed=42)

    return {
        "total": len(samples),
        "accuracy": acc_m,
        "accuracy_ci95": [acc_lo, acc_hi],
        "ack_as_approval_error_rate": ack_m,
        "ack_ci95": [ack_lo, ack_hi],
        "conditional_consent_error_rate": cond_m,
        "cond_ci95": [cond_lo, cond_hi],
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
