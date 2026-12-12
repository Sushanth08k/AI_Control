from __future__ import annotations

import textwrap
import pymupdf

from src.models import DocumentStatus
from src.pipeline import ControlExtractionPipeline


def _build_pdf(title: str, subtitle: str, meta_rows: list[tuple[str, str]], sections: list[tuple[str, str]]) -> bytes:
    pdf = pymupdf.open()
    page = pdf.new_page()
    y = 40
    page.insert_text((50, y), title, fontsize=13)
    y += 16
    page.insert_text((50, y), subtitle, fontsize=9)
    y += 18
    for k, v in meta_rows:
        page.insert_text((50, y), f"{k}: {v}", fontsize=9)
        y += 13
    y += 6
    for heading, body in sections:
        if y > 760:
            page = pdf.new_page()
            y = 40
        page.insert_text((50, y), heading, fontsize=10)
        y += 14
        for para in body.split("\n"):
            for ln in textwrap.wrap(para, width=95):
                if y > 770:
                    page = pdf.new_page()
                    y = 40
                page.insert_text((55, y), ln, fontsize=8.5)
                y += 12
        y += 4
    data = pdf.tobytes()
    pdf.close()
    return data


def test_fin_txn_001_and_002_end_to_end_extraction():
    b1 = _build_pdf(
        "HIGH-VALUE TRANSACTION AUTHORIZATION",
        "Internal Control Standard | Finance Operations",
        [
            ("Control ID", "FIN-TXN-001"),
            ("Document type / family", "Internal Control Standard / Transaction Authorization"),
            ("Owner", "Finance Operations and Treasury"),
            ("Version / status", "1.0 / Active"),
            ("Effective date", "01-Jan-2026"),
            ("Applicable scope", "All posted customer transactions represented in the transaction register"),
        ],
        [
            ("1. Purpose and scope", "This control establishes a pre-execution authorization requirement for high-value transactions. It applies to every transaction record, regardless of payment channel (WIRE, ACH, or CHECK), where the recorded amount is denominated in the dataset's transaction currency."),
            ("2. Definitions", "High-Value Transaction (HVT): a transaction with amount greater than or equal to 50,000. The amount threshold is inclusive.\nExecution date: the transaction_date recorded for the transaction. A transaction below 50,000 is not an HVT under this control."),
            ("3. Mandatory requirement", "R1 — Prior approval: The responsible Finance Operations approver must approve every HVT before it is executed. The approval record must identify the transaction_id, approver, approval timestamp, and decision. The approval timestamp must be earlier than the transaction execution timestamp/date. A post-execution acknowledgement does not satisfy prior approval."),
            ("4. Exception", "An emergency exception is valid only when a designated Treasury Controller has issued a documented emergency authorization before execution. The exception record must identify the transaction_id, authorizer, reason, and timestamp. An exception does not waive the requirement to retain the approval or exception record."),
            ("5. Evidence and evaluation", "Use transaction_id, account_id, customer_name, transaction_date, amount, and transaction_type from the transaction register to identify and classify HVTs. Obtain the approval register or emergency-authorization log to test R1. PASS: every HVT has qualifying prior approval or a valid prior emergency authorization. FAIL: complete approval evidence shows an HVT was executed without either. INCONCLUSIVE: approval evidence is unavailable, incomplete, or its coverage is not confirmed. The transaction register alone identifies HVTs but cannot prove approval."),
            ("6. Relationship to other controls", "FIN-TXN-002 uses the HVT definition in this document. Apply this control's HVT classification before evaluating the additional channel-based review obligations in FIN-TXN-002. This control governs authorization; it does not replace post-transaction monitoring."),
        ],
    )
    b2 = _build_pdf(
        "CHANNEL-BASED TRANSACTION REVIEW",
        "Internal Control Standard | Transaction Monitoring",
        [
            ("Control ID", "FIN-TXN-002"),
            ("Document type / family", "Internal Control Standard / Payment Monitoring"),
            ("Owner", "Financial Crime and Transaction Monitoring"),
            ("Version / status", "1.0 / Active"),
            ("Effective date", "01-Jan-2026"),
            ("Applicable scope", "WIRE, ACH, and CHECK transactions in the transaction register"),
        ],
        [
            ("1. Purpose and scope", "This control requires timely post-transaction review of transactions meeting defined payment-channel thresholds. It supplements FIN-TXN-001 and uses the High-Value Transaction (HVT) definition established in FIN-TXN-001."),
            ("2. Channel thresholds", "A transaction is review-eligible when any of the following conditions is true: (a) it is a WIRE transaction with amount greater than or equal to 40,000; (b) it is an ACH transaction with amount greater than or equal to 50,000; or (c) it is a CHECK transaction with amount greater than or equal to 80,000. Channel values are case-insensitive. A transaction that meets more than one condition is reviewed once, not multiple times."),
            ("3. Mandatory requirement", "R1 — Timely review: Each review-eligible transaction must be reviewed by a Transaction Monitoring Analyst no later than two business days after transaction_date. The review log must record transaction_id, reviewer, review timestamp, outcome, and any escalation reference. The review must assess unusual amount and payment-channel risk. Transactions classified as HVT under FIN-TXN-001 remain subject to that document's prior-approval requirement; this review is an additional obligation, not an alternative."),
            ("4. Exception and escalation", "A documented system-outage exception may extend the review deadline only when the outage ticket identifies the affected period and the impacted transaction_ids. The review must then be completed within one business day after service restoration. A general outage notice without transaction-level linkage is insufficient. Suspected suspicious activity must be escalated under the applicable investigation procedure; escalation does not count as a completed review."),
            ("5. Evidence and evaluation", "Use transaction_id, transaction_date, amount, and transaction_type to identify eligible records and calculate the review deadline. Obtain the monitoring review log and, where applicable, the outage ticket and restoration timestamp. PASS: every eligible transaction has a qualifying review within the deadline or a valid outage extension. FAIL: complete review-log evidence establishes a missed deadline or an unreviewed eligible transaction. INCONCLUSIVE: review logs, business-day calendar, or source-coverage evidence are missing or incomplete. The transaction register alone cannot establish whether a review occurred."),
            ("6. Dependency", "This control depends on FIN-TXN-001 for the meaning and classification of HVT. The dependency does not change the channel thresholds above: WIRE, ACH, and CHECK eligibility is determined by the explicit thresholds in Section 2."),
        ],
    )

    res = ControlExtractionPipeline().run_bytes_batch([
        (b1, "FIN-TXN-001_High-Value_Transaction_Authorization.pdf"),
        (b2, "FIN-TXN-002_Channel-Based_Transaction_Review.pdf"),
    ])

    # 1. Metadata cleanly separated for both documents
    assert len(res.policy_metadata_list) == 2
    m1, m2 = res.policy_metadata_list
    assert m1.document_id == "FIN-TXN-001"
    assert m1.policy_type == "Internal Control Standard"
    assert m1.policy_category == "Transaction Authorization"
    assert m1.department == "Finance Operations and Treasury"
    assert m1.version == "1.0"
    assert m1.document_status == DocumentStatus.ACTIVE
    assert m1.effective_date == "01-Jan-2026"

    assert m2.document_id == "FIN-TXN-002"
    assert m2.policy_type == "Internal Control Standard"
    assert m2.policy_category == "Payment Monitoring"
    assert m2.department == "Financial Crime and Transaction Monitoring"
    assert m2.version == "1.0"
    assert m2.document_status == DocumentStatus.ACTIVE
    assert m2.effective_date == "01-Jan-2026"
    assert m2.applicable_scope == "WIRE, ACH, and CHECK transactions in the transaction register"

    # 2. No spurious R1 actor prefix, no false noun-list splitting, no review/exception as actor
    for r in res.requirements:
        assert not (r.actor or "").startswith("R1")
        assert r.action != "timestamp"
        assert r.actor not in ("review", "documented system-outage exception")

    # 3. Example B (timely review) and Example C (all 5 review-log fields preserved)
    timely = next(r for r in res.requirements if r.actor == "Transaction Monitoring Analyst")
    assert "two business days" in (timely.deadline or "")

    rec_req = next(r for r in res.requirements if r.action == "record" and "transaction_id" in (r.object or ""))
    for field in ("transaction_id", "reviewer", "review timestamp", "outcome", "escalation reference"):
        assert field in (rec_req.object or "").lower()

    # 4. No false deadline conflicts
    assert not any("Conflicting deadline" in rr for r in res.requirements for rr in r.review_reasons)

    # 5. Multi-document PDF page completeness
    assert res.metadata.completeness.pages_total == 2
    assert res.metadata.completeness.pages_processed == 2
