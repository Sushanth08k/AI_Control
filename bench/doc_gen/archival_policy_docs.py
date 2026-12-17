"""Generate four synthetic Data Archival control documents for the demo.

    python -m bench.doc_gen.archival_policy_docs [v1.3 ...]   (optional: only files whose path contains a word)

Writes to datasets/demo/policies/:

  standalone/POL-DATA-021_Transaction_Record_Retention_and_Archival_Policy.pdf
  standalone/STD-DATA-024_Legal_Hold_and_Disposition_Control_Standard.docx
  multi_doc/POL-DATA-030_Archive_Integrity_Policy.pdf
  multi_doc/PRC-DATA-031_Archive_Batch_Verification_Procedure.docx
  versions/POL-DATA-021_Transaction_Record_Retention_and_Archival_Policy_v1.3.pdf

The two multi_doc files are meant to be uploaded together. Each is complete on its own
(the pipeline never lends an actor, deadline or exception from one file to another);
the procedure implements the policy, refers to it by ID and adds the operational
detail and the emergency-run exception.

The text is written for this repository's pipeline:
* quantities that evaluation needs (retention periods, frequencies, deadlines) sit in the
  same sentence as their obligation;
* actors, legal-hold exceptions, approvals and definitions are spread over other sections
  and paragraphs, for the cross-section pass to reconnect (inferred actors are flagged for
  review by design);
* roles are written as one "X is responsible for <doing> Y" sentence per duty, and
  background prose avoids present-tense duty statements, which the extractor would read
  as obligations of unknown modality.

PDFs are laid out with the Base-14 Helvetica fonts, which have no ligatures, so the
extracted text keeps "fi"/"ff" as plain letters ("five business days" stays parseable).

The organization (Northstar Financial Services), systems (CoreLedger, ArchiveStore) and
people are the fictional ones of the evidence bundle in ai_controls_unstructured_sample_evidence/.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Union

import pymupdf
from docx import Document
from docx.shared import Pt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "datasets" / "demo" / "policies"
DISCLAIMER = ("SYNTHETIC SAMPLE: all organizations, people, systems and identifiers in this document are "
              "fictional. It was written to test control extraction and evaluation.")

# A document is a title, a metadata line and a list of blocks:
#   ("h", "3. Heading")            section heading
#   ("p", "paragraph text")        paragraph
#   ("table", [[header...], [row...], ...])   (DOCX only)
Block = Tuple[str, Union[str, List[List[str]]]]
Doc = Tuple[str, str, List[Block]]

POL_021: Doc = (
    "Transaction Record Retention and Archival Policy",
    "Northstar Financial Services | Policy ID: POL-DATA-021 | Version 1.2 | Effective 15 January 2026 | "
    "Owner: Head of Records Management",
    [
        ("h", "1. Why this policy exists"),
        ("p", "Northstar books every customer payment, transfer and card settlement in CoreLedger. Those records "
              "have to be available to customers, auditors and regulators for many years, but keeping them in the "
              "live ledger indefinitely raises storage cost and widens the exposure of customer data. This policy "
              "sets how long transaction records are kept, when they leave CoreLedger for the ArchiveStore "
              "repository and what has to happen before anything is deleted."),
        ("p", "The policy covers transaction records created by every business line that posts to CoreLedger, "
              "including records migrated from the legacy PayTrack platform in 2019. Paper vouchers fall under the "
              "Branch Records Standard and are out of scope here."),
        ("h", "2. Roles"),
        ("p", "The Records Owner of each business line is responsible for keeping "
              "the business line's transaction records for the full retention period. The Records Owner is "
              "responsible for raising disposition requests."),
        ("p", "The Archive Operations Team is responsible for running archival batches. The Archive Operations Team "
              "is responsible for keeping the batch run log. The Compliance Reviewer is responsible for checking "
              "disposition requests against this policy. Legal Counsel is responsible for issuing legal holds."),
        ("h", "3. How long transaction records are kept"),
        ("p", "Most use of transaction data happens in the first year, for servicing and disputes. Later use is "
              "mainly for audits, tax queries and regulatory requests. For this reason the retention period is "
              "counted from the transaction date and not from the date the account is closed."),
        ("p", "Customer transaction records must be retained for seven years from the transaction date. Where a "
              "record falls under more than one retention rule, the longest period applies. Archived transaction "
              "records must be retained in ArchiveStore for at least seven years from the transaction date. Moving "
              "a record to the archive does not shorten its retention."),
        ("h", "4. Moving records to the archive"),
        ("p", "Records leave CoreLedger in monthly batches rather than one at a time. Each batch carries a number "
              "of the form ARC-YYYY-NNN, and the same number appears in the batch run log, the archive manifest "
              "and any disposition request for that batch."),
        ("p", "The Archive Operations Team must run one archival batch each month. A transaction record must not be "
              "archived before the seventh anniversary of its transaction date. The Archive Operations Team must "
              "record each archival batch in the batch run log with its batch number, record count and checksum "
              "result."),
        ("h", "5. Legal holds"),
        ("p", "A legal hold covers every record on the account, whatever its age. Holds are placed when litigation, "
              "a subpoena or a regulatory inquiry is expected, and they end only when Legal Counsel releases them "
              "in writing."),
        ("p", "Records on an account under an active legal hold must not be archived or destroyed, even when their "
              "retention period has ended. The Archive Operations Team must exclude held records from every "
              "archival batch and must record the number excluded in the batch run log."),
        ("h", "6. Checking each batch"),
        ("p", "A batch is complete when ArchiveStore holds the same number of records that were selected from "
              "CoreLedger and the SHA-256 checksum of every archived record matches its source. An archival batch "
              "with a count or checksum mismatch must be treated as failed. A failed archival batch must be "
              "investigated by the Archive Operations Team within five business days."),
        ("h", "7. Deleting records from CoreLedger"),
        ("p", "Removing a transaction record from CoreLedger after it has been archived is a disposition. Held "
              "records are never eligible for disposition (see Section 5)."),
        ("p", "Disposition of archived transaction records must be approved by the Records Owner and the Compliance "
              "Reviewer before any record is deleted from CoreLedger. The requester of a disposition must not "
              "approve their own request."),
        ("h", "8. Exceptions"),
        ("p", "The Head of Records Management may approve an exception to the monthly timing in Section 4 for a "
              "single archival batch. The Head of Records Management must record the batch number, the reason and "
              "an expiry date for each exception. No exception can shorten the seven-year retention period."),
    ],
)

STD_024: Doc = (
    "Legal Hold and Disposition Control Standard",
    "Northstar Financial Services | Standard ID: STD-DATA-024 | Version 2.0 | Effective 1 March 2026 | "
    "Supports POL-DATA-021",
    [
        ("h", "1. Purpose"),
        ("p", "This standard covers legal holds on customer accounts and the deletion of archived records at the "
              "end of their retention period. It applies to customer transaction records in CoreLedger "
              "and to their copies in ArchiveStore."),
        ("p", "The 2025 internal audit reported two findings in this area. In one case the requester of a disposition "
              "was also its approver. In the other, an archival batch contained records from an account under "
              "subpoena. The controls below respond to those findings."),
        ("h", "2. Terms used"),
        ("p", "A legal hold is an instruction from Legal Counsel that suspends archival and deletion for every "
              "record on an account. A disposition request asks for archived records to be deleted from CoreLedger "
              "once their retention period has ended. An archival batch is the monthly transfer of records from "
              "CoreLedger to ArchiveStore, identified by its ARC number."),
        ("h", "3. Who does what"),
        ("p", "Legal Counsel is responsible for issuing legal holds. Legal Counsel is responsible for releasing "
              "legal holds. The Records Owner is responsible for keeping customer transaction records for the full "
              "retention period. The Archive Operations Team is responsible for applying legal holds to archival "
              "batches. The Compliance Reviewer is responsible for deciding disposition requests."),
        ("h", "4. Placing and keeping a legal hold"),
        ("p", "Legal Counsel must record every legal hold in the legal hold register with the account, the reason "
              "and the date the hold was placed. Legal Counsel must review each active legal hold every quarter."),
        ("p", "Holds sometimes arrive after the account's records have already been archived. Archived records on "
              "an account under an active legal hold must not be destroyed until Legal Counsel releases the hold."),
        ("h", "5. Keeping held records out of archival batches"),
        ("p", "Before each archival batch is transferred, the Archive Operations Team must check every selected "
              "record against the legal hold register. Records on an account under an active legal hold must be "
              "excluded from the archival batch."),
        ("p", "A record released from hold must be included in the next archival batch once it has completed its "
              "retention period."),
        ("h", "6. Retention while on hold"),
        ("p", "Customer transaction records must be retained for seven years from the transaction date. A legal "
              "hold can extend this period but never shortens it."),
        ("h", "7. Disposition requests and approvals"),
        ("p", "The Records Owner must raise a disposition request for each archival batch whose records have "
              "completed the retention period. The request lists the batch number, the record count and the result "
              "of the legal hold check."),
        ("p", "Each disposition request must be approved by the Compliance Reviewer before any record is deleted. "
              "The Compliance Reviewer must not approve a disposition request that they raised. An acknowledgement, "
              "or a reply saying that the request is under review, does not count as an approval."),
        ("h", "8. Control checks"),
        ("p", "The table lists what the Compliance Reviewer looks at when reviewing archival batches."),
        ("table", [
            ["Check", "What is compared", "Expected result"],
            ["Hold exclusion", "Batch records against the legal hold register", "No held record in any batch"],
            ["Approval", "Disposition request against its approvals", "Approver differs from requester"],
            ["Retention age", "Transaction date against the deletion date", "At least seven years"],
        ]),
    ],
)

POL_030: Doc = (
    "Archive Integrity Policy",
    "Northstar Financial Services | Policy ID: POL-DATA-030 | Version 1.0 | Effective 1 July 2026 | "
    "Read with PRC-DATA-031",
    [
        ("h", "1. Purpose"),
        ("p", "Once a transaction record has been removed from CoreLedger, its copy in ArchiveStore is the only one "
              "left. The archive therefore has to stay complete, unchanged and readable for as long as the record "
              "is kept. This policy states the integrity outcomes Northstar expects. The Archive Batch Verification "
              "Procedure (PRC-DATA-031) describes how they are achieved."),
        ("h", "2. Accountability"),
        ("p", "The Head of Records Management owns this policy. The Archive Operations Team is responsible for "
              "verifying archival batches. Information Security is responsible for monitoring the integrity of "
              "ArchiveStore."),
        ("h", "3. Complete transfer"),
        ("p", "Archival batches must be run on the monthly archival schedule. The Archive Operations Team must transfer every record "
              "selected for an archival batch. Incomplete batch: an archival batch for which ArchiveStore does not "
              "hold exactly the records selected for it."),
        ("p", "An incomplete archival batch must not be released for disposition."),
        ("h", "4. Unchanged records"),
        ("p", "An archived record counts as unchanged when its SHA-256 checksum, calculated at transfer, still "
              "matches the value in the archive manifest. Archived transaction records must not be altered after "
              "transfer. Information Security must run integrity monitoring of ArchiveStore every month."),
        ("h", "5. Retention in the archive"),
        ("p", "Archived transaction records must be retained in ArchiveStore for seven years from the transaction "
              "date. Archived records under an active legal hold must be retained until the hold is released."),
        ("h", "6. Batch records"),
        ("p", "The batch run log is the record of what each archival batch did. The Archive Operations Team must "
              "provide the batch run log to internal audit on request."),
        ("h", "7. Exceptions"),
        ("p", "Exceptions to this policy must be approved by the Head of Records Management. Each exception names "
              "the archival batch, gives the reason and states when it expires."),
    ],
)

PRC_031: Doc = (
    "Archive Batch Verification Procedure",
    "Northstar Financial Services | Procedure ID: PRC-DATA-031 | Version 1.1 | Effective 1 July 2026 | "
    "Implements POL-DATA-030",
    [
        ("h", "1. Scope"),
        ("p", "This procedure applies to every monthly archival batch that moves transaction records from "
              "CoreLedger to ArchiveStore. It implements the Archive Integrity Policy (POL-DATA-030)."),
        ("h", "2. Before transfer"),
        ("p", "The batch starts with a selection of records from CoreLedger. The Archive Operations Team must "
              "record the selection count, the oldest and youngest transaction date and the batch number in the "
              "batch run log."),
        ("p", "Every selected record must be retained in CoreLedger for seven years from the transaction date before "
              "it is transferred. Selected records on an account under an active legal hold must be removed from the "
              "batch before transfer."),
        ("h", "3. Transfer and verification"),
        ("p", "After transfer, the Archive Operations Team must check the number of records in ArchiveStore against "
              "the selection count. The Archive Operations Team must verify the SHA-256 checksum of every archived "
              "record against the checksum calculated in CoreLedger."),
        ("p", "The Archive Operations Team must write the verification results to the batch run log on the day of "
              "the transfer."),
        ("h", "4. When verification fails"),
        ("p", "A mismatch in either the record count or a checksum means the batch has failed. The Archive "
              "Operations Team must open an incident for a failed archival batch within one business day. A failed "
              "archival batch must not be released for disposition until the incident is closed."),
        ("h", "5. Emergency runs"),
        ("p", "Under an approved emergency change, the Chief Data Officer may bypass the monthly archival schedule "
              "for a single run. The age check in Section 2 still applies to emergency runs."),
        ("h", "6. Records kept"),
        ("p", "The Archive Operations Team must store the batch run log, the archive manifest and the checksum report "
              "in the records repository. The Archive Operations Team should review the batch run log for warnings every "
              "month."),
    ],
)


# ------------------------------------------------------------------------------------------
# Writers
# ------------------------------------------------------------------------------------------
PAGE = pymupdf.paper_rect("a4")
MARGIN = 60
BODY, BODY_FONT, BOLD_FONT = 10.5, "helv", "hebo"


def _wrap(text: str, font: str, size: float, width: float) -> List[str]:
    lines, line = [], ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if line and pymupdf.get_text_length(candidate, fontname=font, fontsize=size) > width:
            lines.append(line)
            line = word
        else:
            line = candidate
    return lines + ([line] if line else [])


def write_pdf(path: Path, title: str, meta: str, blocks: List[Block]) -> int:
    """Flow paragraphs onto A4 pages, one text box per paragraph (one parser block each)."""
    doc = pymupdf.open()
    width = PAGE.width - 2 * MARGIN
    page, y = None, PAGE.height

    def place(text: str, font: str, size: float, gap_before: float, gap_after: float, keep: float = 0) -> None:
        nonlocal page, y
        lines = _wrap(text, font, size, width)
        height = len(lines) * size * 1.35 + 2
        if page is None or y + gap_before + height + keep > PAGE.height - MARGIN:
            page, y = doc.new_page(width=PAGE.width, height=PAGE.height), MARGIN
            gap_before = 0
        y += gap_before
        rect = pymupdf.Rect(MARGIN, y, MARGIN + width, y + height + size)
        left = page.insert_textbox(rect, "\n".join(lines), fontname=font, fontsize=size, lineheight=1.35)
        if left < 0:
            raise RuntimeError(f"text box overflow in {path.name}: {text[:40]!r}")
        y += height + gap_after

    place(title, BOLD_FONT, 16, 0, 4)
    place(meta, BODY_FONT, 8.5, 0, 10)
    for kind, body in blocks:
        if kind == "h":
            place(body, BOLD_FONT, 12, 8, 3, keep=3 * BODY * 1.35)  # keep a heading with its paragraph
        elif kind == "p":
            place(body, BODY_FONT, BODY, 0, 6)
        else:
            raise ValueError("tables are only supported in DOCX output")
    place(DISCLAIMER, BODY_FONT, 8.5, 10, 0)
    doc.set_metadata({"title": title, "author": "Northstar Financial Services (fictional)"})
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path, garbage=3, deflate=True)
    pages = doc.page_count
    doc.close()
    return pages


def write_docx(path: Path, title: str, meta: str, blocks: List[Block]) -> int:
    doc = Document()
    doc.styles["Normal"].font.size = Pt(10.5)
    doc.core_properties.title = title
    doc.core_properties.author = "Northstar Financial Services (fictional)"
    doc.add_heading(title, level=0)
    doc.add_paragraph(meta).runs[0].font.size = Pt(9)
    for kind, body in blocks:
        if kind == "h":
            doc.add_heading(body, level=1)
        elif kind == "p":
            doc.add_paragraph(body)
        else:
            table = doc.add_table(rows=len(body), cols=len(body[0]))
            table.style = "Table Grid"
            for r, row in enumerate(body):
                for c, value in enumerate(row):
                    table.cell(r, c).text = value
    doc.add_paragraph(DISCLAIMER).runs[0].font.size = Pt(9)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    return 0  # page count is decided by Word; main() reports a word-count estimate



def _revise(doc: Doc, meta: str, edits: List[Tuple[str, str]]) -> Doc:
    """A later version of ``doc``: new metadata line, each (old, new) text edit applied once."""
    title, _, blocks = doc
    out: List[Block] = []
    pending = list(edits)
    for kind, body in blocks:
        if isinstance(body, str):
            for old, new in list(pending):
                if old in body:
                    body = body.replace(old, new, 1)
                    pending.remove((old, new))
        out.append((kind, body))
    if pending:
        raise ValueError(f"edits not applied: {pending}")
    return title, meta, out


# Version 1.3 of POL-DATA-021, to demonstrate version tracking and the change report.
# One deadline changes, one requirement gains detail, one is removed and one is added.
POL_021_V13: Doc = _revise(
    POL_021,
    "Northstar Financial Services | Policy ID: POL-DATA-021 | Version 1.3 | Effective 1 September 2026 | "
    "Owner: Head of Records Management",
    [
        ("investigated by the Archive Operations Team within five business days.",
         "investigated by the Archive Operations Team within three business days. The Archive Operations Team "
         "must test the restoration of a sample of archived records each quarter."),
        ("with its batch number, record count and checksum result.",
         "with its batch number, record count, checksum result and the name of the operator who ran it."),
        (" The requester of a disposition must not approve their own request.", ""),
    ],
)

DOCUMENTS = [
    ("standalone/POL-DATA-021_Transaction_Record_Retention_and_Archival_Policy.pdf", POL_021, write_pdf),
    ("standalone/STD-DATA-024_Legal_Hold_and_Disposition_Control_Standard.docx", STD_024, write_docx),
    ("multi_doc/POL-DATA-030_Archive_Integrity_Policy.pdf", POL_030, write_pdf),
    ("multi_doc/PRC-DATA-031_Archive_Batch_Verification_Procedure.docx", PRC_031, write_docx),
    ("versions/POL-DATA-021_Transaction_Record_Retention_and_Archival_Policy_v1.3.pdf", POL_021_V13, write_pdf),
]


def main(argv: List[str] | None = None) -> None:
    """Write every document, or only those whose path contains one of the given words."""
    import sys
    only = sys.argv[1:] if argv is None else argv
    for rel, (title, meta, blocks), writer in DOCUMENTS:
        if only and not any(word in rel for word in only):
            continue
        path = OUT / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        pages = writer(path, title, meta, blocks)
        words = sum(len(b.split()) if isinstance(b, str) else sum(len(" ".join(r).split()) for r in b)
                    for _, b in blocks)
        size = f"{pages} page(s)" if pages else f"about {max(1, -(-words // 450))} page(s)"
        print(f"{path.relative_to(ROOT).as_posix()}: {size}, {words} words")


if __name__ == "__main__":
    main()
