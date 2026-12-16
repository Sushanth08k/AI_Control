"""Add synthetic records to bank_core.db and bank_archive.db.

    python -m bench.add_sample_records            # back up, insert, write the batch log
    python -m bench.build_demo_datasets --add-documented-findings   # then refresh the demo copies

The original rows are not changed. All inserted rows are fictional. Running the
script again inserts nothing, because every row is keyed by a fixed identifier.

What is added
-------------
bank_core.source_transactions   +46  TXN-171842..TXN-171887 (54 -> 100 rows)
bank_core.db_vulnerabilities    +18  VULN-013..VULN-030      (12 -> 30 rows)
bank_core.legal_holds           +2   LH-883 (released), LH-884 (active)
bank_core.transactions          +72  txn_id 1201..1272, the source rows of the batches below
bank_archive.transactions_archive +70  four archival batches ARC-2026-038/039/040/042

bank_archive.archive_transactions stays empty: bench/sql_verdicts_30.py simulates
that archive itself and refuses to run when the table has rows.

The archival batches use ARC-YYYY-NNN identifiers, which the SchemaBinder maps
to transactions_archive.archive_run_id. The single existing batch id
(run-wizard-78484416) has no supported type, so before this change the app had no
archival batch in the database to evaluate.

Batch design (assessment date 2026-11-28, seven-year retention)
  ARC-2026-038  24 records, 2018-12 .. 2019-02, archived 2026-08-31, all older than 7 years
  ARC-2026-039  24 records, 2019-03 .. 2019-05, archived 2026-09-30, all older than 7 years
  ARC-2026-040  10 records, 2019-06 .. 2019-08, archived 2026-10-30, all older than 7 years
  ARC-2026-041 is deliberately NOT added. The evidence bundle (DA-02..DA-06) documents it
               with no database row, and tests/evaluation/test_step3_acceptance.py relies on
               that to exercise the "no matching row" path.
  ARC-2026-042  12 records, 2020-06 .. 2020-12, archived 2026-11-20, younger than 7 years
               (run manually with the age filter disabled; a deliberate exception case)
ACC-001004 records in each window stay in transactions only (legal hold LH-882).

The script also writes DA-08_archival_batch_history.log to the data archival
evidence folder: the execution log of batches 038, 039, 040 and 042. *.log files
are git-ignored, so this script is how the log is reproduced.

row_hash for new rows is SHA-256 of
"txn_id|account_id|txn_date|amount|currency|channel|narrative" (the formula of the
original rows is not recorded anywhere in the repository).
"""
from __future__ import annotations

import argparse
import hashlib
import random
import shutil
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "bank_core.db"
ARCHIVE = ROOT / "bank_archive.db"
LOG = ROOT / "ai_controls_unstructured_sample_evidence" / "data_archival" / "DA-08_archival_batch_history.log"

CUSTOMERS = [
    "Orion BioTech", "GlobalTech Inc", "Pinnacle Retail", "Delta Aviation", "Eagle Industrial",
    "Cascade Robotics", "Sterling Capital", "Pioneer Energy", "Nexus Financial", "Apex Logistics",
    "Summit Healthcare", "Atlas Security", "Beacon Media Corp", "Vanguard Dynamics", "Quantum Holdings",
    "Horizon Solar LLC", "Titan Manufacturing", "Crestline Maritime", "Zenith Telecom", "Aura Pharmaceuticals",
    "Solaria Energy", "Prime Freight LLC", "Echelon Financial", "Cobalt Mining Corp", "Vertex Software",
    "Omni Distribution", "Synergy Consulting", "Borealis Aerospace", "Nova Petrochemicals", "Kestrel Analytics",
    "Silverline Rail", "Aegis Defense Systems", "Meridian Foods", "Harbor Point Realty", "Lumen Optics",
]
DOC_KINDS = ["KYC", "TAX", "INV", "WIRE", "CORR"]

# --------------------------------------------------------------------------------------
# source_transactions: (date, account, type, legal_hold, ticket?, investigation, doc_ref?)
# --------------------------------------------------------------------------------------
# Old, eligible for archival (no hold, investigation NONE or RESOLVED). Two lack a document
# reference, which the "document reference before archival" rule reports.
ELIGIBLE = [
    ("2016-03-14", "ACC-001001", "WIRE", "NONE", True), ("2016-07-22", "ACC-001002", "ACH", "NONE", True),
    ("2016-11-03", "ACC-001003", "CHECK", "RESOLVED", True), ("2017-01-19", "ACC-001001", "WIRE", "NONE", True),
    ("2017-04-08", "ACC-001002", "ACH", "NONE", True), ("2017-06-30", "ACC-001003", "WIRE", "NONE", False),
    ("2017-09-12", "ACC-001001", "ACH", "NONE", True), ("2017-12-01", "ACC-001003", "WIRE", "RESOLVED", True),
    ("2018-01-25", "ACC-001002", "CHECK", "NONE", True), ("2018-03-17", "ACC-001001", "WIRE", "NONE", True),
    ("2018-05-29", "ACC-001003", "ACH", "NONE", True), ("2018-07-11", "ACC-001002", "WIRE", "NONE", True),
    ("2018-09-04", "ACC-001001", "WIRE", "RESOLVED", True), ("2018-10-26", "ACC-001003", "ACH", "NONE", True),
    ("2018-12-18", "ACC-001002", "WIRE", "NONE", True), ("2019-02-07", "ACC-001001", "CHECK", "NONE", True),
    ("2019-03-28", "ACC-001003", "WIRE", "NONE", False), ("2019-05-15", "ACC-001002", "ACH", "NONE", True),
    ("2019-06-21", "ACC-001001", "WIRE", "RESOLVED", True), ("2019-08-09", "ACC-001003", "ACH", "NONE", True),
    ("2019-09-30", "ACC-001002", "WIRE", "NONE", True), ("2019-10-22", "ACC-001001", "WIRE", "NONE", True),
]
# Legal hold (ACC-001004 under LH-882, ACC-001005 under LH-884); one hold lacks a ticket.
HELD = [
    ("2017-05-16", "ACC-001004", "WIRE", True), ("2018-08-23", "ACC-001005", "ACH", True),
    ("2019-01-14", "ACC-001005", "WIRE", True), ("2019-04-02", "ACC-001004", "CHECK", False),
]
# Active investigations; one lacks a support ticket.
INVESTIGATED = [
    ("2018-06-05", "ACC-001003", "WIRE", True), ("2020-02-17", "ACC-001001", "ACH", True),
    ("2022-09-08", "ACC-001002", "WIRE", False),
]
# Younger than seven years.
RECENT = [
    "2020-01-09", "2020-04-27", "2020-08-14", "2020-11-30", "2021-02-22", "2021-06-10", "2021-09-29",
    "2022-01-18", "2022-05-06", "2022-10-13", "2023-03-02", "2023-07-24", "2023-12-11", "2024-04-30",
    "2025-02-03", "2025-09-15", "2026-03-20",
]

# --------------------------------------------------------------------------------------
# db_vulnerabilities. Dates are chosen against the 2026-11-28 assessment date used by the
# app and the 2026-12-15 date used by bench/sql_verdicts*.py.
# --------------------------------------------------------------------------------------
T1, T2, T3 = "Tier 1 (Core Banking / Payments)", "Tier 2 (Operational DB)", "Tier 3 (Reporting Replica)"
# id, database, cve, severity, discovered, status, patched, cvss, description, tier, kev, epss,
# exception_status, exception_id, reason, approver, expires, compensating, verified, evidence
VULNS = [
    ("VULN-013", "payments-db", "CVE-2026-5301", "CRITICAL", "2026-11-02", "PATCHED", "2026-11-06", 9.4,
     "Heap overflow in wire-format decoder", T1, 0, 0.31, "NONE", None, None, None, None, None, 1,
     "SCAN-VERIFY-5301: Rescan clean after v15.6 upgrade"),
    ("VULN-014", "core_banking_sim", "CVE-2026-5317", "CRITICAL", "2026-10-20", "PATCHED", "2026-11-03", 9.0,
     "Unauthenticated admin endpoint in batch scheduler", T1, 0, 0.22, "NONE", None, None, None, None, None, 1,
     "SCAN-VERIFY-5317: Endpoint removed; rescan clean"),
    ("VULN-015", "auth-db", "CVE-2026-5402", "CRITICAL", "2026-11-24", "OPEN", None, 9.3,
     "Signature bypass in token validation library", T1, 0, 0.18, "NONE", None, None, None, None, None, 0, None),
    ("VULN-016", "customer-data-store", "CVE-2026-5188", "CRITICAL", "2026-10-10", "OPEN", None, 9.1,
     "Key disclosure in backup encryption module", T2, 0, 0.09, "APPROVED", "EXC-2026-0051",
     "Vendor fix requires storage firmware upgrade scheduled for January", "ciso_approval_board", "2027-01-31",
     "Backup volumes re-keyed and access restricted to break-glass role", 0, None),
    ("VULN-017", "vuln_target", "CVE-2026-4977", "CRITICAL", "2026-09-01", "OPEN", None, 9.5,
     "Command injection in maintenance console", T1, 1, 0.58, "APPROVED", "EXC-2026-0038",
     "Console replacement project in flight", "ciso_approval_board", "2026-10-31",
     "Console reachable only from jump host", 0, None),
    ("VULN-018", "payments-db", "CVE-2026-4630", "HIGH", "2026-10-01", "PATCHED", "2026-10-22", 8.2,
     "Privilege escalation through stored procedure", T1, 0, 0.07, "NONE", None, None, None, None, None, 1,
     "SCAN-VERIFY-4630: Patch level confirmed by authenticated scan"),
    ("VULN-019", "customer-data-store", "CVE-2026-4512", "HIGH", "2026-09-15", "PATCHED", "2026-11-02", 7.9,
     "Path traversal in export service", T2, 0, 0.06, "NONE", None, None, None, None, None, 1,
     "SCAN-VERIFY-4512: Rescan clean"),
    ("VULN-020", "auth-db", "CVE-2026-5260", "HIGH", "2026-11-10", "IN_PROGRESS", None, 7.6,
     "Session fixation in SSO connector", T1, 0, 0.05, "NONE", None, None, None, None, None, 0, None),
    ("VULN-021", "core_banking_sim", "CVE-2026-4391", "HIGH", "2026-09-20", "OPEN", None, 8.0,
     "XML external entity processing in statement importer", T1, 0, 0.11, "NONE", None, None, None, None, None,
     0, None),
    ("VULN-022", "reporting-replica", "CVE-2026-4744", "HIGH", "2026-10-05", "CLOSED", "2026-10-25", 7.3,
     "Unencrypted replication channel", T3, 0, 0.03, "NONE", None, None, None, None, None, 0, None),
    ("VULN-023", "payments-db", "CVE-2026-3920", "MEDIUM", "2026-09-01", "PATCHED", "2026-10-15", 6.1,
     "Verbose error messages disclose schema names", T1, 0, 0.02, "NONE", None, None, None, None, None, 1,
     "SCAN-VERIFY-3920: Error handling patch verified"),
    ("VULN-024", "vuln_target", "CVE-2026-3655", "MEDIUM", "2026-08-01", "IN_PROGRESS", None, 5.4,
     "Weak TLS cipher suites enabled", T2, 0, 0.02, "NONE", None, None, None, None, None, 0, None),
    ("VULN-025", "customer-data-store", "CVE-2026-5233", "MEDIUM", "2026-10-28", "OPEN", None, 5.9,
     "Missing rate limit on lookup API", T2, 0, 0.04, "NONE", None, None, None, None, None, 0, None),
    ("VULN-026", "reporting-replica", "CVE-2026-3301", "LOW", "2026-07-15", "OPEN", None, 3.4,
     "Banner discloses database build number", T3, 0, 0.01, "NONE", None, None, None, None, None, 0, None),
    ("VULN-027", "core_banking_sim", "CVE-2026-4102", "LOW", "2026-09-10", "PATCHED", "2026-10-30", 2.9,
     "Predictable temporary file names", T1, 0, 0.01, "NONE", None, None, None, None, None, 1,
     "SCAN-VERIFY-4102: Configuration change verified"),
    ("VULN-028", "auth-db", "CVE-2026-4866", "HIGH", "2026-10-15", "OPEN", None, 8.6,
     "Password reset token not invalidated after use", T1, 0, 0.12, "PENDING", "EXC-2026-0056",
     "Awaiting vendor guidance", None, None, None, 0, None),
    ("VULN-029", "payments-db", "CVE-2026-5377", "CRITICAL", "2026-11-12", "PATCHED", "2026-11-16", 9.8,
     "Remote code execution in replication listener", T1, 1, 0.81, "NONE", None, None, None, None, None, 1,
     "SCAN-VERIFY-5377: Emergency patch verified by rescan"),
    ("VULN-030", "payments-db", "CVE-2026-4219", "MEDIUM", "2026-11-01", "CLOSED", "2026-11-20", 7.2,
     "Audit trigger can be disabled by schema owner", T1, 0, 0.03, "NONE", None, None, None, None, None, 1,
     "SCAN-VERIFY-4219: Trigger ownership moved to security role"),
]

LEGAL_HOLDS = [
    ("LH-883", "ACC-001002", "Customer dispute DSP-2025-031 (released after settlement)", 0, "2025-03-02T09:30:00Z"),
    ("LH-884", "ACC-001005", "Tax authority information request TAX-2026-09", 1, "2026-06-10T14:00:00Z"),
]

# --------------------------------------------------------------------------------------
# Archival batches: id, first date, last date, records archived, held records excluded,
# archived_at
# --------------------------------------------------------------------------------------
BATCHES = [
    ("ARC-2026-038", "2018-12-10", "2019-02-28", 24, 1, "2026-08-31T22:15:00+00:00"),
    ("ARC-2026-039", "2019-03-01", "2019-05-31", 24, 1, "2026-09-30T22:15:00+00:00"),
    ("ARC-2026-040", "2019-06-01", "2019-08-15", 10, 0, "2026-10-30T22:15:00+00:00"),
    ("ARC-2026-042", "2020-06-01", "2020-12-15", 12, 0, "2026-11-20T16:40:00+00:00"),
]
FIRST_TXN_ID = 1201


def row_hash(txn_id, account, date, amount, currency, channel, narrative) -> str:
    text = "|".join(str(v) for v in (txn_id, account, date, amount, currency, channel, narrative))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def source_rows():
    rng = random.Random(171842)
    rows, n = [], 171842

    def add(date, account, ttype, hold, ticket, investigation, doc):
        nonlocal n
        year = date[:4]
        rows.append((
            f"TXN-{n}", account, rng.choice(CUSTOMERS), date, round(rng.uniform(8000, 99000), 2), ttype,
            hold, f"TKT-{year}-{rng.randint(1000, 9999)}" if ticket else None, investigation,
            f"DOC-{rng.choice(DOC_KINDS)}-{rng.randint(1000, 9999)}" if doc else None, "ACTIVE",
        ))
        n += 1

    for date, account, ttype, inv, doc in ELIGIBLE:
        add(date, account, ttype, 0, rng.random() < 0.5, inv, doc)
    for date, account, ttype, ticket in HELD:
        add(date, account, ttype, 1, ticket, "NONE", True)
    for date, account, ttype, ticket in INVESTIGATED:
        add(date, account, ttype, 0, ticket, "ACTIVE", True)
    for i, date in enumerate(RECENT):
        add(date, f"ACC-00100{1 + i % 5}", ("WIRE", "ACH", "CHECK")[i % 3], 0, i % 2 == 0, "NONE", True)
    return rows


def batch_rows():
    """Source transactions for the batches, and the archive copies of the non-held ones."""
    rng = random.Random(2026038)
    txns, archived, txn_id = [], [], FIRST_TXN_ID
    for batch, first, last, count, held, archived_at in BATCHES:
        start = datetime.fromisoformat(first).replace(tzinfo=timezone.utc)
        span = (datetime.fromisoformat(last) - datetime.fromisoformat(first)).total_seconds()
        total = count + held
        for i in range(total):
            when = start + timedelta(seconds=span * i / max(total - 1, 1)) + timedelta(hours=rng.randint(8, 17))
            is_held = i in _held_slots(total, held)
            account = "ACC-001004" if is_held else f"ACC-00100{1 + i % 3}"
            amount = round(rng.uniform(50, 2100), 2)
            channel = "online" if i % 4 else "mobile"
            narrative = f"Settlement Batch Wire #{txn_id:05d}"
            date = when.isoformat(timespec="seconds")
            digest = row_hash(txn_id, account, date, amount, "USD", channel, narrative)
            txns.append((txn_id, account, date, amount, "USD", channel, narrative, digest))
            if not is_held:
                archived.append((txn_id, account, date, amount, "USD", channel, narrative, digest, archived_at, batch))
            txn_id += 1
    return txns, archived


def _held_slots(total: int, held: int) -> set:
    return {round((k + 1) * total / (held + 1)) for k in range(held)}


def write_log(archived) -> None:
    by_batch = {}
    for row in archived:
        by_batch.setdefault(row[9], []).append(row)
    lines = ["SYNTHETIC SAMPLE — FOR RESEARCH AND TESTING ONLY"]
    for batch, first, last, count, held, archived_at in BATCHES:
        rows = by_batch[batch]
        run = datetime.fromisoformat(archived_at)
        t = lambda minutes: (run - timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%SZ")
        oldest, youngest = min(r[2] for r in rows)[:10], max(r[2] for r in rows)[:10]
        lines.append(f"{t(14)} INFO batch={batch} event=selection_started source=CoreLedger")
        if batch == "ARC-2026-042":
            lines += [
                f"{t(13)} WARN batch={batch} age_filter=disabled operator=manual_run ticket=CHG-2026-1187",
                f"{t(12)} INFO batch={batch} eligible_records={len(rows)} oldest_record={oldest} youngest_record={youngest}",
                f"{t(9)} INFO batch={batch} transfer_started destination=ArchiveStore",
                f"{t(4)} INFO batch={batch} transferred_records={len(rows)}",
                f"{t(3)} INFO batch={batch} checksum_job=CHK-{run:%m%d} checksum_matches={len(rows)} checksum_mismatches=0",
                f"{t(0)} WARN batch={batch} status=completed_with_warnings note=records_younger_than_seven_years",
            ]
            continue
        lines += [
            f"{t(13)} INFO batch={batch} eligible_records={len(rows)} oldest_record={oldest} youngest_record={youngest}",
            f"{t(12)} INFO batch={batch} retention_check=passed retained_years_min=7 records_checked={len(rows)}",
        ]
        if held:
            lines.append(f"{t(11)} WARN batch={batch} excluded_records={held} reason=legal_hold hold_id=LH-882")
        lines += [
            f"{t(9)} INFO batch={batch} transfer_started destination=ArchiveStore",
            f"{t(4)} INFO batch={batch} transferred_records={len(rows)}",
            f"{t(3)} INFO batch={batch} checksum_job=CHK-{run:%m%d} checksum_matches={len(rows)} checksum_mismatches=0",
            f"{t(0)} INFO batch={batch} status=completed",
        ]
    LOG.write_text("\n".join(lines) + "\n", encoding="utf-8")


def insert(con, table, rows, key):
    cols = [r[1] for r in con.execute(f'PRAGMA table_info("{table}")')]
    have = {r[0] for r in con.execute(f'SELECT "{key}" FROM "{table}"')}
    new = [r for r in rows if r[0] not in have]
    width = len(rows[0]) if rows else 0
    con.executemany(
        f'INSERT INTO "{table}" ({", ".join(cols[:width])}) VALUES ({", ".join("?" * width)})', new)
    return len(new)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backup-dir", default=str(ROOT / "output" / "db_backup_before_sample_records"))
    args = parser.parse_args()

    backup = Path(args.backup_dir)
    if not backup.exists():
        backup.mkdir(parents=True)
        for path in (CORE, ARCHIVE):
            shutil.copy2(path, backup / path.name)
        print(f"backed up originals to {backup}")

    txns, archived = batch_rows()
    core = sqlite3.connect(CORE)
    try:
        with core:
            counts = {
                "source_transactions": insert(core, "source_transactions", source_rows(), "transaction_id"),
                "db_vulnerabilities": insert(core, "db_vulnerabilities", VULNS, "vulnerability_id"),
                "legal_holds": insert(core, "legal_holds", LEGAL_HOLDS, "hold_id"),
                "transactions": insert(core, "transactions", txns, "txn_id"),
            }
    finally:
        core.close()
    arc = sqlite3.connect(ARCHIVE)
    try:
        with arc:
            counts["transactions_archive"] = insert(arc, "transactions_archive", archived, "txn_id")
    finally:
        arc.close()
    write_log(archived)
    print("inserted:", counts)
    print(f"wrote {LOG.relative_to(ROOT)}")
    print("next: python -m bench.build_demo_datasets --add-documented-findings")


if __name__ == "__main__":
    main()
