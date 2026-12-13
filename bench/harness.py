from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path
from typing import Dict, List

from bench.generator import GeneratedBenchmarkCase
from src.db_connector import BankDatabaseRegistry
from src.evaluation.binder import BindingResolution, ControlBinding, SchemaBinder
from src.evaluation.ir import RequirementIR
from src.file_connector import ExtractedContentUnit


class BenchmarkSchemaBinder(SchemaBinder):
    """SchemaBinder for materialized benchmark DBs including status/discovered_at/exception_expires_at."""

    def resolve(
        self,
        ir: RequirementIR,
        db_registry: BankDatabaseRegistry | None = None,
        entity_id: str | None = None,
    ) -> BindingResolution:
        req = ir.normalized.source_requirement
        text_low = " ".join(str(v or "") for v in (req.scope, req.object, req.action, req.requirement_text)).lower()
        selected = self._select_hint(text_low, "unknown")
        if selected is None:
            return super().resolve(ir, db_registry=db_registry, entity_id=entity_id)
        db_key, table_name, cols, pk, _ = selected
        allow = list(cols)
        for col in ("discovered_at", "status", "exception_expires_at"):
            if col not in allow:
                allow.append(col)
        b = ControlBinding(
            control_id=ir.requirement_id,
            db_key=db_key,
            target_tables=[table_name],
            allowlisted_columns=allow,
            entity_id_column=pk,
            entity_type="vulnerability" if table_name == "db_vulnerabilities" else "archival_batch",
            binding_reason="Benchmark schema binding.",
            confidence=0.95,
        )
        return BindingResolution(status="resolved", binding=b, entity_type=b.entity_type, reason=b.binding_reason)


def build_benchmark_db_registry(
    cases: List[GeneratedBenchmarkCase],
    db_dir: Path,
) -> BankDatabaseRegistry:
    """Materialize read-only SQLite DBs (bank_core.db, bank_archive.db) from benchmark cases."""
    db_dir.mkdir(parents=True, exist_ok=True)
    core_path = db_dir / "bank_core.db"
    arch_path = db_dir / "bank_archive.db"
    for p in (core_path, arch_path):
        if p.exists():
            p.unlink()

    core_conn = sqlite3.connect(str(core_path))
    core_conn.execute(
        """
        CREATE TABLE db_vulnerabilities (
            vulnerability_id TEXT PRIMARY KEY,
            severity TEXT,
            discovered_at TEXT,
            status TEXT,
            patched_at TEXT,
            exception_status TEXT,
            exception_id TEXT,
            exception_reason TEXT,
            exception_approved_by TEXT,
            exception_expires_at TEXT,
            compensating_control TEXT,
            remediation_verified INTEGER
        )
        """
    )
    core_conn.execute(
        """
        CREATE TABLE database_users (
            rolname TEXT PRIMARY KEY,
            rolsuper INTEGER,
            rolreplication INTEGER,
            password_encryption TEXT,
            discovered_at TEXT,
            status TEXT,
            exception_expires_at TEXT
        )
        """
    )

    arch_conn = sqlite3.connect(str(arch_path))
    arch_conn.execute(
        """
        CREATE TABLE transactions_archive (
            txn_id TEXT PRIMARY KEY,
            account_id TEXT,
            txn_date TEXT,
            row_hash TEXT,
            archived_at TEXT,
            archive_run_id TEXT,
            discovered_at TEXT,
            status TEXT,
            exception_expires_at TEXT
        )
        """
    )
    arch_conn.execute(
        "CREATE TABLE archive_transactions (txn_id TEXT PRIMARY KEY)"
    )

    for case in cases:
        data_atoms = [a for a in case.atoms if a.aspect == "DATA"]
        if not data_atoms:
            continue
        data_map: Dict[str, str] = {a.attribute: str(a.value) for a in data_atoms}

        disc = data_map.get("discovered_at", "2026-11-25")
        stat = data_map.get("status", "CLOSED")
        exp = data_map.get("exception_expires_at")

        if case.control_family == "vulnerability_management":
            core_conn.execute(
                """
                INSERT OR REPLACE INTO db_vulnerabilities
                (vulnerability_id, severity, discovered_at, status, patched_at,
                 exception_status, exception_id, exception_reason, exception_approved_by,
                 exception_expires_at, compensating_control, remediation_verified)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    case.entity_id,
                    "CRITICAL",
                    disc,
                    stat,
                    disc if stat == "CLOSED" else None,
                    "APPROVED" if exp else None,
                    f"EXC-{case.entity_id}" if exp else None,
                    "Benchmark exception" if exp else None,
                    "CISO" if exp else None,
                    exp,
                    "WAF" if exp else None,
                    1 if stat == "CLOSED" else 0,
                ),
            )
        elif case.control_family == "data_archival":
            arch_conn.execute(
                """
                INSERT OR REPLACE INTO transactions_archive
                (txn_id, account_id, txn_date, row_hash, archived_at, archive_run_id,
                 discovered_at, status, exception_expires_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    case.entity_id,
                    "ACC-100",
                    disc,
                    "sha256-ok",
                    disc,
                    "RUN-1",
                    disc,
                    stat,
                    exp,
                ),
            )
        else:
            core_conn.execute(
                """
                INSERT OR REPLACE INTO database_users
                (rolname, rolsuper, rolreplication, password_encryption, discovered_at, status, exception_expires_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    case.entity_id,
                    1,
                    0,
                    "scram-sha-256",
                    disc,
                    stat,
                    exp,
                ),
            )

    core_conn.commit()
    core_conn.close()
    arch_conn.commit()
    arch_conn.close()
    return BankDatabaseRegistry(db_dir)


def case_to_doc_chunks(case: GeneratedBenchmarkCase) -> List[ExtractedContentUnit]:
    """Convert PROOF/ATTESTATION/PROCEDURE atoms into ExtractedContentUnit chunks for DocumentEvidenceAgent."""
    chunks: List[ExtractedContentUnit] = []
    for idx, a in enumerate(case.atoms):
        if a.aspect in ("PROOF", "ATTESTATION", "PROCEDURE"):
            quote = a.provenance.quote or str(a.value)
            text = f"{a.entity_id}: {quote}"
            chunks.append(
                ExtractedContentUnit(
                    document_id=f"DOC-{case.case_id}-{idx}",
                    document_name=a.source_id,
                    source_path=f"bench/{a.source_id}",
                    file_type=".eml",
                    content_unit_id=f"CU-{case.case_id}-{idx}",
                    content_type="email_body",
                    extracted_text=text,
                    email_date=a.event_time,
                    content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
                )
            )
    return chunks


def case_to_log_lines(case: GeneratedBenchmarkCase) -> Dict[str, List[str]]:
    """Convert LOG atoms into key=value log lines for LogEvidenceExtractor."""
    by_src: Dict[str, List[str]] = {}
    for a in case.atoms:
        if a.aspect == "LOG":
            line = f"2026-11-26T10:00:00Z entity_id={case.entity_id} {a.attribute}={a.value}"
            by_src.setdefault(a.source_id, []).append(line)
    return by_src
