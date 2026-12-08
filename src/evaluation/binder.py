from __future__ import annotations

from typing import Dict, List, Optional
from pydantic import BaseModel, Field

from ..db_connector import BankDatabaseRegistry
from .ir import RequirementIR


class ControlBinding(BaseModel):
    control_id: str
    db_key: str = "bank_core"
    target_tables: List[str] = Field(default_factory=list)
    allowlisted_columns: List[str] = Field(default_factory=list)
    entity_id_column: str = "vulnerability_id"
    time_column: Optional[str] = None
    confidence: float = 1.0
    confirmed_by_human: bool = False
    unusable_tables: List[str] = Field(default_factory=list)


class SchemaBinder:
    """Layer 4: Deterministic binder mapping RequirementIR slots to DB tables/columns and file sources."""

    DEFAULT_HINTS: Dict[str, tuple[str, str, List[str], str]] = {
        "vulnerab": ("bank_core", "db_vulnerabilities", ["vulnerability_id", "severity", "discovered_at", "status", "patched_at", "exception_status", "exception_approved_by", "exception_expires_at", "remediation_verified"], "vulnerability_id"),
        "legal hold": ("bank_core", "legal_holds", ["hold_id", "account_id", "reason", "active", "placed_at"], "account_id"),
        "archive": ("bank_archive", "transactions_archive", ["txn_id", "account_id", "txn_date", "row_hash", "archived_at", "archive_run_id"], "txn_id"),
        "retention": ("bank_archive", "transactions_archive", ["txn_id", "account_id", "txn_date", "row_hash", "archived_at", "archive_run_id"], "txn_id"),
        "backup": ("bank_core", "control_audit_runs", ["run_id", "control_id", "status", "started_at", "completed_at", "records_evaluated"], "run_id"),
        "privileged": ("bank_core", "database_users", ["rolname", "rolsuper", "rolreplication", "password_encryption"], "rolname"),
    }

    def bind(
        self,
        ir: RequirementIR,
        db_registry: Optional[BankDatabaseRegistry] = None,
    ) -> Optional[ControlBinding]:
        text_low = f"{ir.normalized.source_requirement.scope or ''} {ir.normalized.source_requirement.requirement_text}".lower()
        unusable: List[str] = []

        if db_registry is not None:
            statuses = db_registry.inspect_all()
            arch_st = statuses.get("bank_archive")
            if arch_st and arch_st.connected:
                for t in arch_st.tables:
                    if t.table_name == "archive_transactions" and t.row_count == 0:
                        unusable.append("archive_transactions (0 rows)")

        for kw, (db_key, tbl, cols, pk) in self.DEFAULT_HINTS.items():
            if kw in text_low:
                return ControlBinding(
                    control_id=ir.requirement_id,
                    db_key=db_key,
                    target_tables=[tbl],
                    allowlisted_columns=cols,
                    entity_id_column=pk,
                    confidence=0.85,
                    confirmed_by_human=False,
                    unusable_tables=unusable,
                )
        return None
