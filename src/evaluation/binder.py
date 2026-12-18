from __future__ import annotations

import re
from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

from ..db_connector import BankDatabaseRegistry
from .ir import RequirementIR


EntityType = Literal["archival_batch", "transaction", "vulnerability", "account", "other", "unknown"]


class OccurrenceEvent(BaseModel):
    """Rows of a bound table that each record one dated performance of an action.

    Used to test how often a recurring requirement was carried out. Each distinct
    ``key_column`` value is one occurrence, dated by the earliest ``time_column`` value.
    """

    name: str
    key_column: str
    time_column: str


# Per table: the event its rows record, and the phrases a requirement must use to name that
# event. A requirement that names some other activity ("integrity monitoring of ArchiveStore")
# is not tested against these rows, even though it is bound to the same table.
OCCURRENCE_EVENTS: Dict[tuple[str, str], tuple[OccurrenceEvent, tuple[str, ...]]] = {
    ("bank_archive", "transactions_archive"): (
        OccurrenceEvent(name="archival batch", key_column="archive_run_id", time_column="archived_at"),
        ("archival batch", "archive batch", "archival run", "archive run", "archiving run",
         "batch archival", "archival job", "archive job"),
    ),
}


class ControlBinding(BaseModel):
    control_id: str
    db_key: str = "bank_core"
    target_tables: List[str] = Field(default_factory=list)
    allowlisted_columns: List[str] = Field(default_factory=list)
    entity_id_column: str = "vulnerability_id"
    entity_type: EntityType = "unknown"
    binding_status: Literal["resolved"] = "resolved"
    binding_reason: str = ""
    time_column: Optional[str] = None
    confidence: float = 1.0
    confirmed_by_human: bool = False
    unusable_tables: List[str] = Field(default_factory=list)
    # Set only for a recurring requirement whose action these rows record.
    occurrence: Optional[OccurrenceEvent] = None


class BindingResolution(BaseModel):
    status: Literal["resolved", "unresolved", "ambiguous"]
    binding: Optional[ControlBinding] = None
    candidates: List[ControlBinding] = Field(default_factory=list)
    entity_type: EntityType = "unknown"
    reason: str = ""


class SchemaBinder:
    """Layer 4: Deterministic binder mapping RequirementIR slots to DB tables/columns and file sources."""

    DEFAULT_HINTS: Dict[str, tuple[str, str, List[str], str]] = {
        "vulnerability": ("bank_core", "db_vulnerabilities", ["vulnerability_id", "severity", "discovered_at", "status", "patched_at", "exception_status", "exception_id", "exception_reason", "exception_approved_by", "exception_expires_at", "compensating_control", "remediation_verified", "verification_evidence"], "vulnerability_id"),
        "finding": ("bank_core", "db_vulnerabilities", ["vulnerability_id", "severity", "discovered_at", "status", "patched_at", "exception_status", "exception_id", "exception_reason", "exception_approved_by", "exception_expires_at", "compensating_control", "remediation_verified", "verification_evidence"], "vulnerability_id"),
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
        entity_id: Optional[str] = None,
    ) -> Optional[ControlBinding]:
        resolution = self.resolve(ir, db_registry=db_registry, entity_id=entity_id)
        return resolution.binding

    def resolve(
        self,
        ir: RequirementIR,
        db_registry: Optional[BankDatabaseRegistry] = None,
        entity_id: Optional[str] = None,
    ) -> BindingResolution:
        req = ir.normalized.source_requirement
        text_low = " ".join(
            str(v or "")
            for v in (
                req.scope,
                req.object,
                req.action,
                req.requirement_text,
            )
        ).lower()
        entity_type = self._entity_type(entity_id)
        unusable: List[str] = []

        if entity_id and entity_type == "other":
            return BindingResolution(
                status="unresolved",
                entity_type=entity_type,
                reason=f"Entity identifier {entity_id!r} has no supported type mapping.",
            )

        selected = self._select_hint(text_low, entity_type)
        if selected is None:
            candidate_hints = self._matching_hints(text_low, entity_type)
            candidates: List[ControlBinding] = []
            seen_candidates = set()
            for db_key, table_name, columns, default_key, hint_name in candidate_hints:
                candidate_key = (db_key, table_name, default_key)
                if candidate_key in seen_candidates:
                    continue
                seen_candidates.add(candidate_key)
                candidates.append(ControlBinding(
                    control_id=ir.requirement_id,
                    db_key=db_key,
                    target_tables=[table_name],
                    allowlisted_columns=columns,
                    entity_id_column=default_key,
                    entity_type=entity_type,
                    binding_reason=f"Candidate '{hint_name}' mapping.",
                    confidence=0.5,
                ))
            ambiguous = len({(c.db_key, c.target_tables[0], c.entity_id_column) for c in candidates}) > 1
            return BindingResolution(
                status="ambiguous" if ambiguous else "unresolved",
                candidates=candidates if ambiguous else [],
                entity_type=entity_type,
                reason=(
                    "Multiple deterministic table mappings match the requirement."
                    if ambiguous
                    else "No deterministic table mapping matches the requirement and entity type."
                ),
            )

        db_key, table_name, columns, default_key, hint_name = selected
        entity_column = default_key
        binding_reason = f"Requirement matched '{hint_name}' mapping."
        if entity_type == "archival_batch":
            entity_column = "archive_run_id"
            binding_reason = "ARC batch identifier maps to archive_run_id."
        elif entity_type == "vulnerability":
            entity_column = "vulnerability_id"
            binding_reason = "Vulnerability identifier maps to vulnerability_id; the identifier value is not rewritten."
        elif entity_type == "transaction":
            if db_key != "bank_archive" or table_name != "transactions_archive":
                return BindingResolution(
                    status="unresolved",
                    entity_type=entity_type,
                    reason="Numeric transaction identifier does not match the requirement's selected source.",
                )
            entity_column = "txn_id"
            binding_reason = "Numeric transaction identifier maps to txn_id."
        elif entity_type == "account":
            if db_key != "bank_core" or table_name != "legal_holds":
                return BindingResolution(
                    status="unresolved",
                    entity_type=entity_type,
                    reason="Account identifiers are only bound to an account-scoped legal-hold source.",
                )
            entity_column = "account_id"
            binding_reason = "Account identifier maps to account_id."

        if entity_id and entity_type == "unknown":
            return BindingResolution(
                status="unresolved",
                entity_type=entity_type,
                reason=f"Entity identifier {entity_id!r} has no supported type mapping.",
            )

        if entity_type in ("archival_batch", "vulnerability"):
            expected_table = {
                "archival_batch": ("bank_archive", "transactions_archive"),
                "vulnerability": ("bank_core", "db_vulnerabilities"),
            }[entity_type]
            if (db_key, table_name) != expected_table:
                return BindingResolution(
                    status="unresolved",
                    entity_type=entity_type,
                    reason=f"Entity type {entity_type} conflicts with requirement mapping {db_key}.{table_name}.",
                )

        occurrence = self._occurrence_event(ir, db_key, table_name, text_low)
        if db_registry is not None:
            statuses = db_registry.inspect_all()
            status = statuses.get(db_key)
            if status is None or not status.connected:
                return BindingResolution(
                    status="unresolved",
                    entity_type=entity_type,
                    reason=f"Database {db_key!r} is unavailable.",
                )
            schema = next((t for t in status.tables if t.table_name == table_name), None)
            if schema is None:
                return BindingResolution(
                    status="unresolved",
                    entity_type=entity_type,
                    reason=f"Table {table_name!r} is not present in {db_key!r}.",
                )
            schema_columns = {c.name: c for c in schema.columns}
            if entity_column not in schema_columns:
                return BindingResolution(
                    status="unresolved",
                    entity_type=entity_type,
                    reason=f"Entity key {entity_column!r} is not present in {db_key}.{table_name}.",
                )
            missing_columns = [c for c in columns if c not in schema_columns]
            if missing_columns:
                return BindingResolution(
                    status="unresolved",
                    entity_type=entity_type,
                    reason=f"Required columns are absent from {db_key}.{table_name}: {missing_columns}.",
                )
            if entity_id and not self._value_matches_column(entity_id, schema_columns[entity_column].data_type):
                return BindingResolution(
                    status="unresolved",
                    entity_type=entity_type,
                    reason=f"Entity value {entity_id!r} is incompatible with {db_key}.{table_name}.{entity_column} ({schema_columns[entity_column].data_type}).",
                )
            if occurrence is not None and not {occurrence.key_column, occurrence.time_column} <= set(schema_columns):
                occurrence = None  # the cadence check is skipped; the rest of the binding stands

            arch_st = statuses.get("bank_archive")
            if arch_st and arch_st.connected:
                for table in arch_st.tables:
                    if table.table_name == "archive_transactions" and table.row_count == 0:
                        unusable.append("archive_transactions (0 rows)")

        binding = ControlBinding(
            control_id=ir.requirement_id,
            db_key=db_key,
            target_tables=[table_name],
            allowlisted_columns=columns,
            entity_id_column=entity_column,
            entity_type=entity_type,
            binding_reason=binding_reason,
            confidence=0.95 if entity_type != "unknown" else 0.75,
            confirmed_by_human=False,
            unusable_tables=unusable,
            occurrence=occurrence,
        )
        return BindingResolution(
            status="resolved",
            binding=binding,
            entity_type=entity_type,
            reason=binding_reason,
        )

    def validate_suggested_binding(
        self,
        suggestion,
        candidates: List[ControlBinding],
        db_registry: Optional[BankDatabaseRegistry],
        entity_id: Optional[str],
    ) -> Optional[ControlBinding]:
        matches = [
            candidate
            for candidate in candidates
            if candidate.db_key == suggestion.db_key
            and candidate.target_tables == [suggestion.table_name]
            and candidate.entity_id_column == suggestion.entity_id_column
        ]
        if len(matches) != 1 or db_registry is None:
            return None

        binding = matches[0]
        status = db_registry.inspect_all().get(binding.db_key)
        if status is None or not status.connected:
            return None
        table = next((item for item in status.tables if item.table_name == binding.target_tables[0]), None)
        if table is None:
            return None
        schema_columns = {column.name: column for column in table.columns}
        if binding.entity_id_column not in schema_columns:
            return None
        if any(column not in schema_columns for column in binding.allowlisted_columns):
            return None
        if entity_id and not self._value_matches_column(
            entity_id,
            schema_columns[binding.entity_id_column].data_type,
        ):
            return None
        return binding.model_copy(
            update={
                "binding_reason": f"Gemini selected validated candidate: {suggestion.rationale}",
                "confidence": suggestion.confidence,
            }
        )

    @staticmethod
    def _occurrence_event(
        ir: RequirementIR,
        db_key: str,
        table_name: str,
        text_low: str,
    ) -> Optional[OccurrenceEvent]:
        """The table's occurrence event, if the requirement recurs and names that event."""
        if ir.normalized.frequency is None:
            return None
        entry = OCCURRENCE_EVENTS.get((db_key, table_name))
        if entry is None:
            return None
        event, phrases = entry
        if any(re.search(rf"\b{re.escape(p)}\b", text_low) for p in phrases):
            return event
        return None

    @staticmethod
    def _entity_type(entity_id: Optional[str]) -> EntityType:
        if not entity_id:
            return "unknown"
        value = entity_id.strip()
        if re.fullmatch(r"ARC-\d{4}-\d+", value, re.IGNORECASE):
            return "archival_batch"
        if re.fullmatch(r"(?:VULN|V)-\d+", value, re.IGNORECASE):
            return "vulnerability"
        if re.fullmatch(r"ACC-\d+", value, re.IGNORECASE):
            return "account"
        if re.fullmatch(r"\d+", value):
            return "transaction"
        return "other"

    def _select_hint(
        self,
        text_low: str,
        entity_type: EntityType,
    ) -> Optional[tuple[str, str, List[str], str, str]]:
        matches = self._matching_hints(text_low, entity_type)
        if len(matches) > 1:
            unique_targets = {(m[0], m[1], m[3]) for m in matches}
            if len(unique_targets) > 1:
                return None
        return matches[0] if matches else None

    def _matching_hints(
        self,
        text_low: str,
        entity_type: EntityType,
    ) -> List[tuple[str, str, List[str], str, str]]:
        if entity_type == "archival_batch":
            row = self.DEFAULT_HINTS["archive"]
            return [(*row, "archival batch")]
        if entity_type == "vulnerability":
            row = self.DEFAULT_HINTS["vulnerability"]
            return [(*row, "vulnerability")]

        synonym_groups = (
            ("vulnerability", ("vulnerability", "vulnerabilities", "finding", "findings", "remediation", "patch")),
            ("legal hold", ("legal hold", "legal-hold", "hold")),
            ("archive", ("archive", "archival", "disposition", "transfer batch")),
            ("retention", ("retention", "retain", "retained", "retaining")),
            ("backup", ("backup", "back-up", "restore")),
            ("privileged", ("privileged", "superuser", "database user")),
        )
        matches: List[tuple[str, str, List[str], str, str]] = []
        for hint_name, terms in synonym_groups:
            if any(term in text_low for term in terms):
                matches.append((*self.DEFAULT_HINTS[hint_name], hint_name))
        if entity_type == "transaction":
            matches = [
                candidate for candidate in matches
                if candidate[0] == "bank_archive" and candidate[1] == "transactions_archive"
            ]
        if entity_type == "account":
            matches = [
                candidate for candidate in matches
                if candidate[0] == "bank_core" and candidate[1] == "legal_holds"
            ]
        return matches

    @staticmethod
    def _value_matches_column(value: str, data_type: str) -> bool:
        normalized_type = data_type.upper()
        if "INT" in normalized_type:
            try:
                int(value)
                return True
            except ValueError:
                return False
        if any(kind in normalized_type for kind in ("REAL", "NUMERIC", "DECIMAL")):
            try:
                float(value)
                return True
            except ValueError:
                return False
        return bool(value.strip())
