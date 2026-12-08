from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple
from pydantic import BaseModel, Field

POLLUTION_PATTERNS = re.compile(
    r"^(?:test[-_]|view_test|restart_test|test_dup_policy)",
    re.IGNORECASE,
)


class ExcludedRecord(BaseModel):
    table_name: str
    record_id: str
    reason: str


class DataQualityReport(BaseModel):
    total_inspected: int = 0
    excluded_count: int = 0
    excluded_records: List[ExcludedRecord] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)


class DataQualityFilter:
    """G7: Filters test pollution rows from partner-provided test databases and reports them."""

    def filter_rows(
        self,
        table_name: str,
        rows: List[Dict[str, Any]],
        id_field: str = "run_id",
        name_fields: Tuple[str, ...] = ("filename", "title", "policy_id"),
    ) -> Tuple[List[Dict[str, Any]], DataQualityReport]:
        clean: List[Dict[str, Any]] = []
        excluded: List[ExcludedRecord] = []

        for r in rows:
            rec_id = str(r.get(id_field, ""))
            flagged_reason = None
            if rec_id and POLLUTION_PATTERNS.search(rec_id):
                flagged_reason = f"Test-pollution ID pattern matched: '{rec_id}'"
            else:
                for nf in name_fields:
                    val = str(r.get(nf, "") or "")
                    if val and POLLUTION_PATTERNS.search(val):
                        flagged_reason = f"Test-pollution {nf} matched: '{val}'"
                        break

            if flagged_reason:
                excluded.append(
                    ExcludedRecord(table_name=table_name, record_id=rec_id or "unknown", reason=flagged_reason)
                )
            else:
                clean.append(r)

        report = DataQualityReport(
            total_inspected=len(rows),
            excluded_count=len(excluded),
            excluded_records=excluded,
            notes=[f"Excluded {len(excluded)} polluted test row(s) from {table_name}."] if excluded else [],
        )
        return clean, report
