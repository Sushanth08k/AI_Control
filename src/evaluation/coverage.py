from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Literal, Optional
from pydantic import BaseModel, Field


def _coverage_time(value: str) -> Optional[datetime]:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is not None:
        return parsed.astimezone(timezone.utc).replace(tzinfo=None)
    return parsed


class SourceCoverage(BaseModel):
    source_id: str
    source_type: str = "unknown"
    source_scope: Optional[str] = None
    entities_covered: List[str] = Field(default_factory=list)  # ["*"] for all entities
    time_window_start: Optional[str] = None
    time_window_end: Optional[str] = None
    event_types: List[str] = Field(default_factory=list)
    completeness: Literal["complete", "partial", "unknown"] = "unknown"
    exhaustively_scanned: bool = False
    scan_status: Literal["success", "partial", "failed", "not_provided", "unknown"] = "unknown"
    coverage_verified: bool = False


class CoverageRegistry:
    """Layer 5: Tracks source completeness to distinguish absence=violation from absence=unknown."""

    def __init__(self) -> None:
        self._coverages: Dict[str, SourceCoverage] = {}

    def register(self, cov: SourceCoverage) -> None:
        self._coverages[cov.source_id] = cov

    def mark_scan_partial(self, source_id: str) -> None:
        cov = self.get(source_id)
        self._coverages[source_id] = cov.model_copy(
            update={
                "completeness": "partial",
                "exhaustively_scanned": False,
                "scan_status": "partial",
                "coverage_verified": False,
            }
        )

    def register_manifest(self, entries: Iterable[Any]) -> None:
        for entry in entries:
            if entry.source_id in self._coverages:
                continue
            parse_status = getattr(entry, "parse_status", "unknown")
            scan_status = "success" if parse_status == "parsed" else (
                "partial" if parse_status == "partial" else "failed"
            )
            self.register(
                SourceCoverage(
                    source_id=entry.source_id,
                    source_type=entry.file_type,
                    source_scope=entry.source_scope,
                    entities_covered=list(entry.applicable_entities),
                    time_window_start=entry.observed_time_start,
                    time_window_end=entry.observed_time_end,
                    event_types=list(entry.event_types),
                    completeness="unknown",
                    exhaustively_scanned=False,
                    scan_status=scan_status,
                    coverage_verified=bool(entry.coverage_verified),
                )
            )

    def get(self, source_id: str) -> SourceCoverage:
        return self._coverages.get(
            source_id,
            SourceCoverage(source_id=source_id, completeness="unknown"),
        )

    def has_verified_coverage(
        self,
        source_id: str,
        entity_id: str,
        required_time_start: Optional[str] = None,
        required_time_end: Optional[str] = None,
        required_scope: Optional[str] = None,
        event_type: Optional[str] = None,
    ) -> bool:
        cov = self.get(source_id)
        if (
            cov.completeness != "complete"
            or not cov.exhaustively_scanned
            or cov.scan_status != "success"
            or not cov.coverage_verified
        ):
            return False
        coverage_start = _coverage_time(cov.time_window_start) if cov.time_window_start else None
        coverage_end = _coverage_time(cov.time_window_end) if cov.time_window_end else None
        if not coverage_start or not coverage_end or coverage_start > coverage_end:
            return False
        if "*" not in cov.entities_covered and entity_id not in cov.entities_covered:
            return False
        if required_scope and cov.source_scope not in ("*", required_scope):
            return False
        if event_type and event_type not in cov.event_types:
            return False
        if required_time_start:
            required_start = _coverage_time(required_time_start)
            if not coverage_start or not required_start or coverage_start > required_start:
                return False
        if required_time_end:
            required_end = _coverage_time(required_time_end)
            if not coverage_end or not required_end or coverage_end < required_end:
                return False
        return True

    def absence_means_violated(
        self,
        source_id: str,
        entity_id: str,
        required_time_start: Optional[str] = None,
        required_time_end: Optional[str] = None,
        required_scope: Optional[str] = None,
        event_type: Optional[str] = None,
    ) -> bool:
        return self.has_verified_coverage(
            source_id,
            entity_id,
            required_time_start=required_time_start,
            required_time_end=required_time_end,
            required_scope=required_scope,
            event_type=event_type,
        )
