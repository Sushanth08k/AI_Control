from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class SourceCoverage(BaseModel):
    source_id: str
    entities_covered: List[str] = Field(default_factory=list)  # ["*"] for all entities
    time_window_start: Optional[str] = None
    time_window_end: Optional[str] = None
    completeness: Literal["complete", "partial", "unknown"] = "unknown"
    exhaustively_scanned: bool = False


class CoverageRegistry:
    """Layer 5: Tracks source completeness to distinguish absence=violation from absence=unknown."""

    def __init__(self) -> None:
        self._coverages: Dict[str, SourceCoverage] = {}

    def register(self, cov: SourceCoverage) -> None:
        self._coverages[cov.source_id] = cov

    def get(self, source_id: str) -> SourceCoverage:
        return self._coverages.get(
            source_id,
            SourceCoverage(source_id=source_id, completeness="unknown"),
        )

    def absence_means_violated(self, source_id: str, entity_id: str) -> bool:
        cov = self.get(source_id)
        if cov.completeness != "complete":
            return False
        if "*" in cov.entities_covered or entity_id in cov.entities_covered:
            return True
        return False
