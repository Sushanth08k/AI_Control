from __future__ import annotations

import sqlite3
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ColumnInfo(BaseModel):
    name: str
    data_type: str
    nullable: bool = True
    primary_key: bool = False


class TableSchemaInfo(BaseModel):
    table_name: str
    row_count: int = 0
    columns: List[ColumnInfo] = Field(default_factory=list)


class DatabaseConnectionStatus(BaseModel):
    db_name: str
    db_path: str
    connected: bool = False
    read_only: bool = True
    table_count: int = 0
    tables: List[TableSchemaInfo] = Field(default_factory=list)
    error: Optional[str] = None


class BaseEvidenceConnector(ABC):
    """Extensible interface for structured (SQLite/DB) and future unstructured sources."""

    @abstractmethod
    def inspect(self) -> DatabaseConnectionStatus:
        """Inspect source availability and schema/metadata without mutating data."""


class SQLiteReadOnlyConnector(BaseEvidenceConnector):
    """Read-only SQLite connector using URI mode=ro."""

    def __init__(self, db_name: str, db_path: str | Path) -> None:
        self.db_name = db_name
        self.db_path = Path(db_path)

    def _connect_ro(self) -> sqlite3.Connection:
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database file not found: {self.db_path}")
        uri = f"{self.db_path.resolve().as_uri()}?mode=ro"
        return sqlite3.connect(uri, uri=True)

    def inspect(self) -> DatabaseConnectionStatus:
        if not self.db_path.exists():
            return DatabaseConnectionStatus(
                db_name=self.db_name,
                db_path=str(self.db_path),
                connected=False,
                error=f"File not found: {self.db_path}",
            )
        try:
            conn = self._connect_ro()
            cur = conn.cursor()
            table_names = [
                row[0]
                for row in cur.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                ).fetchall()
            ]
            tables: List[TableSchemaInfo] = []
            for tname in table_names:
                cols_raw = cur.execute(f'PRAGMA table_info("{tname}")').fetchall()
                cols = [
                    ColumnInfo(
                        name=c[1],
                        data_type=c[2] or "TEXT",
                        nullable=not bool(c[3]),
                        primary_key=bool(c[5]),
                    )
                    for c in cols_raw
                ]
                cnt = cur.execute(f'SELECT COUNT(*) FROM "{tname}"').fetchone()[0]
                tables.append(TableSchemaInfo(table_name=tname, row_count=cnt, columns=cols))
            conn.close()
            return DatabaseConnectionStatus(
                db_name=self.db_name,
                db_path=str(self.db_path),
                connected=True,
                read_only=True,
                table_count=len(tables),
                tables=tables,
            )
        except Exception as e:
            return DatabaseConnectionStatus(
                db_name=self.db_name,
                db_path=str(self.db_path),
                connected=False,
                error=str(e),
            )

    def query_readonly(self, sql: str, params: tuple = ()) -> List[Dict[str, Any]]:
        cleaned = sql.strip().lstrip("(").upper()
        if not (cleaned.startswith("SELECT") or cleaned.startswith("PRAGMA") or cleaned.startswith("WITH")):
            raise ValueError("Only read-only SELECT, WITH, or PRAGMA queries are permitted.")
        conn = self._connect_ro()
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_sample_rows(self, table_name: str, limit: int = 5) -> List[Dict[str, Any]]:
        safe_name = table_name.replace('"', "")
        return self.query_readonly(f'SELECT * FROM "{safe_name}" LIMIT ?', (limit,))


class BankDatabaseRegistry:
    """Manages connections to bank_core.db, bank_archive.db, and future sources."""

    def __init__(self, root_dir: str | Path = ".") -> None:
        root = Path(root_dir)
        self.connectors: Dict[str, SQLiteReadOnlyConnector] = {
            "bank_core": SQLiteReadOnlyConnector("bank_core.db", root / "bank_core.db"),
            "bank_archive": SQLiteReadOnlyConnector("bank_archive.db", root / "bank_archive.db"),
        }

    def register(self, key: str, connector: SQLiteReadOnlyConnector) -> None:
        self.connectors[key] = connector

    def inspect_all(self) -> Dict[str, DatabaseConnectionStatus]:
        return {k: conn.inspect() for k, conn in self.connectors.items()}
