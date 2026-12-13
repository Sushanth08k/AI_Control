from __future__ import annotations

import pytest

from src.db_connector import BankDatabaseRegistry


def test_bank_databases_connect_readonly():
    reg = BankDatabaseRegistry()
    statuses = reg.inspect_all()

    assert "bank_core" in statuses
    assert "bank_archive" in statuses
    assert statuses["bank_core"].connected is True
    assert statuses["bank_core"].read_only is True
    assert statuses["bank_core"].table_count == 15

    assert statuses["bank_archive"].connected is True
    assert statuses["bank_archive"].read_only is True
    assert statuses["bank_archive"].table_count == 2


def test_bank_databases_sample_query_and_write_blocked():
    reg = BankDatabaseRegistry()
    core = reg.connectors["bank_core"]
    rows = core.get_sample_rows("db_vulnerabilities", limit=3)
    assert len(rows) == 3

    with pytest.raises(ValueError, match="Only read-only"):
        core.query_readonly("DELETE FROM db_vulnerabilities")
