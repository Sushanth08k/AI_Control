from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from ...db_connector import SQLiteReadOnlyConnector
from ..binder import ControlBinding
from ..evidence import (
    EvidenceAtom,
    EvidenceProvenance,
    EvidenceSourceRole,
    EvidenceType,
    SpeechAct,
)
from .governance import EvidenceResult, EvidenceTask, GovernanceController
from .llm_client import CachedLLMClient

FORBIDDEN_SQL_RE = re.compile(
    r"\b(DROP|UPDATE|INSERT|DELETE|ALTER|CREATE|ATTACH|DETACH|PRAGMA|REPLACE|VACUUM)\b",
    re.IGNORECASE,
)
TABLE_REF_RE = re.compile(r"\b(?:FROM|JOIN)\s+([a-zA-Z_][a-zA-Z0-9_]*)", re.IGNORECASE)


class SQLEvidenceAgent:
    """SQL Evidence Agent with AST/regex safety guardrails, query-contract check, and cross-check."""

    def __init__(
        self,
        connector: SQLiteReadOnlyConnector,
        governance: GovernanceController,
        llm_client: Optional[CachedLLMClient] = None,
    ) -> None:
        self.connector = connector
        self.governance = governance
        self.llm_client = llm_client

    @staticmethod
    def validate_sql_safety(
        sql: str,
        allowed_tables: Set[str],
        allowed_columns: Optional[Set[str]] = None,
    ) -> Tuple[bool, Optional[str]]:
        s = sql.strip()
        if not s:
            return False, "Empty SQL query."
        if ";" in s.rstrip(";"):
            return False, "Multi-statement SQL queries are blocked."
        cleaned = s.rstrip(";").strip()
        if not cleaned.upper().startswith("SELECT"):
            return False, "Only single SELECT queries are permitted."
        if FORBIDDEN_SQL_RE.search(cleaned):
            return False, "Forbidden DDL/DML/PRAGMA/ATTACH keyword detected."
        if "LIMIT" not in cleaned.upper():
            return False, "Unbounded query blocked: LIMIT clause is required."
        referenced_tables = {t.lower() for t in TABLE_REF_RE.findall(cleaned)}
        disallowed = referenced_tables - {t.lower() for t in allowed_tables}
        if disallowed:
            return False, f"Non-allowlisted table(s) referenced: {sorted(disallowed)}"
        if allowed_columns is not None:
            projection = re.search(r"\bSELECT\b(.*?)\bFROM\b", cleaned, re.IGNORECASE | re.DOTALL)
            if not projection:
                return False, "Unable to validate the SELECT projection."
            for expression in projection.group(1).split(","):
                column_match = re.fullmatch(
                    r"\s*(?:[a-zA-Z_][a-zA-Z0-9_]*\.)?"
                    r"([a-zA-Z_][a-zA-Z0-9_]*)"
                    r"(?:\s+AS\s+[a-zA-Z_][a-zA-Z0-9_]*)?\s*",
                    expression,
                    re.IGNORECASE,
                )
                if not column_match or column_match.group(1).lower() not in {
                    column.lower() for column in allowed_columns
                }:
                    return False, f"Non-allowlisted SELECT expression: {expression.strip()!r}."
        return True, None

    @staticmethod
    def validate_query_contract(
        sql: str,
        entity_id: str,
        entity_col: str,
    ) -> Tuple[bool, Optional[str]]:
        if entity_id == "*":
            return True, None
        where = re.search(
            r"\bWHERE\b(.*?)(?:\bGROUP\s+BY\b|\bORDER\s+BY\b|\bLIMIT\b|$)",
            sql,
            re.IGNORECASE | re.DOTALL,
        )
        if not where:
            return False, f"Query contract violation: missing WHERE filter on {entity_col}."
        entity_filter = re.fullmatch(
            rf"\s*(?:[a-zA-Z_][a-zA-Z0-9_]*\.)?{re.escape(entity_col)}"
            rf"\s*=\s*(?:\?|['\"]?{re.escape(entity_id)}['\"]?)\s*",
            where.group(1),
            re.IGNORECASE,
        )
        if not entity_filter:
            return False, f"Query contract violation: missing entity filter on {entity_col} for {entity_id}."
        return True, None

    def build_deterministic_sql(self, binding: ControlBinding, entity_id: str) -> Tuple[str, tuple]:
        tbl = binding.target_tables[0]
        cols = ", ".join(binding.allowlisted_columns) if binding.allowlisted_columns else "*"
        if entity_id == "*":
            return f"SELECT {cols} FROM {tbl} LIMIT 100", ()
        return f"SELECT {cols} FROM {tbl} WHERE {binding.entity_id_column} = ? LIMIT 10", (entity_id,)

    def execute_task(
        self,
        task: EvidenceTask,
        binding: ControlBinding,
        generated_sql: Optional[str] = None,
        cross_check_sql: Optional[str] = None,
    ) -> EvidenceResult:
        self.governance.check_permission("sql_agent", "sqlite_ro_query")
        t0 = time.perf_counter()

        sql, params = self.build_deterministic_sql(binding, task.entity_id)
        if generated_sql is None and self.llm_client is not None:
            import json as _json
            self.governance.check_permission("sql_agent", "llm_sql_gen")
            tbl = binding.target_tables[0]
            cols = ", ".join(binding.allowlisted_columns) if binding.allowlisted_columns else "*"
            sql_prompt = (
                f"generate_readonly_sql\n"
                f"table={tbl}\n"
                f"columns={cols}\n"
                f"entity_col={binding.entity_id_column}\n"
                f"entity_id={task.entity_id}\n"
            )
            try:
                raw_resp, from_cache, _ = self.llm_client.complete(sql_prompt)
                parsed = _json.loads(raw_resp)
                candidate_sql = parsed.get("sql")
                candidate_cc = parsed.get("cross_check_sql")
                tok_est = len(sql_prompt.split()) + len(raw_resp.split())
                self.governance.record_step(
                    "sql_agent",
                    "llm_sql_gen",
                    sql_prompt,
                    task.entity_id,
                    raw_resp,
                    model_version=self.llm_client.model_name,
                    tokens=tok_est,
                    decision="from_cache" if from_cache else "replay_or_live",
                )
                if candidate_sql:
                    ok_s, err_s = self.validate_sql_safety(
                        candidate_sql,
                        set(binding.target_tables),
                        set(binding.allowlisted_columns),
                    )
                    ok_c, err_c = (
                        self.validate_query_contract(candidate_sql, task.entity_id, binding.entity_id_column)
                        if ok_s
                        else (False, err_s)
                    )
                    if ok_s and ok_c:
                        if candidate_sql.count("?") > 1:
                            ok_c = False
                            err_c = "Query contract violation: only one entity-key placeholder is permitted."
                    if ok_s and ok_c:
                        sql = candidate_sql
                        params = (task.entity_id,) if "?" in candidate_sql else ()
                        if cross_check_sql is None and candidate_cc:
                            cross_check_sql = candidate_cc
                    else:
                        self.governance.record_step(
                            "sql_agent",
                            "llm_sql_gen",
                            candidate_sql,
                            task.entity_id,
                            err_c or err_s or "rejected",
                            model_version=self.llm_client.model_name,
                            decision="overridden_fallback",
                        )
            except Exception as exc:
                self.governance.record_step(
                    "sql_agent",
                    "llm_sql_gen",
                    sql_prompt,
                    task.entity_id,
                    str(exc),
                    model_version=self.llm_client.model_name,
                    decision="overridden_fallback",
                )

        if generated_sql is not None:
            ok_safe, err_safe = self.validate_sql_safety(
                generated_sql,
                set(binding.target_tables),
                set(binding.allowlisted_columns),
            )
            if not ok_safe:
                self.governance.record_step(
                    "sql_agent", "sqlite_ro_query", generated_sql, task.entity_id, err_safe or "",
                    decision="blocked",
                )
                return EvidenceResult(task_id=task.task_id, agent_name="sql_agent", errors=[err_safe or "Unsafe SQL"])
            ok_contract, err_contract = self.validate_query_contract(generated_sql, task.entity_id, binding.entity_id_column)
            if not ok_contract:
                self.governance.record_step(
                    "sql_agent", "sqlite_ro_query", generated_sql, task.entity_id, err_contract or "",
                    decision="contract_rejected",
                )
                return EvidenceResult(task_id=task.task_id, agent_name="sql_agent", errors=[err_contract or "Contract failed"])
            if generated_sql.count("?") > 1:
                return EvidenceResult(
                    task_id=task.task_id,
                    agent_name="sql_agent",
                    errors=["Only one entity-key placeholder is permitted."],
                )
            sql = generated_sql
            params = (task.entity_id,) if "?" in generated_sql else ()

        rows = self.connector.query_readonly(sql, params)
        # Cross-check against independent query if supplied
        if cross_check_sql is not None:
            ok_cc, err_cc = self.validate_sql_safety(
                cross_check_sql,
                set(binding.target_tables),
                set(binding.allowlisted_columns),
            )
            if ok_cc:
                ok_cc, err_cc = self.validate_query_contract(
                    cross_check_sql,
                    task.entity_id,
                    binding.entity_id_column,
                )
            if not ok_cc:
                self.governance.record_step(
                    "sql_agent",
                    "sqlite_ro_query",
                    cross_check_sql,
                    task.entity_id,
                    err_cc or "Invalid cross-check query.",
                    decision="crosscheck_rejected",
                )
                return EvidenceResult(
                    task_id=task.task_id,
                    agent_name="sql_agent",
                    errors=[err_cc or "Invalid cross-check query."],
                )
            if ok_cc:
                if cross_check_sql.count("?") > 1:
                    return EvidenceResult(
                        task_id=task.task_id,
                        agent_name="sql_agent",
                        errors=["Cross-check query has more than one placeholder."],
                    )
                cc_params = (task.entity_id,) if "?" in cross_check_sql else ()
                cc_rows = self.connector.query_readonly(cross_check_sql, cc_params)
                if cc_rows != rows:
                    conflict_atom = EvidenceAtom(
                        entity_id=task.entity_id,
                        attribute="sql_crosscheck",
                        value=f"Mismatch: primary={len(rows)} rows vs crosscheck={len(cc_rows)} rows",
                        source_id=self.connector.db_name,
                        aspect="DATA",
                        evidence_type=EvidenceType.CONFLICT,
                        speech_act=SpeechAct.OBSERVATION,
                        provenance=EvidenceProvenance(
                            source_id=self.connector.db_name,
                            table_name=binding.target_tables[0],
                            sql_query=f"{sql} || {cross_check_sql}",
                        ),
                        reliability=0.0,
                    )
                    self.governance.record_step(
                        "sql_agent", "sqlite_ro_query", sql, task.entity_id, "crosscheck_mismatch",
                        latency_ms=(time.perf_counter() - t0) * 1000, decision="conflict",
                    )
                    return EvidenceResult(task_id=task.task_id, agent_name="sql_agent", atoms=[conflict_atom])

        if not rows and task.entity_id != "*":
            absence_atom = EvidenceAtom(
                requirement_id=task.requirement_id,
                entity_id=task.entity_id,
                attribute="record_presence",
                value="not_found",
                source_id=self.connector.db_name,
                aspect="DATA",
                evidence_type=EvidenceType.ABSENCE_ASSERTION,
                speech_act=SpeechAct.OBSERVATION,
                source_role=EvidenceSourceRole.EXECUTION,
                provenance=EvidenceProvenance(
                    source_id=self.connector.db_name,
                    source_path=str(self.connector.db_path),
                    source_type="sqlite",
                    source_role=EvidenceSourceRole.EXECUTION,
                    authority_level=100,
                    table_name=binding.target_tables[0],
                    source_entity_id=None,
                    entity_mapping="resolved_key_query_no_row",
                    sql_query=sql,
                    extraction_method="read_only_sql_query",
                    validation_status="query_contract_and_safety_passed_no_rows",
                ),
                reliability=0.98,
            )
            self.governance.record_step(
                "sql_agent",
                "sqlite_ro_query",
                sql,
                task.entity_id,
                "0 rows; absence requires verified source coverage",
                latency_ms=(time.perf_counter() - t0) * 1000,
                decision="no_rows",
            )
            return EvidenceResult(
                task_id=task.task_id,
                agent_name="sql_agent",
                atoms=[absence_atom],
            )

        atoms: List[EvidenceAtom] = []
        tbl = binding.target_tables[0]
        for row in rows:
            if binding.entity_id_column not in row:
                return EvidenceResult(
                    task_id=task.task_id,
                    agent_name="sql_agent",
                    errors=[
                        f"Query result omitted entity key {binding.entity_id_column}; "
                        "row identity cannot be verified."
                    ],
                )
            pk = str(row[binding.entity_id_column])
            for col_name, val in row.items():
                if val is None or col_name == binding.entity_id_column:
                    continue
                atoms.append(
                    EvidenceAtom(
                        requirement_id=task.requirement_id,
                        entity_id=pk,
                        attribute=col_name,
                        value=val,
                        event_time=(
                            str(val)
                            if col_name in {"discovered_at", "patched_at", "placed_at", "archived_at"}
                            else None
                        ),
                        source_id=self.connector.db_name,
                        aspect="DATA",
                        evidence_type=EvidenceType.OBSERVATION,
                        speech_act=SpeechAct.OBSERVATION,
                        source_role=EvidenceSourceRole.EXECUTION,
                        provenance=EvidenceProvenance(
                            source_id=self.connector.db_name,
                            source_path=str(self.connector.db_path),
                            source_type="sqlite",
                            source_role=EvidenceSourceRole.EXECUTION,
                            authority_level=100,
                            table_name=tbl,
                            primary_key=pk,
                            source_entity_id=pk,
                            entity_mapping="exact_database_key",
                            sql_query=sql,
                            extraction_method="read_only_sql_query",
                            validation_status="query_contract_and_safety_passed",
                        ),
                        reliability=0.98,
                    )
                )

        self.governance.record_step(
            "sql_agent", "sqlite_ro_query", sql, task.entity_id, f"{len(atoms)} atoms",
            latency_ms=(time.perf_counter() - t0) * 1000,
        )
        return EvidenceResult(task_id=task.task_id, agent_name="sql_agent", atoms=atoms)
