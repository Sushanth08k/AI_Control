"""One-click deterministic (M1) evaluation over the existing engine.

This module adds no evaluation logic. It decides *what to ask* the existing engine and
collects the answers:

* the domain of each requirement is the domain of the table the engine's own
  ``SchemaBinder`` would query for it (no separate classifier);
* candidate entities are read, read-only, from the key column of each domain's bound
  table and from entity IDs observed in that domain's registered evidence;
* every (requirement, entity) pair is evaluated by ``EvidenceOrchestrator`` in M1 with its
  own ``GovernanceController``, so the per-evaluation step budget is unchanged but one
  long policy no longer exhausts a budget shared across all its requirements.
"""
from __future__ import annotations

import re
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

from ..db_connector import BankDatabaseRegistry
from ..file_connector import FileEvidenceRegistry
from ..models import ExtractionResult
from .agents.governance import GovernanceController
from .agents.orchestrator import EvidenceOrchestrator, OrchestrationReport
from .binder import SchemaBinder
from .compiler import RequirementIRCompiler
from .coverage import CoverageRegistry
from .ir import RequirementIR

DATA_ARCHIVAL = "data_archival"
VULNERABILITY_MANAGEMENT = "vulnerability_management"
UNASSIGNED = "unassigned"
DOMAIN_LABELS = {
    DATA_ARCHIVAL: "Data Archival",
    VULNERABILITY_MANAGEMENT: "Vulnerability Management",
    UNASSIGNED: "Unassigned",
}

# Table -> domain, for the tables the binder can select (binder.DEFAULT_HINTS).
TABLE_DOMAIN: Dict[Tuple[str, str], str] = {
    ("bank_core", "db_vulnerabilities"): VULNERABILITY_MANAGEMENT,
    ("bank_archive", "transactions_archive"): DATA_ARCHIVAL,
    ("bank_core", "legal_holds"): DATA_ARCHIVAL,
}

# Where candidate entities come from in each domain: (db key, table, key column).
# Only identifiers the binder can type are evaluated; others are reported as skipped.
ENTITY_SOURCES: Dict[str, List[Tuple[str, str, str]]] = {
    VULNERABILITY_MANAGEMENT: [("bank_core", "db_vulnerabilities", "vulnerability_id")],
    DATA_ARCHIVAL: [
        ("bank_archive", "transactions_archive", "archive_run_id"),
        ("bank_core", "legal_holds", "account_id"),
    ],
}
# Kind of identifier each bound table is keyed by. A requirement bound to one of these tables
# is evaluated only against identifiers of that kind: an account ID cannot be looked up in the
# archive-batch table, so pairing them could only ever produce an undecided verdict.
TABLE_ENTITY_TYPE: Dict[str, str] = {
    "bank_core.db_vulnerabilities": "vulnerability",
    "bank_archive.transactions_archive": "archival_batch",
    "bank_core.legal_holds": "account",
}
DOMAIN_ENTITY_TYPES = {
    VULNERABILITY_MANAGEMENT: {"vulnerability"},
    DATA_ARCHIVAL: {"archival_batch", "account"},
}
EVIDENCE_ENTITY_RE = re.compile(r"\b(?:VULN-\d+|V-\d+|ARC-\d{4}-\d+|ACC-\d+)\b", re.IGNORECASE)


class DomainAssignment(BaseModel):
    requirement_id: str
    domain: str
    binding_status: str
    table: Optional[str] = None
    reason: str = ""


class EntityCandidate(BaseModel):
    entity_id: str
    domain: str
    origin: str  # e.g. "bank_core.db_vulnerabilities.vulnerability_id" or "evidence:VM-02_...pdf"
    # True only when a row with this key exists in the domain's bound table. An identifier seen
    # only in documents or logs is evaluated, but never presented as a database record.
    in_database: bool = False


class SkippedEntity(BaseModel):
    value: str
    domain: str
    origin: str
    reason: str


class EvaluationRecord(BaseModel):
    requirement_id: str
    domain: str
    entity_id: str
    report: OrchestrationReport


class EvaluationRun(BaseModel):
    mode: str = "M1"
    as_of: str
    assignments: List[DomainAssignment] = Field(default_factory=list)
    entities: List[EntityCandidate] = Field(default_factory=list)
    skipped_entities: List[SkippedEntity] = Field(default_factory=list)
    evidence_sources: Dict[str, List[str]] = Field(default_factory=dict)
    records: List[EvaluationRecord] = Field(default_factory=list)


def assign_domains(
    irs: Sequence[RequirementIR],
    db_registry: Optional[BankDatabaseRegistry],
    binder: Optional[SchemaBinder] = None,
) -> List[DomainAssignment]:
    """Label each requirement with the domain of the table the binder would query."""
    binder = binder or SchemaBinder()
    out: List[DomainAssignment] = []
    for ir in irs:
        resolution = binder.resolve(ir, db_registry=db_registry, entity_id=None)
        if resolution.status == "resolved" and resolution.binding is not None:
            key = (resolution.binding.db_key, resolution.binding.target_tables[0])
            out.append(DomainAssignment(
                requirement_id=ir.requirement_id,
                domain=TABLE_DOMAIN.get(key, UNASSIGNED),
                binding_status="resolved",
                table=f"{key[0]}.{key[1]}",
                reason=resolution.reason,
            ))
            continue
        domains = {
            TABLE_DOMAIN.get((c.db_key, c.target_tables[0]), UNASSIGNED)
            for c in resolution.candidates
        }
        domain = domains.pop() if len(domains) == 1 else UNASSIGNED
        out.append(DomainAssignment(
            requirement_id=ir.requirement_id,
            domain=domain,
            binding_status=resolution.status,
            table=None,
            reason=resolution.reason,
        ))
    return out


def enumerate_entities(
    domains: Iterable[str],
    db_registry: Optional[BankDatabaseRegistry],
    file_registry: Optional[FileEvidenceRegistry],
    evidence_sources: Dict[str, List[str]],
    limit_per_source: int = 50,
) -> Tuple[List[EntityCandidate], List[SkippedEntity]]:
    """Entities to evaluate per domain, from bound tables (read-only) and observed evidence IDs."""
    found: List[EntityCandidate] = []
    skipped: List[SkippedEntity] = []
    seen: set[Tuple[str, str]] = set()

    def add(value: str, domain: str, origin: str, in_database: bool) -> None:
        entity_type = SchemaBinder._entity_type(value)
        if entity_type not in DOMAIN_ENTITY_TYPES.get(domain, set()):
            if (value, domain) not in seen:
                seen.add((value, domain))
                skipped.append(SkippedEntity(
                    value=value, domain=domain, origin=origin,
                    reason=f"Identifier type '{entity_type}' is not one the binder maps for this domain.",
                ))
            return
        key = (value.upper(), domain)
        if key in seen:
            return
        seen.add(key)
        found.append(EntityCandidate(entity_id=value, domain=domain, origin=origin, in_database=in_database))

    statuses = db_registry.inspect_all() if db_registry is not None else {}
    for domain in domains:
        for db_key, table, column in ENTITY_SOURCES.get(domain, []):
            status = statuses.get(db_key)
            if status is None or not status.connected:
                continue
            if not any(t.table_name == table for t in status.tables):
                continue
            rows = db_registry.connectors[db_key].query_readonly(
                f'SELECT DISTINCT "{column}" AS v FROM "{table}" ORDER BY 1 LIMIT ?',
                (limit_per_source,),
            )
            for row in rows:
                if row["v"] is not None:
                    add(str(row["v"]), domain, f"{db_key}.{table}.{column}", True)
        if file_registry is not None:
            for source_id in evidence_sources.get(domain, []):
                _, _, manifest = file_registry.select_evidence([source_id])
                for entry in manifest:
                    for value in entry.observed_entities:
                        if EVIDENCE_ENTITY_RE.fullmatch(value):
                            # Identifiers already found in the database were added above;
                            # anything new here exists only in unstructured evidence.
                            add(value, domain, f"evidence:{entry.document_name}", False)
    return found, skipped


def _in_database(db_registry: Optional[BankDatabaseRegistry], domain: str, value: str) -> bool:
    """Read-only check that a key exists in one of the domain's bound tables."""
    if db_registry is None:
        return False
    for db_key, table, column in ENTITY_SOURCES.get(domain, []):
        connector = db_registry.connectors.get(db_key)
        if connector is None:
            continue
        try:
            rows = connector.query_readonly(f'SELECT 1 AS hit FROM "{table}" WHERE "{column}" = ? LIMIT 1', (value,))
        except Exception:
            continue
        if rows:
            return True
    return False


def domain_evidence_sources(file_registry: FileEvidenceRegistry) -> Dict[str, List[str]]:
    """Registered evidence source IDs grouped by their declared domain label."""
    grouped: Dict[str, List[str]] = {}
    for source in file_registry.list_sources():
        grouped.setdefault(source.domain, []).append(source.source_id)
    return grouped


def evaluate_requirement_m1(
    ir: RequirementIR,
    entity_id: str,
    db_registry: Optional[BankDatabaseRegistry],
    doc_chunks=None,
    log_lines_by_source=None,
    source_manifest=None,
    as_of: str = "2026-11-28",
) -> OrchestrationReport:
    """One M1 evaluation with its own governance budget (the engine's per-evaluation budget)."""
    orchestrator = EvidenceOrchestrator(
        db_registry=db_registry,
        coverage=CoverageRegistry(),
        governance=GovernanceController(),
        mode="M1",
    )
    return orchestrator.evaluate_requirement(
        ir,
        entity_id=entity_id,
        doc_chunks=doc_chunks,
        log_lines_by_source=log_lines_by_source,
        source_manifest=source_manifest,
        as_of=as_of,
    )


def evaluate_controls(
    result: ExtractionResult,
    file_registry: FileEvidenceRegistry,
    db_registry: Optional[BankDatabaseRegistry],
    as_of: str,
    entity_override: Optional[List[str]] = None,
    db_registry_by_domain: Optional[Dict[str, BankDatabaseRegistry]] = None,
    progress: Optional[Callable[[int, int, str], None]] = None,
) -> EvaluationRun:
    """Evaluate every extracted requirement against every candidate entity of its domain.

    A requirement bound to a table is evaluated only against identifiers of the kind that table
    is keyed by (``TABLE_ENTITY_TYPE``).

    Requirements whose domain cannot be determined are evaluated against the entities of
    every domain the policy touches, so the engine (not this runner) decides their verdict.
    Every evaluation sees only the evidence folder and database of its entity's domain, so
    evidence never crosses between domains.
    """
    db_for = lambda domain: (db_registry_by_domain or {}).get(domain, db_registry)
    irs = RequirementIRCompiler().compile_all(result.requirements, result.dependencies)
    assignments = assign_domains(irs, db_registry)
    by_id = {a.requirement_id: a for a in assignments}
    policy_domains = sorted({a.domain for a in assignments if a.domain != UNASSIGNED})
    sources = domain_evidence_sources(file_registry)

    if entity_override:
        # A typed identifier joins only the domain whose binder understands its format, and
        # is flagged as a database record only if the bound table actually holds it.
        entities, skipped = [], []
        for value in dict.fromkeys(v.strip() for v in entity_override if v.strip()):
            entity_type = SchemaBinder._entity_type(value)
            domains = [d for d in policy_domains if entity_type in DOMAIN_ENTITY_TYPES.get(d, set())]
            if not domains:
                skipped.append(SkippedEntity(
                    value=value, domain=UNASSIGNED, origin="entered manually",
                    reason=f"Identifier type '{entity_type}' is not one the binder maps for this policy's domains.",
                ))
            for d in domains:
                entities.append(EntityCandidate(
                    entity_id=value, domain=d, origin="entered manually",
                    in_database=_in_database(db_for(d), d, value),
                ))
    else:
        entities, skipped = [], []
        for domain in policy_domains:
            found, missed = enumerate_entities([domain], db_for(domain), file_registry, sources)
            entities.extend(found)
            skipped.extend(missed)

    evidence_cache: Dict[str, tuple] = {}

    def evidence_for(domain: str):
        if domain not in evidence_cache:
            evidence_cache[domain] = file_registry.select_evidence(sources.get(domain) or [])
        return evidence_cache[domain]

    plan: List[Tuple[RequirementIR, str, EntityCandidate]] = []
    for ir in irs:
        assignment = by_id[ir.requirement_id]
        domain = assignment.domain
        targets = [e for e in entities if e.domain == domain] if domain != UNASSIGNED else entities
        table_type = TABLE_ENTITY_TYPE.get(assignment.table or "")
        if table_type is not None:
            targets = [e for e in targets if SchemaBinder._entity_type(e.entity_id) == table_type]
        for entity in targets:
            plan.append((ir, domain, entity))

    records: List[EvaluationRecord] = []
    for index, (ir, domain, entity) in enumerate(plan, start=1):
        if progress is not None:
            progress(index, len(plan), f"{ir.requirement_id} · {entity.entity_id}")
        chunks, logs, manifest = evidence_for(entity.domain)
        report = evaluate_requirement_m1(
            ir,
            entity.entity_id,
            db_for(entity.domain),
            doc_chunks=chunks,
            log_lines_by_source=logs,
            source_manifest=manifest,
            as_of=as_of,
        )
        records.append(EvaluationRecord(
            requirement_id=ir.requirement_id, domain=domain, entity_id=entity.entity_id, report=report,
        ))

    return EvaluationRun(
        as_of=as_of,
        assignments=assignments,
        entities=entities,
        skipped_entities=skipped,
        evidence_sources=sources,
        records=records,
    )
