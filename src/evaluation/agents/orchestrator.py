from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

from ...db_connector import BankDatabaseRegistry
from ...file_connector import EvidenceSourceManifest, ExtractedContentUnit
from ..binder import BindingResolution, SchemaBinder
from ..coverage import CoverageRegistry
from ..evaluator import ControlEvaluator, EvaluationResult, Verdict
from ..evidence import EvidenceAtom, LogEvidenceExtractor
from ..explain import ProofExplainer
from ..ir import RequirementIR
from ..sensitivity import ExtractionSensitivityAnalyzer
from .critic import EvidenceCritic
from .document_agent import DocumentEvidenceAgent
from .governance import EvidenceTask, GovernanceController
from .llm_client import CachedLLMClient, default_agent_backend
from .narrator import ProofNarrator
from .sql_agent import SQLEvidenceAgent


class OrchestrationReport(BaseModel):
    mode: Literal["M1", "M4"]
    result: EvaluationResult
    binding_status: Literal["resolved", "unresolved", "ambiguous"] = "unresolved"
    binding_reason: str = ""
    seeking_passes: int = 1
    stop_reason: str = "verdict_stable"
    tasks_dispatched: List[EvidenceTask] = Field(default_factory=list)
    audit_steps_count: int = 0
    llm_agent_calls_made: int = 0
    llm_cache_hits: int = 0
    llm_replay_calls: int = 0
    agent_outputs_rejected: int = 0
    agent_outputs_overridden: int = 0
    sql_queries_executed: int = 0
    doc_chunks_retrieved: int = 0
    source_issues: List[str] = Field(default_factory=list)
    source_manifest: List[EvidenceSourceManifest] = Field(default_factory=list)
    source_status: Literal[
        "source_not_provided",
        "parse_failed",
        "parsed_without_match",
        "parsed_with_match",
        "verified_coverage",
    ] = "source_not_provided"


class EvidenceOrchestrator:
    """Deterministic orchestrator coordinating M1 (non-agentic) and M4 (governed multi-agent + evidence-seeking loop)."""

    def __init__(
        self,
        db_registry: Optional[BankDatabaseRegistry] = None,
        coverage: Optional[CoverageRegistry] = None,
        governance: Optional[GovernanceController] = None,
        mode: Literal["M1", "M4"] = "M4",
        max_seeking_passes: int = 2,
        llm_client: Optional[CachedLLMClient] = None,
    ) -> None:
        self.db_registry = db_registry
        self.coverage = coverage or CoverageRegistry()
        self.governance = governance or GovernanceController()
        self.mode = mode
        self.max_seeking_passes = 1 if (mode == "M1" and max_seeking_passes > 1) else max_seeking_passes

        if mode == "M4":
            self.llm_client: Optional[CachedLLMClient] = llm_client or CachedLLMClient(
                model_name="m4-offline-replay",
                backend_fn=default_agent_backend,
            )
        else:
            self.llm_client = None

        self.binder = SchemaBinder()
        self.evaluator = ControlEvaluator(coverage=self.coverage)
        self.explainer = ProofExplainer(self.evaluator)
        self.sensitivity = ExtractionSensitivityAnalyzer(self.evaluator)
        self.doc_agent = DocumentEvidenceAgent(self.governance, llm_client=self.llm_client)
        self.log_extractor = LogEvidenceExtractor()
        self.critic = EvidenceCritic(self.governance)
        self.narrator = ProofNarrator(self.governance, llm_client=self.llm_client)

    def evaluate_requirement(
        self,
        ir: RequirementIR,
        entity_id: str,
        doc_chunks: Optional[List[ExtractedContentUnit]] = None,
        log_lines_by_source: Optional[Dict[str, List[str]]] = None,
        pre_supplied_atoms: Optional[List[EvidenceAtom]] = None,
        source_manifest: Optional[List[EvidenceSourceManifest]] = None,
        as_of: str = "2026-12-01",
    ) -> OrchestrationReport:
        doc_chunks = doc_chunks or []
        log_lines_by_source = log_lines_by_source or {}
        source_manifest = source_manifest or []
        self.coverage.register_manifest(source_manifest)
        audit_start = len(self.governance.audit_log)
        collected_atoms: List[EvidenceAtom] = list(pre_supplied_atoms or [])
        tasks_dispatched: List[EvidenceTask] = []
        source_issues: List[str] = []
        source_paths_by_id = {
            entry.source_id: entry.source_path
            for entry in source_manifest
        }
        for manifest_entry in source_manifest:
            source_issues.extend(
                f"{manifest_entry.source_path}: {warning}"
                for warning in manifest_entry.warnings
            )
            if manifest_entry.parse_status not in ("parsed", "partial"):
                source_issues.append(
                    f"{manifest_entry.source_path}: parse status is {manifest_entry.parse_status}."
                )

        binding_resolution: BindingResolution = self.binder.resolve(
            ir,
            db_registry=self.db_registry,
            entity_id=entity_id,
        )
        binding = binding_resolution.binding

        # Pass 1: Gather initial atoms per EvidenceNeed
        for need in ir.aspect_needs:
            task = EvidenceTask(
                requirement_id=ir.requirement_id,
                entity_id=entity_id,
                atom_id=need.atom_id,
                aspect=need.aspect,
                description=need.description,
                as_of=as_of,
            )
            tasks_dispatched.append(task)
            collected_atoms.extend(
                self._dispatch_task(
                    task,
                    binding,
                    doc_chunks,
                    log_lines_by_source,
                    source_issues=source_issues,
                    source_paths_by_id=source_paths_by_id,
                )
            )

        chunks_for_critic = doc_chunks if doc_chunks else None
        approved, _ = self.critic.audit_atoms(
            collected_atoms,
            source_chunks=chunks_for_critic,
            requirement_id=ir.requirement_id,
            entity_id=entity_id,
        )
        res = self.evaluator.evaluate(ir, entity_id, approved, as_of=as_of)
        res = self.explainer.explain_and_verify(ir, entity_id, approved, res)

        seeking_passes = 1
        stop_reason = "verdict_stable"

        # Evidence-Seeking Loop (only when INCONCLUSIVE and budget allows)
        while (
            res.verdict == Verdict.INCONCLUSIVE
            and res.counterfactual_flip_set
            and seeking_passes < self.max_seeking_passes
        ):
            seeking_passes += 1
            flip_set = set(res.counterfactual_flip_set)
            flip_needs = [n for n in ir.aspect_needs if n.atom_id in flip_needs_ids(flip_set)]
            new_atoms_found = False
            missing_aspects: List[str] = []

            for need in flip_needs:
                has_source = (
                    (need.aspect == "DATA" and binding is not None and self.db_registry is not None)
                    or (need.aspect in ("PROOF", "ATTESTATION", "PROCEDURE") and bool(doc_chunks))
                    or (need.aspect == "LOG" and bool(log_lines_by_source))
                )
                if not has_source:
                    missing_aspects.append(need.aspect)
                    continue

                task = EvidenceTask(
                    requirement_id=ir.requirement_id,
                    entity_id=entity_id,
                    atom_id=need.atom_id,
                    aspect=need.aspect,
                    description=f"Deep seek: {need.description}",
                    as_of=as_of,
                )
                tasks_dispatched.append(task)
                extra = self._dispatch_task(
                    task,
                    binding,
                    doc_chunks,
                    log_lines_by_source,
                    top_k=6,
                    source_issues=source_issues,
                    source_paths_by_id=source_paths_by_id,
                )

                existing_ids = {a.atom_id for a in collected_atoms}
                for a in extra:
                    if a.atom_id not in existing_ids and a.provenance.quote not in {
                        x.provenance.quote for x in collected_atoms
                    }:
                        collected_atoms.append(a)
                        new_atoms_found = True

            if not new_atoms_found:
                if missing_aspects:
                    stop_reason = "no_source_can_supply:" + ",".join(dict.fromkeys(missing_aspects))
                elif stop_reason == "verdict_stable":
                    stop_reason = "no_additional_evidence_found"
                break

            approved, _ = self.critic.audit_atoms(
                collected_atoms,
                source_chunks=chunks_for_critic,
                requirement_id=ir.requirement_id,
                entity_id=entity_id,
            )
            res = self.evaluator.evaluate(ir, entity_id, approved, as_of=as_of)
            res = self.explainer.explain_and_verify(ir, entity_id, approved, res)
            if res.verdict != Verdict.INCONCLUSIVE:
                stop_reason = "verdict_resolved"

        res.sensitivity = self.sensitivity.analyze(ir, entity_id, approved, res)
        res.explanation_text = self.narrator.narrate(res)

        case_steps = self.governance.audit_log[audit_start:]
        final_manifest = self._finalize_source_manifest(
            source_manifest,
            collected_atoms,
            tasks_dispatched,
            entity_id,
            binding,
            ir,
            as_of,
        )
        source_status = self._source_status(final_manifest)
        llm_steps = [s for s in case_steps if s.tool_name in ("llm_sql_gen", "speech_act_classify") and s.model_version != "deterministic"]
        cache_hits = sum(1 for s in llm_steps if s.decision == "from_cache")
        replay_calls = sum(1 for s in llm_steps if s.decision == "replay_or_live")
        rejected = sum(1 for s in case_steps if s.decision in ("blocked", "contract_rejected", "rejected"))
        overridden = sum(1 for s in case_steps if s.decision in ("overridden_fallback", "fallback_to_template", "conflict"))
        sql_execs = sum(1 for s in case_steps if s.tool_name == "sqlite_ro_query")
        doc_rets = sum(1 for s in case_steps if s.tool_name == "hybrid_retrieve")

        return OrchestrationReport(
            mode=self.mode,
            result=res,
            binding_status=binding_resolution.status,
            binding_reason=binding_resolution.reason,
            seeking_passes=seeking_passes,
            stop_reason=stop_reason,
            tasks_dispatched=tasks_dispatched,
            audit_steps_count=len(case_steps),
            llm_agent_calls_made=len(llm_steps),
            llm_cache_hits=cache_hits,
            llm_replay_calls=replay_calls,
            agent_outputs_rejected=rejected,
            agent_outputs_overridden=overridden,
            sql_queries_executed=sql_execs,
            doc_chunks_retrieved=doc_rets,
            source_issues=source_issues,
            source_manifest=final_manifest,
            source_status=source_status,
        )

    def _finalize_source_manifest(
        self,
        entries: List[EvidenceSourceManifest],
        atoms: List[EvidenceAtom],
        tasks: List[EvidenceTask],
        entity_id: str,
        binding,
        ir: RequirementIR,
        as_of: str,
    ) -> List[EvidenceSourceManifest]:
        manifest_by_id = {entry.source_id: entry for entry in entries}
        if binding and self.db_registry:
            connector = self.db_registry.connectors.get(binding.db_key)
            if connector:
                manifest_by_id.setdefault(
                    connector.db_name,
                    EvidenceSourceManifest(
                        source_id=connector.db_name,
                        source_path=str(connector.db_path),
                        document_id=f"db:{binding.db_key}",
                        document_name=connector.db_name,
                        file_type="sqlite",
                        parse_status="connected",
                        read_status="success",
                        source_role="execution",
                        observed_entities=sorted(
                            {
                                atom.entity_id
                                for atom in atoms
                                if atom.source_id == connector.db_name
                                and atom.entity_id not in ("UNKNOWN_ENTITY", "*")
                            }
                        ),
                        extraction_methods=["read_only_sql_query"],
                    ),
                )

        finalized: List[EvidenceSourceManifest] = []
        for entry in manifest_by_id.values():
            relevant_tasks = [
                task
                for task in tasks
                if (
                    (entry.file_type == "log" and task.aspect == "LOG")
                    or (
                        entry.file_type != "log"
                        and entry.file_type != "sqlite"
                        and task.aspect in ("PROOF", "ATTESTATION", "PROCEDURE")
                    )
                    or (entry.file_type == "sqlite" and task.aspect == "DATA")
                )
            ]
            source_atoms = [
                atom
                for atom in atoms
                if atom.provenance.document_id == entry.document_id
                or atom.source_id == entry.source_id
            ]
            matching_atoms = [
                atom
                for atom in source_atoms
                if atom.entity_id == entity_id
                and atom.evidence_type.value != "absence_assertion"
            ]
            rejected_atoms = [atom for atom in source_atoms if not atom.approved_by_critic]
            rejection_reasons = sorted(
                {
                    note
                    for atom in rejected_atoms
                    for note in atom.critic_notes
                }
            )
            absence_atoms = [
                atom
                for atom in source_atoms
                if atom.evidence_type.value == "absence_assertion"
            ]
            verified_coverage = False
            relevant_needs = [
                need
                for need in ir.atoms
                if any(task.aspect == need.aspect for task in relevant_tasks)
            ]
            if absence_atoms:
                verification_results = []
                for atom in absence_atoms:
                    need = next(
                        (candidate for candidate in relevant_needs if candidate.aspect == atom.aspect),
                        None,
                    )
                    required_scope = need.subject if need else entry.source_scope
                    if atom.attribute == "record_presence":
                        start_time = end_time = as_of
                    else:
                        event_time = atom.event_time
                        discovered = next(
                            (
                                str(candidate.value)
                                for candidate in atoms
                                if candidate.entity_id == entity_id
                                and candidate.attribute == "discovered_at"
                            ),
                            None,
                        )
                        start_time = discovered or event_time
                        end_time = as_of
                    verification_results.append(
                        bool(
                            start_time
                            and end_time
                            and self.coverage.has_verified_coverage(
                                entry.source_id,
                                entity_id,
                                required_time_start=start_time,
                                required_time_end=end_time,
                                required_scope=required_scope,
                                event_type=atom.attribute,
                            )
                        )
                    )
                verified_coverage = bool(verification_results) and all(verification_results)
            elif relevant_tasks:
                required_scope = relevant_needs[0].subject if relevant_needs else entry.source_scope
                verified_coverage = self.coverage.has_verified_coverage(
                    entry.source_id,
                    entity_id,
                    required_time_start=as_of,
                    required_time_end=as_of,
                    required_scope=required_scope,
                )
            if entry.parse_status not in ("parsed", "partial", "connected"):
                evaluation_status = "parse_failed"
            elif verified_coverage:
                evaluation_status = "verified_coverage"
            elif relevant_tasks and matching_atoms:
                evaluation_status = "parsed_with_match"
            elif relevant_tasks:
                evaluation_status = "parsed_without_match"
            else:
                evaluation_status = "not_used"
            coverage_record = self.coverage.get(entry.source_id)
            finalized.append(
                entry.model_copy(
                    update={
                        "requirements_used": (
                            sorted({task.requirement_id for task in relevant_tasks})
                        ),
                        "matched_atom_count": len(matching_atoms),
                        "rejected_atom_count": len(rejected_atoms),
                        "rejection_reasons": rejection_reasons,
                        "coverage_completeness": coverage_record.completeness,
                        "exhaustively_scanned": coverage_record.exhaustively_scanned,
                        "coverage_scan_status": coverage_record.scan_status,
                        "coverage_verified": verified_coverage,
                        "evaluation_status": evaluation_status,
                    }
                )
            )
        return finalized

    @staticmethod
    def _source_status(entries: List[EvidenceSourceManifest]) -> str:
        statuses = {entry.evaluation_status for entry in entries}
        if not statuses:
            return "source_not_provided"
        if "verified_coverage" in statuses:
            return "verified_coverage"
        if "parsed_with_match" in statuses:
            return "parsed_with_match"
        if "parsed_without_match" in statuses or statuses == {"not_used"}:
            return "parsed_without_match"
        return "parse_failed"

    def _dispatch_task(
        self,
        task: EvidenceTask,
        binding,
        doc_chunks: List[ExtractedContentUnit],
        log_lines_by_source: Dict[str, List[str]],
        top_k: int = 3,
        source_issues: Optional[List[str]] = None,
        source_paths_by_id: Optional[Dict[str, str]] = None,
    ) -> List[EvidenceAtom]:
        if task.aspect == "DATA" and binding is not None and self.db_registry is not None:
            conn = self.db_registry.connectors.get(binding.db_key)
            if conn:
                sql_agent = SQLEvidenceAgent(conn, self.governance, llm_client=self.llm_client)
                result = sql_agent.execute_task(task, binding)
                if source_issues is not None:
                    source_issues.extend(f"sql_agent: {error}" for error in result.errors)
                return result.atoms
        elif task.aspect in ("PROOF", "ATTESTATION", "PROCEDURE") and doc_chunks:
            result = self.doc_agent.retrieve_and_type(task, doc_chunks, top_k=top_k)
            if source_issues is not None:
                source_issues.extend(f"document_agent: {error}" for error in result.errors)
            return result.atoms
        elif task.aspect == "LOG" and log_lines_by_source:
            self.governance.check_permission("log_agent", "log_kv_parse")
            out: List[EvidenceAtom] = []
            issues_before = len(source_issues or [])
            for src_id, lines in log_lines_by_source.items():
                parsed = self.log_extractor.parse_lines(
                    src_id,
                    lines,
                    document_id=src_id,
                    requirement_id=task.requirement_id,
                    source_path=(source_paths_by_id or {}).get(src_id, src_id),
                )
                out.extend(parsed.atoms)
                if source_issues is not None:
                    source_issues.extend(f"{src_id}: {issue}" for issue in parsed.issues)
                if parsed.issues:
                    self.coverage.mark_scan_partial(src_id)
            self.governance.record_step(
                "log_agent",
                "log_kv_parse",
                "log_scan",
                task.entity_id,
                f"{len(out)} atoms; {len(source_issues or []) - issues_before} parsing issues",
                decision="parse_issues" if len(source_issues or []) > issues_before else "accepted",
            )
            return out
        return []


def flip_needs_ids(flip_set: set[str]) -> set[str]:
    return flip_set
