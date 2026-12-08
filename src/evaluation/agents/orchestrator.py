from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

from ...db_connector import BankDatabaseRegistry
from ...file_connector import ExtractedContentUnit
from ..binder import SchemaBinder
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
        as_of: str = "2026-12-01",
    ) -> OrchestrationReport:
        doc_chunks = doc_chunks or []
        log_lines_by_source = log_lines_by_source or {}
        audit_start = len(self.governance.audit_log)
        collected_atoms: List[EvidenceAtom] = list(pre_supplied_atoms or [])
        tasks_dispatched: List[EvidenceTask] = []

        binding = self.binder.bind(ir, db_registry=self.db_registry)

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
                self._dispatch_task(task, binding, doc_chunks, log_lines_by_source)
            )

        chunks_for_critic = doc_chunks if doc_chunks else None
        approved, _ = self.critic.audit_atoms(collected_atoms, source_chunks=chunks_for_critic)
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
                extra = self._dispatch_task(task, binding, doc_chunks, log_lines_by_source, top_k=6)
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

            approved, _ = self.critic.audit_atoms(collected_atoms, source_chunks=chunks_for_critic)
            res = self.evaluator.evaluate(ir, entity_id, approved, as_of=as_of)
            res = self.explainer.explain_and_verify(ir, entity_id, approved, res)
            if res.verdict != Verdict.INCONCLUSIVE:
                stop_reason = "verdict_resolved"

        res.sensitivity = self.sensitivity.analyze(ir, entity_id, approved, res)
        res.explanation_text = self.narrator.narrate(res)

        case_steps = self.governance.audit_log[audit_start:]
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
            seeking_passes=seeking_passes,
            stop_reason=stop_reason,
            tasks_dispatched=tasks_dispatched,
            audit_steps_count=len(self.governance.audit_log),
            llm_agent_calls_made=len(llm_steps),
            llm_cache_hits=cache_hits,
            llm_replay_calls=replay_calls,
            agent_outputs_rejected=rejected,
            agent_outputs_overridden=overridden,
            sql_queries_executed=sql_execs,
            doc_chunks_retrieved=doc_rets,
        )

    def _dispatch_task(
        self,
        task: EvidenceTask,
        binding,
        doc_chunks: List[ExtractedContentUnit],
        log_lines_by_source: Dict[str, List[str]],
        top_k: int = 3,
    ) -> List[EvidenceAtom]:
        if task.aspect == "DATA" and binding is not None and self.db_registry is not None:
            conn = self.db_registry.connectors.get(binding.db_key)
            if conn:
                sql_agent = SQLEvidenceAgent(conn, self.governance, llm_client=self.llm_client)
                return sql_agent.execute_task(task, binding).atoms
        elif task.aspect in ("PROOF", "ATTESTATION", "PROCEDURE") and doc_chunks:
            return self.doc_agent.retrieve_and_type(task, doc_chunks, top_k=top_k).atoms
        elif task.aspect == "LOG" and log_lines_by_source:
            self.governance.check_permission("log_agent", "log_kv_parse")
            out: List[EvidenceAtom] = []
            for src_id, lines in log_lines_by_source.items():
                out.extend(self.log_extractor.extract_from_lines(src_id, lines))
            self.governance.record_step("log_agent", "log_kv_parse", "log_scan", task.entity_id, f"{len(out)} atoms")
            return out
        return []


def flip_needs_ids(flip_set: set[str]) -> set[str]:
    return flip_set
