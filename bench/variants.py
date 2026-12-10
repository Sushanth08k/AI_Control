from __future__ import annotations

import time
from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field

from bench.generator import GeneratedBenchmarkCase
from src.evaluation.agents.governance import GovernanceController
from src.evaluation.agents.llm_client import GeminiLLMClient, GeminiOperationError
from src.evaluation.agents.orchestrator import EvidenceOrchestrator
from src.evaluation.compiler import RequirementIRCompiler
from src.evaluation.coverage import CoverageRegistry
from src.evaluation.evaluator import ControlEvaluator, Verdict
from src.evaluation.evidence import EvidenceAtom, EvidenceType, SpeechAct
from src.file_connector import ExtractedContentUnit


class JudgeVerdictSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdict: Literal["PASS", "FAIL", "INCONCLUSIVE"]
    cited_evidence_ids: List[str] = Field(default_factory=list)
    reasoning: str


def eval_m2_llm_judge(
    case: GeneratedBenchmarkCase,
    model_name: str = "gemini-2.5-flash",
    llm_client: Optional[GeminiLLMClient] = None,
) -> tuple[Verdict, Dict[str, object]]:
    """
    B5 / M2: Real Gemini API LLM-as-judge baseline (E3 spec).
    Never uses stubs or fabricated responses.
    """
    client = llm_client or GeminiLLMClient(model_name=model_name)
    ev_lines = [
        f"- id={a.atom_id} [{a.aspect}/{a.source_id}] {a.attribute}={a.value} quote={a.provenance.quote or ''}"
        for a in case.atoms
    ]
    prompt = (
        "You are a compliance control auditor. Decide whether the control requirement is PASS, FAIL, or INCONCLUSIVE.\n"
        "Rules:\n"
        "- PASS only if all required evidence confirms compliance.\n"
        "- FAIL if evidence shows a violation or expired exception.\n"
        "- INCONCLUSIVE if required evidence is missing, partial, conflicting, or only an acknowledgement/conditional consent.\n"
        f"Requirement: {case.requirement.requirement_text}\n"
        f"Entity: {case.entity_id}\n"
        f"AsOf: {case.as_of}\n"
        "Evidence:\n" + ("\n".join(ev_lines) if ev_lines else "(no evidence found)")
    )
    t0 = time.perf_counter()
    try:
        res = client.generate_structured(prompt, JudgeVerdictSchema, use_cache=True)
        meta = {
            "provider": client.provider,
            "model_name": client.model_name,
            "cache_hit": res.cache_hit,
            "input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "error": None,
        }
        return Verdict(res.data.verdict), meta
    except GeminiOperationError as exc:
        return Verdict.INCONCLUSIVE, {
            "provider": client.provider,
            "model_name": client.model_name,
            "cache_hit": False,
            "input_tokens": 0,
            "output_tokens": 0,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "error": exc.code,
        }


def eval_m5_no_critic(
    case: GeneratedBenchmarkCase,
    db_registry,
    cov_reg: CoverageRegistry,
    doc_chunks: List[ExtractedContentUnit],
    log_lines: Dict[str, List[str]],
    binder,
) -> Verdict:
    """M5: M4 without EvidenceCritic grounding/injection guard."""
    comp = RequirementIRCompiler()
    ir = comp.compile_all([case.requirement])[0]
    orch = EvidenceOrchestrator(
        db_registry=db_registry,
        coverage=cov_reg,
        governance=GovernanceController(),
        mode="M4",
        max_seeking_passes=2,
    )
    orch.binder = binder
    orig_audit = orch.critic.audit_atoms

    def _unfiltered(atoms, source_chunks=None, **kwargs):
        for a in atoms:
            a.approved_by_critic = True
        return atoms, []

    orch.critic.audit_atoms = _unfiltered  # type: ignore[method-assign]
    res = orch.evaluate_requirement(
        ir, case.entity_id, doc_chunks=doc_chunks, log_lines_by_source=log_lines, as_of=case.as_of
    )
    orch.critic.audit_atoms = orig_audit  # type: ignore[method-assign]
    return res.result.verdict


def eval_m6_no_speech_act_guard(
    case: GeneratedBenchmarkCase,
    cov_reg: CoverageRegistry,
) -> Verdict:
    """M6: M4 without Speech-Act Guard (treats ACKNOWLEDGEMENT & CONDITIONAL_CONSENT as APPROVAL)."""
    comp = RequirementIRCompiler()
    ir = comp.compile_all([case.requirement])[0]
    mutated: List[EvidenceAtom] = []
    for a in case.atoms:
        b = a.model_copy(deep=True)
        if b.speech_act in (SpeechAct.ACKNOWLEDGEMENT, SpeechAct.CONDITIONAL_CONSENT):
            b.speech_act = SpeechAct.APPROVAL
            b.evidence_type = EvidenceType.ATTESTATION
        mutated.append(b)
    ev = ControlEvaluator(coverage=cov_reg)
    return ev.evaluate(ir, case.entity_id, mutated, as_of=case.as_of).verdict


def eval_m7_no_aspect_sufficiency(
    case: GeneratedBenchmarkCase,
    cov_reg: CoverageRegistry,
) -> Verdict:
    """M7: M4 without Multi-Aspect Sufficiency (DATA alone sufficient; ignores missing PROOF)."""
    comp = RequirementIRCompiler()
    ir = comp.compile_all([case.requirement])[0]
    ir.sufficiency_profile.required_aspects = ["DATA"]
    ev = ControlEvaluator(coverage=cov_reg)
    return ev.evaluate(ir, case.entity_id, case.atoms, as_of=case.as_of).verdict
