from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from src.evaluation.agents.document_agent import DocumentEvidenceAgent
from src.evaluation.agents.critic import EvidenceCritic
from src.evaluation.agents.governance import EvidenceTask, GovernanceController
from src.evaluation.agents.llm_client import (
    CachedLLMClient,
    ConnectionCheck,
    GeminiLLMClient,
    GeminiOperationError,
)
from src.evaluation.agents.orchestrator import EvidenceOrchestrator
from src.evaluation.binder import SchemaBinder
from src.evaluation.compiler import RequirementIRCompiler
from src.evaluation.evaluator import Verdict
from src.evaluation.evidence import EvidenceAtom, EvidenceProvenance, SpeechAct
from src.db_connector import BankDatabaseRegistry
from src.file_connector import ExtractedContentUnit
from src.models import ControlRequirement, ModalityType


class FakeModel:
    def __init__(self, callback):
        self.callback = callback
        self.calls = 0

    def generate_content(self, **kwargs):
        self.calls += 1
        value = self.callback(**kwargs)
        if isinstance(value, Exception):
            raise value
        return value


class RateLimitError(Exception):
    status_code = 429

    def __init__(self):
        super().__init__("rate limited")
        self.response = SimpleNamespace(headers={"Retry-After": "0"})


class ServiceUnavailableError(Exception):
    status_code = 503


def _response(value: dict):
    return SimpleNamespace(
        text=json.dumps(value),
        usage_metadata=SimpleNamespace(prompt_token_count=17, candidates_token_count=9),
    )


def _client(callback, **kwargs) -> tuple[GeminiLLMClient, FakeModel]:
    model = FakeModel(callback)
    cache_enabled = kwargs.pop("cache_enabled", False)
    return (
        GeminiLLMClient(
            client=SimpleNamespace(models=model),
            cache_enabled=cache_enabled,
            **kwargs,
        ),
        model,
    )


def _doc_response(prompt: str, speech_act: str, evidence_type: str, quote: str | None = None):
    def field(name: str) -> str:
        return next(line.split("=", 1)[1] for line in prompt.splitlines() if line.startswith(name + "="))

    passage = prompt.split("passage:\n", 1)[1]
    return _response(
        {
            "requirement_id": field("requirement_id"),
            "source_id": field("source_id"),
            "source_entity_id": None if field("source_entity_id") == "null" else field("source_entity_id"),
            "matched_entity_id": None if field("matched_entity_id") == "null" else field("matched_entity_id"),
            "evidence_type": evidence_type,
            "speech_act": speech_act,
            "actor": "Risk Officer",
            "target": "Control exception",
            "event": "exception decision",
            "event_time": None,
            "conditions": [],
            "exact_quote": quote or passage,
            "confidence": 0.94,
            "uncertainty_reasons": [],
        }
    )


def _unit(text: str, *, role: str = "correspondence", entities: list[str] | None = None):
    return ExtractedContentUnit(
        document_id="doc-1",
        document_name="evidence.eml",
        source_path="evidence.eml",
        file_type="eml",
        content_unit_id="fragment-1",
        content_type="email_body",
        extracted_text=text,
        content_hash="content-hash",
        source_role=role,
        applicable_entities=entities or [],
    )


def _task(entity_id: str = "VULN-1001"):
    return EvidenceTask(
        requirement_id="REQ-1",
        entity_id=entity_id,
        atom_id="need-1",
        aspect="PROOF",
        description="approval for the vulnerability exception",
    )


def test_gemini_structured_success_and_usage_stats():
    client, model = _client(lambda **_: _response({"ok": True}))
    result = client.generate_structured("connect", ConnectionCheck)
    assert result.data.ok is True
    assert model.calls == 1
    assert client.stats.actual_api_calls == 1
    assert client.stats.input_tokens == 17
    assert client.stats.output_tokens == 9


def test_gemini_cache_is_bound_to_exact_prompt_and_response_schema(tmp_path):
    cache_dir = tmp_path / "cache"
    first, first_model = _client(
        lambda **_: _response({"ok": True}),
        cache_dir=cache_dir,
        cache_enabled=True,
    )
    assert first.generate_structured("request A", ConnectionCheck).data.ok
    assert first_model.calls == 1

    should_not_run = _client(
        lambda **_: RuntimeError("cache was expected"),
        cache_dir=cache_dir,
        cache_enabled=True,
    )[0]
    cached = should_not_run.generate_structured("request A", ConnectionCheck)
    assert cached.cache_hit is True
    assert should_not_run.stats.actual_api_calls == 0

    prompt_specific = _client(
        lambda **_: _response({"ok": False}),
        cache_dir=cache_dir,
        cache_enabled=True,
    )[0]
    result = prompt_specific.generate_structured("request B", ConnectionCheck)
    assert result.cache_hit is False
    assert prompt_specific.stats.actual_api_calls == 1


def test_gemini_schema_suggestion_only_selects_a_validated_candidate():
    requirement = ControlRequirement(
        requirement_id="REQ-AMBIGUOUS",
        requirement_text="Vulnerability archive backup records must be reviewed.",
        modality=ModalityType.MANDATORY,
        action="reviewed",
        scope="Vulnerability archive backup records",
    )
    ir = RequirementIRCompiler().compile_all([requirement])[0]
    registry = BankDatabaseRegistry(".")
    resolution = SchemaBinder().resolve(ir, registry, entity_id=None)
    assert resolution.status == "ambiguous"
    assert resolution.candidates

    client, model = _client(
        lambda **_: _response(
            {
                "db_key": "bank_core",
                "table_name": "db_vulnerabilities",
                "entity_id_column": "vulnerability_id",
                "rationale": "The candidate describes vulnerability records.",
                "confidence": 0.9,
            }
        )
    )
    report = EvidenceOrchestrator(
        db_registry=registry,
        mode="M4",
        llm_client=client,
    ).evaluate_requirement(ir, "", as_of="2026-11-28")
    assert report.binding_status == "resolved"
    assert report.binding_reason.startswith("Gemini selected validated candidate")
    assert model.calls == report.actual_api_calls == 1


@pytest.mark.parametrize(
    "body",
    [
        "not-json",
        json.dumps({"ok": True, "unexpected": "field"}),
    ],
)
def test_gemini_rejects_invalid_json_and_schema(body):
    client, _ = _client(lambda **_: SimpleNamespace(text=body, usage_metadata=None))
    with pytest.raises(GeminiOperationError):
        client.generate_structured("connect", ConnectionCheck)
    assert client.stats.api_failures == 1


def test_gemini_retries_rate_limit_and_timeout_without_unbounded_retry():
    rate_limit = RateLimitError()
    attempts = [rate_limit, TimeoutError("timeout"), _response({"ok": True})]
    client, model = _client(
        lambda **_: attempts.pop(0),
        max_attempts=3,
        sleep_fn=lambda _: None,
    )
    result = client.generate_structured("connect", ConnectionCheck)
    assert result.data.ok is True
    assert model.calls == 3
    assert client.stats.actual_api_calls == 3
    assert client.stats.retry_attempts == 2


def test_gemini_retries_service_unavailable_with_exponential_backoff():
    attempts = [
        ServiceUnavailableError("temporarily unavailable"),
        ServiceUnavailableError("temporarily unavailable"),
        _response({"ok": True}),
    ]
    delays = []
    client, model = _client(
        lambda **_: attempts.pop(0),
        max_attempts=3,
        backoff_initial_seconds=0.25,
        backoff_max_seconds=1.0,
        sleep_fn=delays.append,
    )

    result = client.generate_structured("connect", ConnectionCheck)

    assert result.data.ok is True
    assert model.calls == 3
    assert delays == [0.25, 0.5]
    assert client.stats.actual_api_calls == 3
    assert client.stats.retry_attempts == 2
    assert client.stats.valid_responses == 1
    assert client.stats.api_failures == 0


def test_gemini_retry_exhaustion_and_missing_key_are_reported(monkeypatch):
    client, model = _client(
        lambda **_: TimeoutError("timeout"),
        max_attempts=2,
        sleep_fn=lambda _: None,
    )
    with pytest.raises(GeminiOperationError, match="timeout"):
        client.generate_structured("connect", ConnectionCheck)
    assert model.calls == 2
    assert client.stats.retry_attempts == 1
    assert client.stats.api_failures == 1
    assert client.stats.valid_responses == 0

    unavailable, unavailable_model = _client(
        lambda **_: ServiceUnavailableError("temporarily unavailable"),
        max_attempts=3,
        sleep_fn=lambda _: None,
    )
    with pytest.raises(GeminiOperationError) as raised:
        unavailable.generate_structured("connect", ConnectionCheck)
    assert raised.value.code == "http_503"
    assert unavailable_model.calls == 3
    assert unavailable.stats.actual_api_calls == 3
    assert unavailable.stats.retry_attempts == 2
    assert unavailable.stats.api_failures == 1
    assert unavailable.stats.valid_responses == 0

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    missing_key = GeminiLLMClient(cache_enabled=False, api_key=None)
    with pytest.raises(GeminiOperationError, match="GEMINI_API_KEY"):
        missing_key.generate_structured("connect", ConnectionCheck)
    assert missing_key.stats.actual_api_calls == 0
    assert missing_key.stats.last_status == "not_configured"


@pytest.mark.parametrize(
    ("text", "act", "evidence_type"),
    [
        ("VULN-1001 exception approved.", "approval", "attestation"),
        ("VULN-1001 received; acknowledgement only.", "acknowledgement", "acknowledgement"),
        ("VULN-1001 please approve the exception.", "request", "assertion"),
        ("VULN-1001 exception denied.", "denial", "assertion"),
        ("VULN-1001 approved once controls are in place.", "conditional_consent", "assertion"),
    ],
)
def test_document_agent_uses_structured_semantic_interpretation(text, act, evidence_type):
    client, _ = _client(
        lambda contents, **_: _doc_response(contents, act, evidence_type),
    )
    agent = DocumentEvidenceAgent(GovernanceController(), llm_client=client)
    result = agent.retrieve_and_type(_task(), [_unit(text)])
    assert len(result.atoms) == 1
    assert result.atoms[0].speech_act.value == act
    assert result.atoms[0].provenance.quote in text
    assert client.stats.actual_api_calls == 1


def test_document_agent_rejects_wrong_entity_and_procedure_as_approval():
    wrong_entity_text = "VULN-2002 exception approved."
    wrong_client, _ = _client(
        lambda contents, **_: _doc_response(contents, "approval", "attestation"),
    )
    wrong_agent = DocumentEvidenceAgent(GovernanceController(), llm_client=wrong_client)
    wrong = wrong_agent.retrieve_and_type(
        _task("VULN-1001"),
        [_unit(wrong_entity_text, entities=["VULN-1001"])],
    )
    assert wrong.atoms[0].entity_id == "UNKNOWN_ENTITY"
    assert wrong.atoms[0].provenance.source_entity_id == "VULN-2002"
    approved, _ = EvidenceCritic(GovernanceController()).audit_atoms(
        wrong.atoms,
        source_chunks=[_unit(wrong_entity_text, entities=["VULN-1001"])],
        requirement_id="REQ-1",
        entity_id="VULN-1001",
    )
    assert approved == []

    procedure_text = "VULN-1001: The approver must approve an exception before remediation."
    for role in ("procedure", "unknown"):
        procedure_client, _ = _client(
            lambda contents, **_: _doc_response(contents, "approval", "attestation"),
        )
        procedure_agent = DocumentEvidenceAgent(GovernanceController(), llm_client=procedure_client)
        procedure = procedure_agent.retrieve_and_type(
            _task(),
            [_unit(procedure_text, role=role)],
        )
        assert procedure.atoms[0].speech_act == SpeechAct.OBSERVATION
        assert procedure.atoms[0].evidence_type.value == "observation"


def test_deterministic_nonapproval_guard_cannot_be_overridden_by_gemini():
    text = "VULN-1001 please approve this exception."
    client, _ = _client(
        lambda contents, **_: _doc_response(contents, "approval", "attestation"),
    )
    agent = DocumentEvidenceAgent(GovernanceController(), llm_client=client)
    result = agent.retrieve_and_type(_task(), [_unit(text)])
    assert result.atoms[0].speech_act == SpeechAct.REQUEST
    assert result.atoms[0].evidence_type.value == "assertion"


def test_quoted_approval_in_email_reply_is_not_used_as_current_evidence():
    text = (
        "Acknowledgement only; I will review this later.\n\n"
        "On Monday, Jan 1 wrote:\n> VULN-1001 exception approved."
    )
    client, _ = _client(
        lambda contents, **_: _doc_response(contents, "approval", "attestation"),
    )
    agent = DocumentEvidenceAgent(GovernanceController(), llm_client=client)
    result = agent.retrieve_and_type(
        _task(),
        [_unit(text, entities=["VULN-1001"])],
    )
    assert result.atoms[0].speech_act == SpeechAct.ACKNOWLEDGEMENT
    assert "exception approved" not in result.atoms[0].provenance.quote.lower()


def test_m1_has_no_external_calls_and_m4_reports_mocked_gemini_calls():
    requirement = ControlRequirement(
        requirement_id="REQ-GEMINI",
        requirement_text="Vulnerability exceptions require an approval.",
        modality=ModalityType.MANDATORY,
        action="require approval",
        scope="Vulnerability exceptions",
        approval_requirement="Risk Officer",
    )
    ir = RequirementIRCompiler().compile_all([requirement])[0]
    doc = _unit("VULN-1001 exception approved.")

    m1 = EvidenceOrchestrator(mode="M1").evaluate_requirement(
        ir,
        "VULN-1001",
        doc_chunks=[doc],
    )
    assert m1.actual_api_calls == 0
    assert m1.provider == "deterministic"
    assert m1.result.verdict != Verdict.PASS

    client, _ = _client(
        lambda contents, **_: _doc_response(contents, "approval", "attestation"),
    )
    m4 = EvidenceOrchestrator(mode="M4", llm_client=client).evaluate_requirement(
        ir,
        "VULN-1001",
        doc_chunks=[doc],
    )
    assert m4.actual_api_calls > 0
    assert m4.actual_api_calls == client.stats.actual_api_calls
    assert m4.provider == "google_gemini"
    assert m4.model_status == "api_succeeded"


def test_offline_replay_client_cannot_be_selected_as_m4_backend(tmp_path):
    with pytest.raises(TypeError, match="offline replay is not an M4 backend"):
        EvidenceOrchestrator(
            mode="M4",
            llm_client=CachedLLMClient(cache_dir=tmp_path / "offline"),
        )


def test_document_api_failure_does_not_create_approval_or_pass():
    requirement = ControlRequirement(
        requirement_id="REQ-GEMINI-FAIL",
        requirement_text="Vulnerability exceptions require an approval.",
        modality=ModalityType.MANDATORY,
        action="require approval",
        scope="Vulnerability exceptions",
        approval_requirement="Risk Officer",
    )
    ir = RequirementIRCompiler().compile_all([requirement])[0]
    client, _ = _client(
        lambda **_: TimeoutError("timeout"),
        max_attempts=1,
        sleep_fn=lambda _: None,
    )
    report = EvidenceOrchestrator(mode="M4", llm_client=client).evaluate_requirement(
        ir,
        "VULN-1001",
        doc_chunks=[_unit("VULN-1001 exception approved.")],
    )
    assert report.result.verdict != Verdict.PASS
    assert report.api_failures > 0
    assert report.model_status == "api_failed"
    assert any("Gemini document interpretation failed" in issue for issue in report.source_issues)


def test_missing_key_is_visible_and_uses_no_offline_replay(tmp_path):
    requirement = ControlRequirement(
        requirement_id="REQ-GEMINI-NO-KEY",
        requirement_text="Vulnerability exceptions require an approval.",
        modality=ModalityType.MANDATORY,
        action="require approval",
        scope="Vulnerability exceptions",
        approval_requirement="Risk Officer",
    )
    ir = RequirementIRCompiler().compile_all([requirement])[0]
    client = GeminiLLMClient(
        api_key="",
        cache_enabled=False,
        cache_dir=tmp_path / "cache",
    )
    report = EvidenceOrchestrator(mode="M4", llm_client=client).evaluate_requirement(
        ir,
        "VULN-1001",
        doc_chunks=[_unit("VULN-1001 exception approved.")],
    )
    assert report.actual_api_calls == 0
    assert report.api_failures > 0
    assert report.model_status == "not_configured"
    assert report.provider == "deterministic_fallback"
    assert report.result.verdict != Verdict.PASS


def test_cross_source_interpretation_is_diagnostic_and_validated():
    requirement = ControlRequirement(
        requirement_id="REQ-CROSS",
        requirement_text="Archived batches require disposition approval.",
        modality=ModalityType.MANDATORY,
        action="archive",
        scope="Archived batches",
        approval_requirement="Data Governance Committee",
    )
    ir = RequirementIRCompiler().compile_all([requirement])[0]
    evidence = [
        EvidenceAtom(
            requirement_id=ir.requirement_id,
            entity_id="ARC-2026-041",
            attribute="status",
            value=value,
            source_id=source_id,
            aspect="LOG",
            provenance=EvidenceProvenance(
                source_id=source_id,
                source_entity_id="ARC-2026-041",
                quote=value,
            ),
        )
        for source_id, value in (("log-a", "APPROVED"), ("log-b", "DENIED"))
    ]

    def cross_response(**_):
        return _response(
            {
                "evidence_ids": [item.atom_id for item in evidence],
                "relationship": "contradicts",
                "contradiction_detected": True,
                "explanation": "The sources report opposing outcomes.",
                "unresolved_questions": ["Which source is authoritative?"],
                "confidence": 0.9,
            }
        )

    client, _ = _client(cross_response)
    report = EvidenceOrchestrator(mode="M4", llm_client=client).evaluate_requirement(
        ir,
        "ARC-2026-041",
        pre_supplied_atoms=evidence,
    )
    assert len(report.cross_source_interpretations) == 1
    assert report.cross_source_interpretations[0].contradiction_detected is True
    assert report.result.verdict != Verdict.PASS
    assert client.stats.actual_api_calls == 1

