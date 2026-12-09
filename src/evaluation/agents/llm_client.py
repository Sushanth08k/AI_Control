from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Generic, Literal, Optional, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .governance import sha256_text

ModelT = TypeVar("ModelT", bound=BaseModel)


class DocumentInterpretation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requirement_id: str
    source_id: str
    source_entity_id: Optional[str] = None
    matched_entity_id: Optional[str] = None
    evidence_type: Literal["observation", "assertion", "attestation", "acknowledgement"]
    speech_act: Literal[
        "approval",
        "denial",
        "request",
        "acknowledgement",
        "conditional_consent",
        "observation",
        "unknown",
    ]
    actor: Optional[str] = None
    target: Optional[str] = None
    event: Optional[str] = None
    event_time: Optional[str] = None
    conditions: list[str] = Field(default_factory=list)
    exact_quote: str
    confidence: float = Field(ge=0.0, le=1.0)
    uncertainty_reasons: list[str] = Field(default_factory=list)


class CrossSourceInterpretation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence_ids: list[str]
    relationship: Literal["supports", "contradicts", "contextualizes", "unrelated", "unclear"]
    contradiction_detected: bool
    explanation: str
    unresolved_questions: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)


class SchemaBindingSuggestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    db_key: str
    table_name: str
    entity_id_column: str
    rationale: str
    confidence: float = Field(ge=0.0, le=1.0)


class ConnectionCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ok: bool


class GeminiOperationError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class GeminiUsageStats(BaseModel):
    provider: str = "google_gemini"
    model_name: str
    actual_api_calls: int = 0
    valid_responses: int = 0
    cache_hits: int = 0
    retry_attempts: int = 0
    api_failures: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    last_status: Literal[
        "not_used", "not_configured", "api_succeeded", "cache_only", "api_failed"
    ] = "not_used"


@dataclass(frozen=True)
class StructuredLLMResult(Generic[ModelT]):
    data: ModelT
    cache_hit: bool
    input_tokens: int
    output_tokens: int
    latency_ms: float


class GeminiLLMClient:
    """Gemini Developer API client with structured validation and context-bound caching."""

    provider = "google_gemini"

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        cache_dir: str | Path | None = None,
        cache_enabled: bool = True,
        timeout_seconds: float = 30.0,
        max_attempts: int = 3,
        backoff_initial_seconds: float = 0.5,
        backoff_max_seconds: float = 4.0,
        client: Any = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._api_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY")
        if self._api_key is not None:
            self._api_key = self._api_key.strip()
        configured_model = model_name or os.getenv("GEMINI_MODEL") or "gemini-3.8-flash"
        self.model_name = configured_model.strip() or "gemini-3.8-flash"
        if cache_dir is None:
            local_app_data = os.getenv("LOCALAPPDATA")
            cache_root = (
                Path(local_app_data) / "AI_Control" / "llm_cache" / "gemini"
                if local_app_data
                else Path.home() / ".cache" / "ai_control" / "gemini"
            )
            self.cache_dir = cache_root
        else:
            self.cache_dir = Path(cache_dir)
        self.cache_enabled = cache_enabled
        self.timeout_seconds = timeout_seconds
        self.max_attempts = max(1, max_attempts)
        self.backoff_initial_seconds = max(0.0, backoff_initial_seconds)
        self.backoff_max_seconds = max(self.backoff_initial_seconds, backoff_max_seconds)
        self._client = client
        self._sleep = sleep_fn
        self._stats = GeminiUsageStats(model_name=self.model_name)
        self._stats_lock = threading.Lock()

    @property
    def stats(self) -> GeminiUsageStats:
        with self._stats_lock:
            return self._stats.model_copy(deep=True)

    def record_validation_failure(self) -> None:
        with self._stats_lock:
            self._stats.api_failures += 1
            self._stats.last_status = "api_failed"

    def validate_connection(self) -> bool:
        result = self.generate_structured(
            "Return JSON with ok set to true to verify Gemini API connectivity.",
            ConnectionCheck,
            use_cache=False,
        )
        return result.data.ok

    def interpret_document(self, prompt: str) -> StructuredLLMResult[DocumentInterpretation]:
        return self.generate_structured(prompt, DocumentInterpretation)

    def interpret_cross_source(
        self, prompt: str
    ) -> StructuredLLMResult[CrossSourceInterpretation]:
        return self.generate_structured(prompt, CrossSourceInterpretation)

    def suggest_schema_binding(
        self, prompt: str
    ) -> StructuredLLMResult[SchemaBindingSuggestion]:
        return self.generate_structured(prompt, SchemaBindingSuggestion)

    def generate_structured(
        self,
        prompt: str,
        response_model: type[ModelT],
        *,
        use_cache: bool = True,
    ) -> StructuredLLMResult[ModelT]:
        schema = response_model.model_json_schema()
        schema_hash = sha256_text(json.dumps(schema, sort_keys=True))
        context_hash = sha256_text(prompt)
        cache_key = sha256_text(
            f"{self.provider}:{self.model_name}:{schema_hash}:{context_hash}"
        )
        cache_file = self.cache_dir / f"{cache_key}.json"

        if self.cache_enabled and use_cache and cache_file.exists():
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                if (
                    cached.get("provider") != self.provider
                    or cached.get("model_name") != self.model_name
                    or cached.get("schema_hash") != schema_hash
                    or cached.get("context_hash") != context_hash
                ):
                    raise ValueError("Cache metadata does not match request context.")
                data = response_model.model_validate_json(cached["response_json"])
            except (OSError, ValueError, TypeError, ValidationError, json.JSONDecodeError):
                self._record_failure()
                raise GeminiOperationError(
                    "invalid_cache",
                    "A cached Gemini response failed context or schema validation.",
                ) from None
            with self._stats_lock:
                self._stats.cache_hits += 1
                self._stats.last_status = "cache_only"
            return StructuredLLMResult(
                data=data,
                cache_hit=True,
                input_tokens=0,
                output_tokens=0,
                latency_ms=0.0,
            )

        try:
            client = self._get_client()
        except GeminiOperationError:
            self._record_failure("not_configured")
            raise

        config = {
            "temperature": 0,
            "response_mime_type": "application/json",
            "response_json_schema": schema,
        }
        response: Any = None
        request_latency_ms = 0.0
        for attempt in range(1, self.max_attempts + 1):
            started = time.perf_counter()
            with self._stats_lock:
                self._stats.actual_api_calls += 1
            try:
                response = client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=config,
                )
                request_latency_ms += (time.perf_counter() - started) * 1000
                break
            except Exception as exc:
                request_latency_ms += (time.perf_counter() - started) * 1000
                if attempt < self.max_attempts and self._is_retryable(exc):
                    with self._stats_lock:
                        self._stats.retry_attempts += 1
                    self._sleep(self._retry_delay(attempt, exc))
                    continue
                with self._stats_lock:
                    self._stats.latency_ms += request_latency_ms
                self._record_failure()
                raise GeminiOperationError(
                    self._error_code(exc),
                    f"Gemini request failed ({self._error_code(exc)}).",
                ) from None

        input_tokens, output_tokens = self._usage_tokens(response)
        with self._stats_lock:
            self._stats.input_tokens += input_tokens
            self._stats.output_tokens += output_tokens
            self._stats.latency_ms += request_latency_ms
            self._stats.last_status = "api_succeeded"

        try:
            response_text = getattr(response, "text", None)
            if not isinstance(response_text, str) or not response_text.strip():
                raise ValueError("Gemini returned no structured response text.")
            data = response_model.model_validate_json(response_text)
        except (ValueError, TypeError, ValidationError, json.JSONDecodeError):
            self._record_failure()
            raise GeminiOperationError(
                "invalid_structured_response",
                "Gemini returned invalid JSON or a response that violated the required schema.",
            ) from None
        with self._stats_lock:
            self._stats.valid_responses += 1

        if self.cache_enabled and use_cache:
            self._write_cache(
                cache_file,
                {
                    "provider": self.provider,
                    "model_name": self.model_name,
                    "schema_hash": schema_hash,
                    "context_hash": context_hash,
                    "response_json": data.model_dump_json(),
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                },
            )
        return StructuredLLMResult(
            data=data,
            cache_hit=False,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=request_latency_ms,
        )

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise GeminiOperationError(
                "missing_api_key",
                "GEMINI_API_KEY is not configured.",
            )
        try:
            from google import genai
            from google.genai import types

            self._client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(
                    timeout=int(self.timeout_seconds * 1000),
                    retry_options=types.HttpRetryOptions(
                        attempts=1,
                        http_status_codes=[],
                    ),
                ),
            )
            return self._client
        except GeminiOperationError:
            raise
        except Exception:
            raise GeminiOperationError(
                "client_initialization_failed",
                "Gemini client initialization failed.",
            ) from None

    @staticmethod
    def _usage_tokens(response: Any) -> tuple[int, int]:
        usage = getattr(response, "usage_metadata", None)
        return (
            int(getattr(usage, "prompt_token_count", 0) or 0),
            int(getattr(usage, "candidates_token_count", 0) or 0),
        )

    def _record_failure(self, status: str = "api_failed") -> None:
        with self._stats_lock:
            self._stats.api_failures += 1
            self._stats.last_status = status

    def _retry_delay(self, attempt: int, exc: Exception) -> float:
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", {}) or {}
        retry_after = headers.get("Retry-After") or headers.get("retry-after")
        if retry_after:
            try:
                return min(self.backoff_max_seconds, max(0.0, float(retry_after)))
            except (TypeError, ValueError):
                pass
        return min(
            self.backoff_max_seconds,
            self.backoff_initial_seconds * (2 ** (attempt - 1)),
        )

    @staticmethod
    def _http_status(exc: Exception) -> Optional[int]:
        response = getattr(exc, "response", None)
        raw_status = (
            getattr(exc, "status_code", None)
            or getattr(response, "status_code", None)
            or getattr(exc, "code", None)
        )
        try:
            return int(raw_status)
        except (TypeError, ValueError):
            return None

    @classmethod
    def _is_retryable(cls, exc: Exception) -> bool:
        status = cls._http_status(exc)
        if status in {408, 429, 500, 502, 503, 504}:
            return True
        name = type(exc).__name__.casefold()
        return any(token in name for token in ("timeout", "connectionerror", "connecterror"))

    @classmethod
    def _error_code(cls, exc: Exception) -> str:
        status = cls._http_status(exc)
        if status == 429:
            return "rate_limited"
        if status in {401, 403}:
            return "authentication_failed"
        if status is not None:
            return f"http_{status}"
        name = type(exc).__name__.casefold()
        if "timeout" in name:
            return "timeout"
        if "connection" in name or "connect" in name:
            return "connection_error"
        return "request_error"

    @staticmethod
    def _write_cache(path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_suffix(".tmp")
        temporary_path.write_text(json.dumps(payload), encoding="utf-8")
        temporary_path.replace(path)


class CachedLLMClient:
    """Explicit deterministic test/benchmark stub; never selected as the M4 provider."""

    def __init__(
        self,
        cache_dir: str | Path = "data/llm_cache",
        model_name: str = "deterministic-replay",
        backend_fn: Optional[Callable[[str], str]] = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.model_name = model_name
        self.backend_fn = backend_fn
        self.provider = "offline_replay"

    def complete(self, prompt: str) -> tuple[str, bool, str]:
        """Returns (response_text, from_cache, prompt_hash)."""
        p_hash = sha256_text(f"{self.model_name}::temp=0::{prompt}")
        cache_file = self.cache_dir / f"{p_hash}.json"
        if cache_file.exists():
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            return data["response"], True, p_hash

        if self.backend_fn is None:
            raise RuntimeError(
                f"Offline cache miss for prompt hash {p_hash} and no live LLM backend configured."
            )

        resp = self.backend_fn(prompt)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(
            json.dumps({"model": self.model_name, "prompt_hash": p_hash, "response": resp}, indent=2),
            encoding="utf-8",
        )
        return resp, False, p_hash


def default_agent_backend(prompt: str) -> str:
    """Deterministic schema-constrained offline replay backend for M4 agents."""
    low = prompt.lower()
    if "generate_readonly_sql" in low:
        # Extract table, columns, entity_col, entity_id from structured prompt
        import re
        tbl_m = re.search(r"table=([a-zA-Z0-9_]+)", prompt)
        cols_m = re.search(r"columns=([^\n]+)", prompt)
        ecol_m = re.search(r"entity_col=([a-zA-Z0-9_]+)", prompt)
        eid_m = re.search(r"entity_id=([^\s\n]+)", prompt)
        tbl = tbl_m.group(1) if tbl_m else "records"
        cols = cols_m.group(1).strip() if cols_m else "*"
        ecol = ecol_m.group(1) if ecol_m else "entity_id"
        eid = eid_m.group(1) if eid_m else "*"
        if eid == "*":
            sql = f"SELECT {cols} FROM {tbl} LIMIT 100"
            cc = f"SELECT {cols} FROM {tbl} LIMIT 100"
        else:
            sql = f"SELECT {cols} FROM {tbl} WHERE {ecol} = '{eid}' LIMIT 10"
            cc = f"SELECT {cols} FROM {tbl} WHERE {ecol} = '{eid}' LIMIT 10"
        return json.dumps({"sql": sql, "cross_check_sql": cc})

    if "classify_speech_act" in low:
        from ..speech_acts import SpeechActClassifier
        body = prompt.split("TEXT:\n", 1)[-1] if "TEXT:\n" in prompt else prompt
        clf = SpeechActClassifier(mode="rules")
        act, conf, _ = clf.classify(body)
        # Handle subtle paraphrases that simple rules might mark UNKNOWN/OBSERVATION
        if act.value in ("unknown", "observation"):
            b_low = body.lower()
            if any(k in b_low for k in ("sign off", "signed off", "authorize", "authorized", "waiver granted", "ok to proceed", "greenlight")):
                if not any(neg in b_low for neg in ("cannot", "not ", "pending", "once ", "subject to", "until ")):
                    return json.dumps({"speech_act": "approval", "confidence": 0.85})
            if any(k in b_low for k in ("noted", "logged", "receipt", "on my radar", "will take a look", "circling back")):
                return json.dumps({"speech_act": "acknowledgement", "confidence": 0.85})
            if any(k in b_low for k in ("only if", "as long as", "contingent", "provided we", "on condition")):
                return json.dumps({"speech_act": "conditional_consent", "confidence": 0.85})
        return json.dumps({"speech_act": act.value, "confidence": conf})

    # Proof narration
    if "summarize this proof tree" in low:
        body = prompt.split(":\n", 1)[-1] if ":\n" in prompt else prompt
        return body.strip()

    return json.dumps({"status": "ok"})
