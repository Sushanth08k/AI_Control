from __future__ import annotations

import os

import pytest

from src.evaluation.agents.llm_client import GeminiLLMClient, GeminiOperationError


pytestmark = pytest.mark.skipif(
    not os.getenv("GEMINI_API_KEY") or os.getenv("GEMINI_LIVE_SMOKE") != "1",
    reason="Set GEMINI_API_KEY and GEMINI_LIVE_SMOKE=1 to opt into the live Gemini smoke test.",
)


def test_live_gemini_structured_connection_check():
    client = GeminiLLMClient(
        cache_enabled=False,
        max_attempts=3,
        backoff_initial_seconds=1.0,
        backoff_max_seconds=4.0,
    )
    try:
        assert client.validate_connection() is True
    except GeminiOperationError as exc:
        stats = client.stats
        assert stats.valid_responses == 0
        assert stats.api_failures == 1
        pytest.fail(
            "Live Gemini request failed after "
            f"{stats.actual_api_calls} attempts ({stats.retry_attempts} retries); "
            f"error_code={exc.code}, valid_responses={stats.valid_responses}."
        )

    stats = client.stats
    assert 1 <= stats.actual_api_calls <= 3
    assert stats.retry_attempts == stats.actual_api_calls - 1
    assert stats.valid_responses == 1
    assert stats.api_failures == 0
    assert stats.provider == "google_gemini"
