"""Tests for the LLM generate interface test kit and adapter run entrypoints."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from agentic_workflow_system.services.llm_generate import (
    Aioboto3LLMGenerateAdapter,
    GoogleGenaiLLMGenerateAdapter,
)
from agentic_workflow_system.services.llm_generate.test_kit import (
    DEFAULT_CASES,
    FakeLLMGenerateAdapter,
    TestStatus,
    run_on_adapter,
    run_on_adapters,
    run_registered_adapters,
    run_test_kit,
)


@pytest.mark.asyncio
async def test_kit_passes_on_fake_adapter() -> None:
    report = await run_test_kit(FakeLLMGenerateAdapter())
    assert report.ok
    assert report.adapter_name == "fake"
    assert report.passed == len(DEFAULT_CASES)
    assert report.failed == 0
    assert report.errors == 0


@pytest.mark.asyncio
async def test_kit_reports_failure_when_adapter_breaks_contract() -> None:
    class BrokenAdapter(FakeLLMGenerateAdapter):
        name = "broken"

        async def generate(self, request):  # type: ignore[no-untyped-def]
            from agentic_workflow_system.services.llm_generate.interface import (
                GenerateResponse,
            )

            return GenerateResponse(text=None, model="broken")

    report = await run_on_adapter(
        BrokenAdapter(), case_names=["generate_text", "adapter_has_name"]
    )
    by_name = {result.name: result for result in report.results}
    assert by_name["adapter_has_name"].status is TestStatus.PASSED
    assert by_name["generate_text"].status is TestStatus.FAILED
    assert not report.ok


@pytest.mark.asyncio
async def test_run_on_adapters_suite_summary() -> None:
    suite = await run_on_adapters(
        [FakeLLMGenerateAdapter()], case_names=["adapter_has_name"]
    )
    assert suite.ok
    assert "fake" in suite.summary()


@pytest.mark.asyncio
async def test_kit_unknown_case_name_raises() -> None:
    with pytest.raises(ValueError, match="Unknown test case"):
        await run_test_kit(FakeLLMGenerateAdapter(), case_names=["does_not_exist"])


# --- mocked provider adapters -------------------------------------------------


class _AsyncCM:
    def __init__(self, client: Any) -> None:
        self._client = client

    async def __aenter__(self) -> Any:
        return self._client

    async def __aexit__(self, *args: object) -> None:
        return None


def _mock_aioboto3_session() -> MagicMock:
    bedrock = AsyncMock()
    bedrock.converse = AsyncMock(
        return_value={
            "output": {"message": {"content": [{"text": "Hello from Bedrock."}]}},
            "usage": {"inputTokens": 3, "outputTokens": 5, "totalTokens": 8},
        }
    )

    async def _stream_events() -> Any:
        yield {"contentBlockDelta": {"delta": {"text": "Hello "}}}
        yield {"contentBlockDelta": {"delta": {"text": "from Bedrock."}}}
        yield {
            "metadata": {
                "usage": {"inputTokens": 3, "outputTokens": 5, "totalTokens": 8}
            }
        }

    async def _converse_stream(**kwargs: Any) -> dict[str, Any]:
        del kwargs
        return {"stream": _stream_events()}

    bedrock.converse_stream = AsyncMock(side_effect=_converse_stream)

    polly = AsyncMock()
    audio_stream = AsyncMock()
    audio_stream.read = AsyncMock(return_value=b"POLLY_AUDIO")
    polly.synthesize_speech = AsyncMock(return_value={"AudioStream": audio_stream})

    session = MagicMock()

    def _client(service_name: str, **kwargs: Any) -> _AsyncCM:
        if service_name == "bedrock-runtime":
            return _AsyncCM(bedrock)
        if service_name == "polly":
            return _AsyncCM(polly)
        raise AssertionError(f"unexpected service {service_name}")

    session.client = MagicMock(side_effect=_client)
    return session


def _mock_google_client() -> MagicMock:
    usage = SimpleNamespace(
        prompt_token_count=2, candidates_token_count=4, total_token_count=6
    )

    def _response(text: str = "Hello from Gemini.", *, with_audio: bool = True) -> Any:
        parts: list[Any] = [SimpleNamespace(inline_data=None, text=text)]
        if with_audio:
            parts.append(
                SimpleNamespace(
                    inline_data=SimpleNamespace(data=b"GEMINI_AUDIO", mime_type="audio/pcm"),
                    text=None,
                )
            )
        candidate = SimpleNamespace(content=SimpleNamespace(parts=parts))
        return SimpleNamespace(text=text, candidates=[candidate], usage_metadata=usage)

    class _Stream:
        def __init__(self, items: list[Any]) -> None:
            self._items = items

        def __aiter__(self) -> _Stream:
            self._iter = iter(self._items)
            return self

        async def __anext__(self) -> Any:
            try:
                return next(self._iter)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

    models = AsyncMock()
    models.generate_content = AsyncMock(return_value=_response())

    async def _stream(**kwargs: Any) -> _Stream:
        del kwargs
        return _Stream([_response(text="Hello "), _response(text="from Gemini.")])

    models.generate_content_stream = AsyncMock(side_effect=_stream)

    client = MagicMock()
    client.aio = MagicMock()
    client.aio.models = models
    return client

@pytest.mark.asyncio
async def test_kit_passes_on_mocked_aioboto3_adapter() -> None:
    adapter = Aioboto3LLMGenerateAdapter(session=_mock_aioboto3_session())
    report = await run_on_adapter(adapter)
    assert report.ok, report.summary()
    assert report.adapter_name == "aioboto3"


@pytest.mark.asyncio
async def test_kit_passes_on_mocked_google_genai_adapter() -> None:
    adapter = GoogleGenaiLLMGenerateAdapter(client=_mock_google_client())
    report = await run_on_adapter(adapter)
    assert report.ok, report.summary()
    assert report.adapter_name == "google_genai"


@pytest.mark.asyncio
async def test_run_registered_adapters_with_injected_clients() -> None:
    suite = await run_registered_adapters(
        names=["aioboto3", "google_genai"],
        adapter_kwargs={
            "aioboto3": {"session": _mock_aioboto3_session()},
            "google_genai": {"client": _mock_google_client()},
        },
        include_fake=True,
    )
    assert suite.ok, suite.summary()
    assert {r.adapter_name for r in suite.reports} == {
        "aioboto3",
        "google_genai",
        "fake",
    }
