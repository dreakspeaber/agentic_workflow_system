"""Shared fixtures/mocks for the ``llm_generate`` service test module."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest


class _AsyncCM:
    def __init__(self, client: Any) -> None:
        self._client = client

    async def __aenter__(self) -> Any:
        return self._client

    async def __aexit__(self, *args: object) -> None:
        return None


@pytest.fixture
def mock_aioboto3_session() -> MagicMock:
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
        del kwargs
        if service_name == "bedrock-runtime":
            return _AsyncCM(bedrock)
        if service_name == "polly":
            return _AsyncCM(polly)
        raise AssertionError(f"unexpected service {service_name}")

    session.client = MagicMock(side_effect=_client)
    return session


@pytest.fixture
def mock_google_client() -> MagicMock:
    usage = SimpleNamespace(
        prompt_token_count=2, candidates_token_count=4, total_token_count=6
    )

    def _response(text: str = "Hello from Gemini.", *, with_audio: bool = True) -> Any:
        parts: list[Any] = [SimpleNamespace(inline_data=None, text=text)]
        if with_audio:
            parts.append(
                SimpleNamespace(
                    inline_data=SimpleNamespace(
                        data=b"GEMINI_AUDIO", mime_type="audio/pcm"
                    ),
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
