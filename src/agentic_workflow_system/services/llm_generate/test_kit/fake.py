"""In-memory adapter that satisfies ``LLMGenerateService`` for kit self-tests."""

from __future__ import annotations

from collections.abc import AsyncIterator

from agentic_workflow_system.services.llm_generate.interface import (
    GenerateChunk,
    GenerateRequest,
    GenerateResponse,
    LLMGenerateService,
    MediaBlob,
    MediaKind,
    Usage,
)


class FakeLLMGenerateAdapter(LLMGenerateService):
    """Deterministic adapter used to exercise the test kit without network I/O."""

    name = "fake"

    def __init__(
        self,
        *,
        text: str = "Hello from the fake adapter.",
        voice_bytes: bytes = b"FAKE_AUDIO",
        voice_mime_type: str = "audio/wav",
        stream_chunks: list[str] | None = None,
    ) -> None:
        self._text = text
        self._voice_bytes = voice_bytes
        self._voice_mime_type = voice_mime_type
        self._stream_chunks = list(stream_chunks or ["Hello ", "from ", "the fake adapter."])
        self.calls: list[str] = []

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        self.calls.append("generate")
        return self._build_response(request)

    async def generate_stream(
        self, request: GenerateRequest
    ) -> AsyncIterator[GenerateChunk]:
        self.calls.append("generate_stream")
        if request.wants_text:
            for piece in self._stream_chunks:
                yield GenerateChunk(text_delta=piece)

        response = self._build_response(request)
        if request.wants_voice and response.voice and response.voice.data:
            yield GenerateChunk(voice_delta=response.voice.data)

        yield GenerateChunk(done=True, response=response)

    def _build_response(self, request: GenerateRequest) -> GenerateResponse:
        voice: MediaBlob | None = None
        if request.wants_voice:
            voice = MediaBlob(
                kind=MediaKind.AUDIO,
                mime_type=self._voice_mime_type,
                data=self._voice_bytes,
            )
        return GenerateResponse(
            text=self._text if request.wants_text else None,
            voice=voice,
            model="fake-model",
            usage=Usage(input_tokens=1, output_tokens=1, total_tokens=2),
            raw={"echo_modalities": sorted(m.value for m in request.output_modalities)},
        )
