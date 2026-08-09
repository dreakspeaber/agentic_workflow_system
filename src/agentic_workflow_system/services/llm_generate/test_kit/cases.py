"""Interface-level test cases for ``LLMGenerateService``.

Each case exercises only the public contract. Adapters that satisfy the
interface should pass these when backed by a working client (live or mocked).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from agentic_workflow_system.services.llm_generate.interface import (
    ContentPart,
    GenerateChunk,
    GenerateRequest,
    GenerateResponse,
    LLMGenerateService,
    MediaBlob,
    MediaKind,
    Message,
    OutputModality,
    Role,
)

TestCaseFn = Callable[[LLMGenerateService], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class TestCase:
    __test__ = False
    name: str
    description: str
    run: TestCaseFn


def _text_request(
    text: str = "Say hello in one short sentence.",
    *,
    system: str | None = "Be brief.",
    output_modalities: frozenset[OutputModality] | None = None,
) -> GenerateRequest:
    return GenerateRequest(
        messages=[Message(role=Role.USER, parts=[ContentPart.from_text(text)])],
        system=system,
        output_modalities=output_modalities
        or frozenset({OutputModality.TEXT}),
        max_output_tokens=64,
        temperature=0.0,
    )


def _tiny_png() -> bytes:
    # 1x1 transparent PNG
    return (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
        b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
    )


async def case_adapter_has_name(service: LLMGenerateService) -> None:
    assert isinstance(service.name, str) and service.name.strip(), (
        "adapter.name must be a non-empty string"
    )


async def case_generate_text(service: LLMGenerateService) -> None:
    response = await service.generate(_text_request())
    assert isinstance(response, GenerateResponse), "generate must return GenerateResponse"
    assert response.text is not None and response.text.strip(), (
        "text modality generate must return non-empty text"
    )


async def case_generate_with_image_media(service: LLMGenerateService) -> None:
    request = GenerateRequest(
        messages=[
            Message(
                role=Role.USER,
                parts=[
                    ContentPart.from_text("Describe this image in three words."),
                    ContentPart.from_media(
                        MediaBlob(
                            kind=MediaKind.IMAGE,
                            mime_type="image/png",
                            data=_tiny_png(),
                            filename="pixel.png",
                        )
                    ),
                ],
            )
        ],
        output_modalities=frozenset({OutputModality.TEXT}),
        max_output_tokens=64,
        temperature=0.0,
    )
    response = await service.generate(request)
    assert isinstance(response, GenerateResponse)
    assert response.text is not None and response.text.strip(), (
        "text+image generate must return non-empty text"
    )


async def case_generate_with_voice_input(service: LLMGenerateService) -> None:
    request = GenerateRequest(
        messages=[
            Message(
                role=Role.USER,
                parts=[
                    ContentPart.from_voice(data=b"RIFF....WAVEfmt ", mime_type="audio/wav"),
                    ContentPart.from_text("Transcribe or summarize what you heard."),
                ],
            )
        ],
        output_modalities=frozenset({OutputModality.TEXT}),
        max_output_tokens=64,
        temperature=0.0,
    )
    response = await service.generate(request)
    assert isinstance(response, GenerateResponse)
    assert response.text is not None and response.text.strip(), (
        "voice+text generate must return non-empty text"
    )


async def case_generate_voice_output(service: LLMGenerateService) -> None:
    request = _text_request(
        "Say the word hello.",
        output_modalities=frozenset({OutputModality.TEXT, OutputModality.VOICE}),
    )
    response = await service.generate(request)
    assert isinstance(response, GenerateResponse)
    assert response.voice is not None, "voice modality must return a voice MediaBlob"
    assert response.voice.kind is MediaKind.AUDIO
    assert response.voice.data or response.voice.uri, "voice blob needs data or uri"
    assert response.voice.mime_type.startswith("audio/"), (
        f"voice mime_type should be audio/*, got {response.voice.mime_type!r}"
    )


async def case_generate_stream_completes(service: LLMGenerateService) -> None:
    chunks: list[GenerateChunk] = []
    async for chunk in service.generate_stream(_text_request()):
        assert isinstance(chunk, GenerateChunk), "stream must yield GenerateChunk"
        chunks.append(chunk)

    assert chunks, "generate_stream must yield at least one chunk"
    done_chunks = [c for c in chunks if c.done]
    assert done_chunks, "generate_stream must emit a done=True chunk"
    final = done_chunks[-1]
    assert final.response is not None, "final done chunk must include response"
    assert isinstance(final.response, GenerateResponse)
    assert final.response.text is not None and final.response.text.strip(), (
        "streamed text response must be non-empty"
    )


async def case_generate_stream_text_deltas(service: LLMGenerateService) -> None:
    text_pieces: list[str] = []
    final: GenerateResponse | None = None

    async for chunk in service.generate_stream(_text_request()):
        if chunk.text_delta:
            text_pieces.append(chunk.text_delta)
        if chunk.done and chunk.response is not None:
            final = chunk.response

    assert final is not None, "stream must finish with a response"
    if text_pieces:
        assert "".join(text_pieces) == (final.text or ""), (
            "concatenated text_delta values must match final response.text"
        )
    else:
        # Some adapters only attach full text on the done chunk.
        assert final.text is not None and final.text.strip()


DEFAULT_CASES: tuple[TestCase, ...] = (
    TestCase(
        name="adapter_has_name",
        description="Adapter exposes a non-empty name",
        run=case_adapter_has_name,
    ),
    TestCase(
        name="generate_text",
        description="Text request returns non-empty text",
        run=case_generate_text,
    ),
    TestCase(
        name="generate_with_image_media",
        description="Text + image media returns non-empty text",
        run=case_generate_with_image_media,
    ),
    TestCase(
        name="generate_with_voice_input",
        description="Voice input + text returns non-empty text",
        run=case_generate_with_voice_input,
    ),
    TestCase(
        name="generate_voice_output",
        description="Text+voice modalities return audio output",
        run=case_generate_voice_output,
    ),
    TestCase(
        name="generate_stream_completes",
        description="Stream ends with done chunk and response",
        run=case_generate_stream_completes,
    ),
    TestCase(
        name="generate_stream_text_deltas",
        description="Stream text deltas match final text when present",
        run=case_generate_stream_text_deltas,
    ),
)
