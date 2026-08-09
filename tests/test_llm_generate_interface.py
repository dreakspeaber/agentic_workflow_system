from __future__ import annotations

import pytest
from pydantic import ValidationError

from agentic_workflow_system.services import SERVICE_MODULES
from agentic_workflow_system.services.llm_generate import (
    ADAPTERS,
    ContentPart,
    GenerateRequest,
    MediaBlob,
    MediaKind,
    Message,
    OutputModality,
    Role,
    get_adapter,
)
from agentic_workflow_system.services.llm_generate.interface import (
    collect_system_text,
    conversation_messages,
)


def test_service_registry_includes_llm_generate() -> None:
    names = {module.__name__.rsplit(".", 1)[-1] for module in SERVICE_MODULES}
    assert "llm_generate" in names


def test_adapters_registered() -> None:
    assert set(ADAPTERS) == {"aioboto3", "google_genai"}
    assert get_adapter("aioboto3").name == "aioboto3"
    assert get_adapter("google_genai").name == "google_genai"


def test_content_part_requires_exactly_one_payload() -> None:
    with pytest.raises(ValidationError):
        ContentPart()
    with pytest.raises(ValidationError):
        ContentPart(text="hi", media=MediaBlob(kind=MediaKind.IMAGE, mime_type="image/png", data=b"x"))


def test_voice_helper_and_request_modalities() -> None:
    voice = ContentPart.from_voice(data=b"abcd", mime_type="audio/wav")
    assert voice.media is not None
    assert voice.media.kind is MediaKind.AUDIO

    request = GenerateRequest(
        messages=[
            Message(role=Role.SYSTEM, parts=[ContentPart.from_text("Be brief.")]),
            Message(
                role=Role.USER,
                parts=[
                    voice,
                    ContentPart.from_text("What did I say?"),
                    ContentPart.from_media(
                        MediaBlob(kind=MediaKind.IMAGE, mime_type="image/png", data=b"\x89PNG")
                    ),
                ],
            ),
        ],
        output_modalities=frozenset({OutputModality.TEXT, OutputModality.VOICE}),
        system="Also stay helpful.",
    )

    assert request.wants_text and request.wants_voice
    assert collect_system_text(request) == "Also stay helpful.\n\nBe brief."
    assert len(conversation_messages(request)) == 1
