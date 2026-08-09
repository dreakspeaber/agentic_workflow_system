"""LLM generate service contract.

Capabilities:
  - text + media  → text conversation
  - voice + media → voice and/or text
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class MediaKind(StrEnum):
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"
    DOCUMENT = "document"


class OutputModality(StrEnum):
    TEXT = "text"
    VOICE = "voice"


class MediaBlob(BaseModel):
    """Binary or URI-backed media payload."""

    model_config = ConfigDict(frozen=True)

    kind: MediaKind
    mime_type: str
    data: bytes | None = None
    uri: str | None = None
    filename: str | None = None

    @model_validator(mode="after")
    def _require_data_or_uri(self) -> MediaBlob:
        if self.data is None and not self.uri:
            raise ValueError("MediaBlob requires either data or uri")
        return self


class ContentPart(BaseModel):
    """A single text or media part within a message."""

    model_config = ConfigDict(frozen=True)

    text: str | None = None
    media: MediaBlob | None = None

    @model_validator(mode="after")
    def _exactly_one(self) -> ContentPart:
        if (self.text is None) == (self.media is None):
            raise ValueError("ContentPart requires exactly one of text or media")
        return self

    @classmethod
    def from_text(cls, text: str) -> ContentPart:
        return cls(text=text)

    @classmethod
    def from_media(cls, media: MediaBlob) -> ContentPart:
        return cls(media=media)

    @classmethod
    def from_voice(
        cls,
        data: bytes | None = None,
        *,
        mime_type: str = "audio/wav",
        uri: str | None = None,
        filename: str | None = None,
    ) -> ContentPart:
        return cls(
            media=MediaBlob(
                kind=MediaKind.AUDIO,
                mime_type=mime_type,
                data=data,
                uri=uri,
                filename=filename,
            )
        )


class Message(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: Role
    parts: list[ContentPart] = Field(min_length=1)


class Usage(BaseModel):
    model_config = ConfigDict(frozen=True)

    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


class GenerateRequest(BaseModel):
    """Multimodal generation request.

    Conversation turns live in ``messages``. System instructions may be set via
    ``system`` or a ``Role.SYSTEM`` message (adapters merge both).

    ``output_modalities`` controls whether the adapter returns text, voice, or both.
    Voice input is represented as ``MediaKind.AUDIO`` parts on user messages.
    """

    model_config = ConfigDict(frozen=True)

    messages: list[Message] = Field(min_length=1)
    model: str | None = None
    system: str | None = None
    output_modalities: frozenset[OutputModality] = Field(
        default_factory=lambda: frozenset({OutputModality.TEXT})
    )
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_output_tokens: int | None = Field(default=None, gt=0)
    voice_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def wants_text(self) -> bool:
        return OutputModality.TEXT in self.output_modalities

    @property
    def wants_voice(self) -> bool:
        return OutputModality.VOICE in self.output_modalities


class GenerateResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str | None = None
    voice: MediaBlob | None = None
    model: str | None = None
    usage: Usage | None = None
    raw: Any | None = None


class GenerateChunk(BaseModel):
    """Incremental stream event from ``generate_stream``."""

    model_config = ConfigDict(frozen=True)

    text_delta: str | None = None
    voice_delta: bytes | None = None
    done: bool = False
    response: GenerateResponse | None = None


class LLMGenerateService(ABC):
    """Adapter contract for multimodal LLM generation."""

    name: str

    @abstractmethod
    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        """Run a single (possibly multimodal) generation turn."""

    @abstractmethod
    def generate_stream(
        self, request: GenerateRequest
    ) -> AsyncIterator[GenerateChunk]:
        """Stream generation deltas. Final chunk may set ``done`` and ``response``."""


def collect_system_text(request: GenerateRequest) -> str | None:
    """Merge explicit system string with system-role message text parts."""
    chunks: list[str] = []
    if request.system:
        chunks.append(request.system)
    for message in request.messages:
        if message.role is not Role.SYSTEM:
            continue
        for part in message.parts:
            if part.text:
                chunks.append(part.text)
    if not chunks:
        return None
    return "\n\n".join(chunks)


def conversation_messages(request: GenerateRequest) -> list[Message]:
    """Messages excluding system-role turns (system is passed separately)."""
    return [m for m in request.messages if m.role is not Role.SYSTEM]
