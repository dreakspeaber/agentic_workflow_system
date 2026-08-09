"""Google GenAI LLM generate adapter.

Uses the ``google-genai`` SDK (async client) for multimodal
text / media / voice-in conversations and optional native audio out when the
selected model supports ``response_modalities`` including ``AUDIO``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from google import genai
from google.genai import types

from agentic_workflow_system.services.llm_generate.interface import (
    ContentPart,
    GenerateChunk,
    GenerateRequest,
    GenerateResponse,
    LLMGenerateService,
    MediaBlob,
    MediaKind,
    Message,
    Role,
    Usage,
    collect_system_text,
    conversation_messages,
)

_DEFAULT_MODEL = "gemini-2.5-flash"
_DEFAULT_VOICE_MODEL = "gemini-2.5-flash-preview-tts"


class GoogleGenaiLLMGenerateAdapter(LLMGenerateService):
    name = "google_genai"

    def __init__(
        self,
        *,
        model: str = _DEFAULT_MODEL,
        voice_model: str = _DEFAULT_VOICE_MODEL,
        api_key: str | None = None,
        client: genai.Client | None = None,
        voice_name: str | None = None,
    ) -> None:
        self._model = model
        self._voice_model = voice_model
        self._voice_name = voice_name
        self._api_key = api_key
        self._client = client

    @property
    def client(self) -> genai.Client:
        if self._client is None:
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        model = self._resolve_model(request)
        contents = self._to_contents(conversation_messages(request))
        config = self._build_config(request)

        raw = await self.client.aio.models.generate_content(
            model=model,
            contents=contents,
            config=config,
        )

        text, voice = self._extract_outputs(raw, request)
        return GenerateResponse(
            text=text,
            voice=voice,
            model=model,
            usage=self._extract_usage(raw),
            raw=raw,
        )

    async def generate_stream(
        self, request: GenerateRequest
    ) -> AsyncIterator[GenerateChunk]:
        model = self._resolve_model(request)
        contents = self._to_contents(conversation_messages(request))
        config = self._build_config(request)

        text_parts: list[str] = []
        voice_parts: list[bytes] = []
        last_chunk: Any | None = None

        stream = await self.client.aio.models.generate_content_stream(
            model=model,
            contents=contents,
            config=config,
        )

        async for chunk in stream:
            last_chunk = chunk
            text_delta, voice_delta = self._extract_chunk_deltas(chunk)
            if text_delta and request.wants_text:
                text_parts.append(text_delta)
                yield GenerateChunk(text_delta=text_delta)
            if voice_delta and request.wants_voice:
                voice_parts.append(voice_delta)
                yield GenerateChunk(voice_delta=voice_delta)

        text = "".join(text_parts) or None
        voice: MediaBlob | None = None
        if voice_parts:
            voice = MediaBlob(
                kind=MediaKind.AUDIO,
                mime_type="audio/pcm",
                data=b"".join(voice_parts),
            )
        elif last_chunk is not None:
            text_from_raw, voice_from_raw = self._extract_outputs(last_chunk, request)
            text = text or text_from_raw
            voice = voice_from_raw

        yield GenerateChunk(
            done=True,
            response=GenerateResponse(
                text=text,
                voice=voice if request.wants_voice else None,
                model=model,
                usage=self._extract_usage(last_chunk) if last_chunk is not None else None,
                raw=last_chunk,
            ),
        )

    def _resolve_model(self, request: GenerateRequest) -> str:
        if request.model:
            return request.model
        if request.wants_voice and not request.wants_text:
            return self._voice_model
        return self._model

    def _build_config(self, request: GenerateRequest) -> types.GenerateContentConfig:
        kwargs: dict[str, Any] = {}

        system = collect_system_text(request)
        if system:
            kwargs["system_instruction"] = system
        if request.temperature is not None:
            kwargs["temperature"] = request.temperature
        if request.max_output_tokens is not None:
            kwargs["max_output_tokens"] = request.max_output_tokens

        modalities: list[str] = []
        if request.wants_text:
            modalities.append("TEXT")
        if request.wants_voice:
            modalities.append("AUDIO")
        if modalities:
            kwargs["response_modalities"] = modalities

        if request.wants_voice:
            voice_name = request.voice_id or self._voice_name
            if voice_name:
                kwargs["speech_config"] = types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(
                            voice_name=voice_name
                        )
                    )
                )

        return types.GenerateContentConfig(**kwargs)

    def _to_contents(self, messages: list[Message]) -> list[types.Content]:
        return [self._to_content(message) for message in messages]

    def _to_content(self, message: Message) -> types.Content:
        role = "user" if message.role is Role.USER else "model"
        return types.Content(
            role=role,
            parts=[self._to_part(part) for part in message.parts],
        )

    def _to_part(self, part: ContentPart) -> types.Part:
        if part.text is not None:
            return types.Part.from_text(text=part.text)

        assert part.media is not None
        media = part.media
        if media.data is not None:
            return types.Part.from_bytes(data=media.data, mime_type=media.mime_type)
        assert media.uri is not None
        return types.Part.from_uri(file_uri=media.uri, mime_type=media.mime_type)

    def _extract_outputs(
        self, raw: Any, request: GenerateRequest
    ) -> tuple[str | None, MediaBlob | None]:
        text = getattr(raw, "text", None) or None
        voice: MediaBlob | None = None

        candidates = getattr(raw, "candidates", None) or []
        for candidate in candidates:
            content = getattr(candidate, "content", None)
            parts = getattr(content, "parts", None) or []
            for part in parts:
                inline = getattr(part, "inline_data", None)
                if inline is None:
                    continue
                data = getattr(inline, "data", None)
                mime = getattr(inline, "mime_type", None) or "audio/pcm"
                if data and (mime.startswith("audio/") or request.wants_voice):
                    voice = MediaBlob(
                        kind=MediaKind.AUDIO,
                        mime_type=mime,
                        data=data if isinstance(data, bytes) else bytes(data),
                    )

        if not request.wants_text:
            # Still keep text if the API returned a transcript alongside audio.
            pass
        if not request.wants_voice:
            voice = None
        return text, voice

    @staticmethod
    def _extract_chunk_deltas(chunk: Any) -> tuple[str | None, bytes | None]:
        text_delta = getattr(chunk, "text", None) or None
        voice_delta: bytes | None = None

        candidates = getattr(chunk, "candidates", None) or []
        for candidate in candidates:
            content = getattr(candidate, "content", None)
            parts = getattr(content, "parts", None) or []
            for part in parts:
                inline = getattr(part, "inline_data", None)
                if inline is None:
                    continue
                data = getattr(inline, "data", None)
                mime = getattr(inline, "mime_type", None) or ""
                if data and (not mime or mime.startswith("audio/")):
                    voice_delta = data if isinstance(data, bytes) else bytes(data)
        return text_delta, voice_delta

    @staticmethod
    def _extract_usage(raw: Any) -> Usage | None:
        meta = getattr(raw, "usage_metadata", None)
        if meta is None:
            return None
        input_tokens = getattr(meta, "prompt_token_count", None)
        output_tokens = getattr(meta, "candidates_token_count", None)
        total_tokens = getattr(meta, "total_token_count", None)
        if input_tokens is None and output_tokens is None and total_tokens is None:
            return None
        return Usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
        )
