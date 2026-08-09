"""Amazon Bedrock LLM generate adapter via aioboto3.

Text / media / voice-in → text uses Bedrock Runtime ``converse`` /
``converse_stream``. Voice-out is synthesized with Amazon Polly from the
model text (Bedrock Converse does not emit native speech audio).
"""

from __future__ import annotations

import mimetypes
from collections.abc import AsyncIterator
from typing import Any

import aioboto3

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

_DEFAULT_MODEL = "amazon.nova-lite-v1:0"
_DEFAULT_POLLY_VOICE = "Joanna"

_IMAGE_FORMATS = {
    "image/jpeg": "jpeg",
    "image/jpg": "jpeg",
    "image/png": "png",
    "image/gif": "gif",
    "image/webp": "webp",
}

_AUDIO_FORMATS = {
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/mp4": "mp4",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/ogg": "ogg",
    "audio/flac": "flac",
    "audio/aac": "aac",
    "audio/opus": "opus",
    "audio/webm": "webm",
    "audio/pcm": "pcm",
}

_VIDEO_FORMATS = {
    "video/mp4": "mp4",
    "video/webm": "webm",
    "video/x-matroska": "mkv",
    "video/quicktime": "mov",
    "video/x-msvideo": "avi",
    "video/mpeg": "mpeg",
}

_DOCUMENT_FORMATS = {
    "application/pdf": "pdf",
    "text/csv": "csv",
    "application/msword": "doc",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
    "application/vnd.ms-excel": "xls",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "xlsx",
    "text/html": "html",
    "text/plain": "txt",
    "text/markdown": "md",
}


class Aioboto3LLMGenerateAdapter(LLMGenerateService):
    name = "aioboto3"

    def __init__(
        self,
        *,
        model: str = _DEFAULT_MODEL,
        region_name: str | None = None,
        session: aioboto3.Session | None = None,
        polly_voice_id: str = _DEFAULT_POLLY_VOICE,
        polly_engine: str = "neural",
        polly_output_format: str = "mp3",
    ) -> None:
        self._model = model
        self._region_name = region_name
        self._session = session or aioboto3.Session()
        self._polly_voice_id = polly_voice_id
        self._polly_engine = polly_engine
        self._polly_output_format = polly_output_format

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        model = request.model or self._model
        payload = self._build_converse_kwargs(request, model)

        async with self._session.client(
            "bedrock-runtime", region_name=self._region_name
        ) as client:
            raw = await client.converse(**payload)

        text = self._extract_text(raw)
        usage = self._extract_usage(raw)
        voice: MediaBlob | None = None
        if request.wants_voice:
            if not text:
                raise RuntimeError(
                    "Voice output requested but Bedrock returned no text to synthesize"
                )
            voice = await self._synthesize_voice(text, request.voice_id)

        return GenerateResponse(
            text=text,
            voice=voice,
            model=model,
            usage=usage,
            raw=raw,
        )

    async def generate_stream(
        self, request: GenerateRequest
    ) -> AsyncIterator[GenerateChunk]:
        model = request.model or self._model
        payload = self._build_converse_kwargs(request, model)

        text_parts: list[str] = []
        usage: Usage | None = None

        async with self._session.client(
            "bedrock-runtime", region_name=self._region_name
        ) as client:
            raw = await client.converse_stream(**payload)
            stream = raw.get("stream")
            if stream is None:
                raise RuntimeError("Bedrock converse_stream returned no event stream")

            async for event in stream:
                if "contentBlockDelta" in event:
                    delta = event["contentBlockDelta"].get("delta") or {}
                    piece = delta.get("text")
                    if piece:
                        text_parts.append(piece)
                        if request.wants_text:
                            yield GenerateChunk(text_delta=piece)
                elif "metadata" in event:
                    usage = self._extract_usage(event["metadata"])

        text = "".join(text_parts) or None
        voice: MediaBlob | None = None
        if request.wants_voice:
            if not text:
                raise RuntimeError(
                    "Voice output requested but Bedrock returned no text to synthesize"
                )
            voice = await self._synthesize_voice(text, request.voice_id)
            if voice.data:
                yield GenerateChunk(voice_delta=voice.data)

        yield GenerateChunk(
            done=True,
            response=GenerateResponse(
                text=text,
                voice=voice,
                model=model,
                usage=usage,
            ),
        )

    def _build_converse_kwargs(self, request: GenerateRequest, model: str) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "modelId": model,
            "messages": [
                self._to_bedrock_message(message)
                for message in conversation_messages(request)
            ],
        }

        system = collect_system_text(request)
        if system:
            kwargs["system"] = [{"text": system}]

        inference: dict[str, Any] = {}
        if request.temperature is not None:
            inference["temperature"] = request.temperature
        if request.max_output_tokens is not None:
            inference["maxTokens"] = request.max_output_tokens
        if inference:
            kwargs["inferenceConfig"] = inference

        return kwargs

    def _to_bedrock_message(self, message: Message) -> dict[str, Any]:
        if message.role is Role.SYSTEM:
            raise ValueError("System messages must be stripped before Converse mapping")
        role = "user" if message.role is Role.USER else "assistant"
        return {
            "role": role,
            "content": [self._to_bedrock_content(part) for part in message.parts],
        }

    def _to_bedrock_content(self, part: ContentPart) -> dict[str, Any]:
        if part.text is not None:
            return {"text": part.text}

        assert part.media is not None
        media = part.media
        source = self._media_source(media)

        if media.kind is MediaKind.IMAGE:
            fmt = _IMAGE_FORMATS.get(media.mime_type.lower())
            if not fmt:
                raise ValueError(f"Unsupported image mime type for Bedrock: {media.mime_type}")
            return {"image": {"format": fmt, "source": source}}

        if media.kind is MediaKind.AUDIO:
            fmt = _AUDIO_FORMATS.get(media.mime_type.lower())
            if not fmt:
                raise ValueError(f"Unsupported audio mime type for Bedrock: {media.mime_type}")
            return {"audio": {"format": fmt, "source": source}}

        if media.kind is MediaKind.VIDEO:
            fmt = _VIDEO_FORMATS.get(media.mime_type.lower())
            if not fmt:
                raise ValueError(f"Unsupported video mime type for Bedrock: {media.mime_type}")
            return {"video": {"format": fmt, "source": source}}

        if media.kind is MediaKind.DOCUMENT:
            fmt = _DOCUMENT_FORMATS.get(media.mime_type.lower())
            if not fmt:
                # Fall back to extension from filename / uri when possible.
                guess = mimetypes.guess_extension(media.mime_type) or ""
                fmt = guess.lstrip(".") or None
            if not fmt:
                raise ValueError(
                    f"Unsupported document mime type for Bedrock: {media.mime_type}"
                )
            name = media.filename or "document"
            return {
                "document": {
                    "format": fmt,
                    "name": name.rsplit(".", 1)[0],
                    "source": source,
                }
            }

        raise ValueError(f"Unsupported media kind: {media.kind}")

    @staticmethod
    def _media_source(media: MediaBlob) -> dict[str, Any]:
        if media.data is not None:
            return {"bytes": media.data}
        assert media.uri is not None
        if media.uri.startswith("s3://"):
            return {"s3Location": {"uri": media.uri}}
        raise ValueError(
            "Bedrock media URIs must be s3:// locations when bytes are not provided"
        )

    @staticmethod
    def _extract_text(raw: dict[str, Any]) -> str | None:
        message = (raw.get("output") or {}).get("message") or {}
        parts = message.get("content") or []
        texts = [block["text"] for block in parts if isinstance(block, dict) and "text" in block]
        if not texts:
            return None
        return "".join(texts)

    @staticmethod
    def _extract_usage(raw: dict[str, Any]) -> Usage | None:
        usage = raw.get("usage")
        if not isinstance(usage, dict):
            return None
        input_tokens = usage.get("inputTokens")
        output_tokens = usage.get("outputTokens")
        total_tokens = usage.get("totalTokens")
        if input_tokens is None and output_tokens is None and total_tokens is None:
            return None
        return Usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
        )

    async def _synthesize_voice(
        self, text: str, voice_id: str | None
    ) -> MediaBlob:
        async with self._session.client("polly", region_name=self._region_name) as polly:
            result = await polly.synthesize_speech(
                Text=text,
                OutputFormat=self._polly_output_format,
                VoiceId=voice_id or self._polly_voice_id,
                Engine=self._polly_engine,
            )
            audio_stream = result["AudioStream"]
            data = await audio_stream.read()

        mime = {
            "mp3": "audio/mpeg",
            "ogg_vorbis": "audio/ogg",
            "pcm": "audio/pcm",
        }.get(self._polly_output_format, f"audio/{self._polly_output_format}")

        return MediaBlob(kind=MediaKind.AUDIO, mime_type=mime, data=data)
