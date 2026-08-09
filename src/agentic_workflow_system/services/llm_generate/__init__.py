"""LLM multimodal generate service."""

from __future__ import annotations

from agentic_workflow_system.services.llm_generate.aioboto3_adapter import (
    Aioboto3LLMGenerateAdapter,
)
from agentic_workflow_system.services.llm_generate.google_genai_adapter import (
    GoogleGenaiLLMGenerateAdapter,
)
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
    Usage,
)

ADAPTERS: dict[str, type[LLMGenerateService]] = {
    Aioboto3LLMGenerateAdapter.name: Aioboto3LLMGenerateAdapter,
    GoogleGenaiLLMGenerateAdapter.name: GoogleGenaiLLMGenerateAdapter,
}


def get_adapter(name: str, **kwargs: object) -> LLMGenerateService:
    """Instantiate a registered adapter by name (``aioboto3`` / ``google_genai``)."""
    try:
        adapter_cls = ADAPTERS[name]
    except KeyError as exc:
        known = ", ".join(sorted(ADAPTERS))
        raise ValueError(f"Unknown llm_generate adapter {name!r}. Known: {known}") from exc
    return adapter_cls(**kwargs)  # type: ignore[arg-type]


__all__ = [
    "ADAPTERS",
    "Aioboto3LLMGenerateAdapter",
    "ContentPart",
    "GenerateChunk",
    "GenerateRequest",
    "GenerateResponse",
    "GoogleGenaiLLMGenerateAdapter",
    "LLMGenerateService",
    "MediaBlob",
    "MediaKind",
    "Message",
    "OutputModality",
    "Role",
    "Usage",
    "get_adapter",
]
