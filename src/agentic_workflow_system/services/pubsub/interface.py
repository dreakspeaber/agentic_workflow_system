"""Pub/sub service contract.

A shared Redis (or in-memory) bus that fans events across the backend API,
internal services, the native MCP server, and external MCP servers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Sequence
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class MessageSource(StrEnum):
    """Where an envelope originated."""

    BACKEND = "backend"
    SERVICE = "service"
    MCP = "mcp"
    EXTERNAL_MCP = "external_mcp"
    SYSTEM = "system"


class Envelope(BaseModel):
    """Canonical wire message for the agentic workflow bus."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(default_factory=lambda: str(uuid4()))
    channel: str
    type: str
    source: MessageSource = MessageSource.SYSTEM
    source_id: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    correlation_id: str | None = None
    reply_to: str | None = None
    ts: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    meta: dict[str, Any] = Field(default_factory=dict)

    def to_wire(self) -> str:
        return self.model_dump_json()

    @classmethod
    def from_wire(cls, raw: str | bytes) -> Envelope:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return cls.model_validate_json(raw)


class PubSubService(ABC):
    """Adapter contract for publish / subscribe."""

    name: str

    @abstractmethod
    async def connect(self) -> None:
        """Establish underlying connections (idempotent)."""

    @abstractmethod
    async def close(self) -> None:
        """Release resources."""

    @abstractmethod
    async def publish(self, envelope: Envelope) -> int:
        """Publish ``envelope``; return approximate subscriber count when known."""

    @abstractmethod
    def subscribe(
        self,
        channels: str | Sequence[str],
        *,
        patterns: bool = False,
    ) -> AsyncIterator[Envelope]:
        """Yield envelopes for one or more channels (or glob patterns)."""

    async def publish_event(
        self,
        channel: str,
        type: str,
        payload: dict[str, Any] | None = None,
        *,
        source: MessageSource = MessageSource.SYSTEM,
        source_id: str | None = None,
        correlation_id: str | None = None,
        reply_to: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> Envelope:
        """Convenience: build an envelope and publish it."""
        envelope = Envelope(
            channel=channel,
            type=type,
            source=source,
            source_id=source_id,
            payload=payload or {},
            correlation_id=correlation_id,
            reply_to=reply_to,
            meta=meta or {},
        )
        await self.publish(envelope)
        return envelope
