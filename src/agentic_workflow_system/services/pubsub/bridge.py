"""Cross-system bridge: backend ↔ native MCP ↔ external MCP over one bus.

Any participant publishes :class:`Envelope` messages. The bridge adds helpers
for MCP tool traffic and request/response correlation so external MCP servers
participate without sharing process memory with the backend.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from typing import Any
from uuid import uuid4

from agentic_workflow_system.services.pubsub.channels import (
    external_mcp_channel,
    mcp_channel,
    reply_channel,
    service_channel,
)
from agentic_workflow_system.services.pubsub.interface import (
    Envelope,
    MessageSource,
    PubSubService,
)

logger = logging.getLogger(__name__)

Handler = Callable[[Envelope], Awaitable[None] | None]


class PubSubBridge:
    """Thin façade over :class:`PubSubService` with MCP-aware helpers."""

    def __init__(
        self,
        bus: PubSubService,
        *,
        component_id: str = "backend",
        source: MessageSource = MessageSource.BACKEND,
    ) -> None:
        self.bus = bus
        self.component_id = component_id
        self.source = source
        self._handlers: dict[str, list[Handler]] = {}
        self._listener_tasks: list[asyncio.Task[None]] = []
        self._stop = asyncio.Event()

    async def publish(
        self,
        channel: str,
        type: str,
        payload: dict[str, Any] | None = None,
        *,
        correlation_id: str | None = None,
        reply_to: str | None = None,
        meta: dict[str, Any] | None = None,
        source: MessageSource | None = None,
        source_id: str | None = None,
    ) -> Envelope:
        return await self.bus.publish_event(
            channel,
            type,
            payload,
            source=source or self.source,
            source_id=source_id or self.component_id,
            correlation_id=correlation_id,
            reply_to=reply_to,
            meta=meta,
        )

    async def publish_mcp_event(
        self,
        server_id: str,
        type: str,
        payload: dict[str, Any] | None = None,
        *,
        external: bool = False,
        correlation_id: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> Envelope:
        ch = (
            external_mcp_channel(server_id)
            if external
            else mcp_channel(server_id)
        )
        source = MessageSource.EXTERNAL_MCP if external else MessageSource.MCP
        return await self.publish(
            ch,
            type,
            payload,
            correlation_id=correlation_id,
            meta=meta,
            source=source,
            source_id=server_id,
        )

    async def publish_service_event(
        self,
        service: str,
        type: str,
        payload: dict[str, Any] | None = None,
        *,
        correlation_id: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> Envelope:
        return await self.publish(
            service_channel(service),
            type,
            payload,
            correlation_id=correlation_id,
            meta=meta,
            source=MessageSource.SERVICE,
            source_id=service,
        )

    async def publish_tool_call(
        self,
        server_id: str,
        tool: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        external: bool = False,
        correlation_id: str | None = None,
        await_reply: bool = False,
        timeout: float = 30.0,
    ) -> Envelope | None:
        """Announce an MCP tool invocation on the bus; optionally wait for a reply."""
        corr = correlation_id or str(uuid4())
        reply = reply_channel(corr) if await_reply else None
        await self.publish_mcp_event(
            server_id,
            "tool_call",
            {
                "tool": tool,
                "arguments": dict(arguments or {}),
            },
            external=external,
            correlation_id=corr,
            meta={"reply_to": reply} if reply else None,
        )
        if not await_reply or reply is None:
            return None
        return await self.wait_for(
            reply,
            timeout=timeout,
            correlation_id=corr,
            type_filter="tool_result",
        )

    async def publish_tool_result(
        self,
        server_id: str,
        tool: str,
        result: Any,
        *,
        external: bool = False,
        correlation_id: str | None = None,
        error: str | None = None,
        reply_to: str | None = None,
    ) -> Envelope:
        payload = {"tool": tool, "result": result, "error": error}
        if reply_to:
            return await self.publish(
                reply_to,
                "tool_result",
                payload,
                correlation_id=correlation_id,
                source=MessageSource.EXTERNAL_MCP if external else MessageSource.MCP,
                source_id=server_id,
            )
        return await self.publish_mcp_event(
            server_id,
            "tool_result",
            payload,
            external=external,
            correlation_id=correlation_id,
        )

    def on(self, channel: str, handler: Handler) -> None:
        self._handlers.setdefault(channel, []).append(handler)

    async def start_listeners(self, channels: list[str] | None = None) -> None:
        """Background-listen on registered handler channels (plus extras)."""
        watch = sorted(set(channels or []) | set(self._handlers))
        if not watch:
            return
        self._stop.clear()
        for ch in watch:
            self._listener_tasks.append(asyncio.create_task(self._listen(ch)))

    async def stop_listeners(self) -> None:
        self._stop.set()
        for task in self._listener_tasks:
            task.cancel()
        for task in self._listener_tasks:
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._listener_tasks.clear()

    async def _listen(self, channel: str) -> None:
        try:
            async for envelope in self.bus.subscribe(channel):
                if self._stop.is_set():
                    break
                for handler in list(self._handlers.get(channel, [])):
                    try:
                        result = handler(envelope)
                        if asyncio.iscoroutine(result):
                            await result
                    except Exception:
                        logger.exception("pubsub handler failed on %s", channel)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("pubsub listener died on %s", channel)

    async def wait_for(
        self,
        channel: str,
        *,
        timeout: float = 30.0,
        type_filter: str | None = None,
        correlation_id: str | None = None,
    ) -> Envelope | None:
        """Block until a matching envelope arrives or ``timeout`` elapses."""

        async def _next() -> Envelope:
            async for envelope in self.bus.subscribe(channel):
                if type_filter and envelope.type != type_filter:
                    continue
                if correlation_id and envelope.correlation_id != correlation_id:
                    continue
                return envelope
            raise RuntimeError("subscription ended without a message")

        try:
            return await asyncio.wait_for(_next(), timeout=timeout)
        except TimeoutError:
            return None

    def subscribe(
        self,
        channels: str | list[str],
        *,
        patterns: bool = False,
    ) -> AsyncIterator[Envelope]:
        return self.bus.subscribe(channels, patterns=patterns)
