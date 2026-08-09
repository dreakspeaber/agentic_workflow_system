"""PubSubBridge + external MCP relay."""

from __future__ import annotations

import asyncio

import pytest

from agentic_workflow_system.services.pubsub import (
    MemoryPubSubAdapter,
    MessageSource,
    PubSubBridge,
    mcp_channel,
)
from agentic_workflow_system.services.pubsub.external_mcp import ExternalMcpBusRelay


@pytest.mark.asyncio
async def test_bridge_mcp_and_service_channels() -> None:
    bus = MemoryPubSubAdapter()
    await bus.connect()
    bridge = PubSubBridge(bus, component_id="backend", source=MessageSource.BACKEND)

    async def _mcp() -> object:
        async for env in bridge.subscribe(mcp_channel("native")):
            return env
        raise AssertionError("empty")

    task = asyncio.create_task(_mcp())
    await asyncio.sleep(0.01)
    await bridge.publish_mcp_event("native", "ready", {"ok": True})
    env = await asyncio.wait_for(task, timeout=2)
    assert env.source is MessageSource.MCP
    assert env.payload["ok"] is True

    svc = await bridge.publish_service_event("llm_generate", "started", {"model": "x"})
    assert svc.channel == "aws:service:llm_generate:events"
    await bus.close()


@pytest.mark.asyncio
async def test_wait_for_timeout() -> None:
    bus = MemoryPubSubAdapter()
    await bus.connect()
    bridge = PubSubBridge(bus)
    assert await bridge.wait_for("aws:nobody", timeout=0.05) is None
    await bus.close()


@pytest.mark.asyncio
async def test_external_mcp_relay_wrap_call() -> None:
    bus = MemoryPubSubAdapter()
    await bus.connect()
    bridge = PubSubBridge(bus)
    relay = ExternalMcpBusRelay(bridge, server_id="playwright")

    seen: list[str] = []

    async def _collect() -> None:
        async for env in bridge.subscribe("aws:mcp:external:playwright:events"):
            seen.append(env.type)
            if len(seen) >= 2:
                return

    task = asyncio.create_task(_collect())
    await asyncio.sleep(0.01)

    async def caller(tool: str, args: object) -> dict[str, str]:
        return {"echo": tool}

    result = await relay.wrap_call("navigate", {"url": "https://example.com"}, caller)
    assert result == {"echo": "navigate"}
    await asyncio.wait_for(task, timeout=2)
    assert seen == ["tool_call", "tool_result"]
    await bus.close()
