"""Native MCP pub/sub tool registration."""

from __future__ import annotations

import asyncio
import os

import pytest

os.environ["AWS_PUBSUB_ADAPTER"] = "memory"

from agentic_workflow_system.mcp.server import build_mcp_server, create_bridge
from agentic_workflow_system.services.pubsub import MessageSource, mcp_channel


@pytest.mark.asyncio
async def test_mcp_tools_registered() -> None:
    bridge = create_bridge()
    await bridge.bus.connect()
    server = build_mcp_server(bridge)
    tools = await server.list_tools()
    names = {t.name for t in tools}
    assert {
        "pubsub_publish",
        "pubsub_publish_mcp",
        "pubsub_wait",
        "pubsub_channel_helpers",
        "pubsub_ping",
    } <= names
    await bridge.bus.close()


@pytest.mark.asyncio
async def test_pubsub_publish_mcp_tool() -> None:
    bridge = create_bridge()
    await bridge.bus.connect()
    server = build_mcp_server(bridge)

    async def _reader():
        async for env in bridge.subscribe(mcp_channel("native")):
            return env
        raise AssertionError("empty")

    task = asyncio.create_task(_reader())
    await asyncio.sleep(0.01)
    result = await server.call_tool(
        "pubsub_publish_mcp",
        {"type": "ready", "payload_json": '{"ok": true}'},
    )
    # call_tool may return structured content; ensure bus got the message
    env = await asyncio.wait_for(task, timeout=2)
    assert env.source is MessageSource.MCP
    assert env.payload.get("ok") is True
    assert result is not None
    await bridge.bus.close()
