"""Backend API pub/sub endpoints (memory adapter)."""

from __future__ import annotations

import asyncio
import json
import os

import pytest
from httpx import ASGITransport, AsyncClient

os.environ["AWS_PUBSUB_ADAPTER"] = "memory"

from agentic_workflow_system.api.app import create_app  # noqa: E402
from agentic_workflow_system.api.deps import get_bridge, reset_bridge, reset_stores  # noqa: E402
from agentic_workflow_system.services.pubsub import MemoryPubSubAdapter, reset_pubsub  # noqa: E402


@pytest.fixture
async def client():
    await reset_pubsub()
    reset_bridge()
    reset_stores()
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac
    reset_bridge()
    reset_stores()
    await reset_pubsub()


@pytest.mark.asyncio
async def test_health(client: AsyncClient) -> None:
    res = await client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert body["pubsub_adapter"] == "memory"


@pytest.mark.asyncio
async def test_publish_and_channel_helpers(client: AsyncClient) -> None:
    helpers = await client.get("/api/pubsub/channels")
    assert helpers.status_code == 200
    assert helpers.json()["mcp"].startswith("aws:mcp:")

    res = await client.post(
        "/api/pubsub/publish",
        json={
            "channel": "aws:events:run:1",
            "type": "run_started",
            "payload": {"runId": "1"},
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["channel"] == "aws:events:run:1"
    assert body["type"] == "run_started"
    assert body["source"] == "backend"


@pytest.mark.asyncio
async def test_mcp_and_service_publish(client: AsyncClient) -> None:
    mcp = await client.post(
        "/api/pubsub/mcp/publish",
        json={
            "server_id": "native",
            "type": "ready",
            "payload": {},
        },
    )
    assert mcp.status_code == 200
    assert mcp.json()["channel"] == "aws:mcp:native:events"
    assert mcp.json()["source"] == "mcp"

    ext = await client.post(
        "/api/pubsub/mcp/publish",
        json={
            "server_id": "echo",
            "type": "tool_call",
            "payload": {"tool": "ping"},
            "external": True,
        },
    )
    assert ext.status_code == 200
    assert ext.json()["channel"] == "aws:mcp:external:echo:events"
    assert ext.json()["source"] == "external_mcp"

    svc = await client.post(
        "/api/pubsub/service/publish",
        json={"service": "llm_generate", "type": "started", "payload": {}},
    )
    assert svc.status_code == 200
    assert svc.json()["source"] == "service"


@pytest.mark.asyncio
async def test_subscribe_stream_delivers_envelope() -> None:
    """SSE route shares this bus subscribe path (ASGI stream+httpx can deadlock)."""
    await reset_pubsub()
    reset_bridge()
    bridge = await get_bridge()
    assert isinstance(bridge.bus, MemoryPubSubAdapter)

    async def _reader():
        async for envelope in bridge.subscribe("aws:sse:test"):
            return envelope
        raise AssertionError("empty")

    task = asyncio.create_task(_reader())
    for _ in range(50):
        if bridge.bus._queues:
            break
        await asyncio.sleep(0.01)
    await bridge.publish("aws:sse:test", "tick", {"n": 7})
    envelope = await asyncio.wait_for(task, timeout=2)
    assert envelope.type == "tick"
    assert envelope.payload["n"] == 7
    assert json.loads(envelope.model_dump_json())["type"] == "tick"
    reset_bridge()
    await reset_pubsub()
