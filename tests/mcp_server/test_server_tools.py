"""Native MCP tool registration and artifact / objective tools."""

from __future__ import annotations

import asyncio
import os

import pytest

os.environ["AWS_PUBSUB_ADAPTER"] = "memory"

from agentic_workflow_system.mcp_server.server import build_mcp_server, create_bridge
from agentic_workflow_system.services.artifacts import MemoryArtifactStore
from agentic_workflow_system.services.objectives import MemoryObjectiveService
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
        "artifact_create",
        "artifact_get",
        "artifact_update",
        "artifact_delete",
        "artifact_list",
        "objective_create",
        "objective_get",
        "objective_list",
        "objective_decompose",
        "objective_run",
        "objective_get_plan",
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
    env = await asyncio.wait_for(task, timeout=2)
    assert env.source is MessageSource.MCP
    assert env.payload.get("ok") is True
    assert result is not None
    await bridge.bus.close()


@pytest.mark.asyncio
async def test_artifact_crud_tools() -> None:
    bridge = create_bridge()
    await bridge.bus.connect()
    store = MemoryArtifactStore()
    server = build_mcp_server(bridge, artifacts=store)

    created = await server.call_tool(
        "artifact_create",
        {
            "run_id": "run-9",
            "name": "draft",
            "content_json": '{"body": "x"}',
            "step_id": "s1",
            "kind": "document",
            "tags_json": '["doc"]',
        },
    )
    # call_tool returns a CallToolResult; structured content varies by mcp version
    listed = await server.call_tool("artifact_list", {"run_id": "run-9"})
    assert listed is not None
    items = await store.list()
    assert len(items) == 1
    art_id = items[0].id

    got = await server.call_tool("artifact_get", {"artifact_id": art_id})
    assert got is not None
    await server.call_tool(
        "artifact_update",
        {"artifact_id": art_id, "content_json": '{"body": "y"}'},
    )
    updated = await store.get(art_id)
    assert updated is not None
    assert updated.content == {"body": "y"}
    await server.call_tool("artifact_delete", {"artifact_id": art_id})
    assert await store.get(art_id) is None
    await bridge.bus.close()


@pytest.mark.asyncio
async def test_objective_decompose_and_run_tools(prefect_db) -> None:
    bridge = create_bridge()
    await bridge.bus.connect()
    artifacts = MemoryArtifactStore()
    objectives = MemoryObjectiveService(artifacts=artifacts, bridge=bridge)
    server = build_mcp_server(bridge, artifacts=artifacts, objectives=objectives)

    created = await server.call_tool(
        "objective_create",
        {"request": "- Collect inputs\n- Produce answer"},
    )
    assert created is not None
    objs = await objectives.list()
    assert len(objs) == 1
    oid = objs[0].id

    decomposed = await server.call_tool("objective_decompose", {"objective_id": oid})
    assert decomposed is not None
    ran = await server.call_tool("objective_run", {"objective_id": oid})
    assert ran is not None
    finished = await objectives.get(oid)
    assert finished is not None
    assert finished.status == "succeeded"
    await bridge.bus.close()
