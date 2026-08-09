"""Native MCP server: pub/sub, artifact CRUD, and objective decomposition tools.

External MCP servers stay independent; agents (or the backend) can still fan
their activity onto the same bus via these tools or the REST API.
"""

from __future__ import annotations

import json
import os
from typing import Any

from mcp.server import MCPServer

from agentic_workflow_system.mcp_server.artifact_tools import register_artifact_tools
from agentic_workflow_system.mcp_server.objective_tools import register_objective_tools
from agentic_workflow_system.services.artifacts import (
    ArtifactStore,
    get_artifact_store,
)
from agentic_workflow_system.services.objectives import (
    ObjectiveService,
    get_objective_service,
)
from agentic_workflow_system.services.pubsub import (
    MessageSource,
    PubSubBridge,
    channel,
    create_pubsub,
    events_channel,
    external_mcp_channel,
    mcp_channel,
    service_channel,
    system_channel,
)

SERVER_ID = os.environ.get("AWS_MCP_SERVER_ID", "native")


def create_bridge() -> PubSubBridge:
    bus = create_pubsub()
    return PubSubBridge(
        bus,
        component_id=SERVER_ID,
        source=MessageSource.MCP,
    )


def build_mcp_server(
    bridge: PubSubBridge | None = None,
    *,
    artifacts: ArtifactStore | None = None,
    objectives: ObjectiveService | None = None,
) -> MCPServer[Any]:
    """Build an :class:`MCPServer` with pub/sub, artifact, and objective tools."""
    bridge = bridge or create_bridge()
    artifacts = artifacts or get_artifact_store()
    objectives = objectives or get_objective_service(bridge=bridge)

    server = MCPServer(
        name="agentic-workflow-native",
        instructions=(
            "Native tools for the agentic workflow system: shared Redis pub/sub, "
            "CRUD for any artifact/info created on a step, and objective "
            "decomposition that plans high-level work then Prefect-runs and "
            "adapts steps from each work-run result."
        ),
    )

    @server.tool()
    async def pubsub_publish(
        channel_name: str,
        type: str,
        payload_json: str = "{}",
        correlation_id: str = "",
        reply_to: str = "",
    ) -> dict[str, Any]:
        """Publish a JSON envelope onto a bus channel.

        ``payload_json`` must be a JSON object string.
        """
        await bridge.bus.connect()
        try:
            payload = json.loads(payload_json) if payload_json else {}
        except json.JSONDecodeError as exc:
            raise ValueError(f"payload_json must be valid JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError("payload_json must decode to a JSON object")
        envelope = await bridge.publish(
            channel_name,
            type,
            payload,
            correlation_id=correlation_id or None,
            reply_to=reply_to or None,
        )
        return envelope.model_dump(mode="json")

    @server.tool()
    async def pubsub_publish_mcp(
        type: str,
        payload_json: str = "{}",
        server_id: str = "",
        external: bool = False,
        correlation_id: str = "",
    ) -> dict[str, Any]:
        """Publish onto the MCP-scoped channel for ``server_id`` (default: this server)."""
        await bridge.bus.connect()
        try:
            payload = json.loads(payload_json) if payload_json else {}
        except json.JSONDecodeError as exc:
            raise ValueError(f"payload_json must be valid JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError("payload_json must decode to a JSON object")
        envelope = await bridge.publish_mcp_event(
            server_id or SERVER_ID,
            type,
            payload,
            external=external,
            correlation_id=correlation_id or None,
        )
        return envelope.model_dump(mode="json")

    @server.tool()
    async def pubsub_wait(
        channel_name: str,
        timeout_seconds: float = 30.0,
        type_filter: str = "",
        correlation_id: str = "",
    ) -> dict[str, Any]:
        """Wait for the next matching envelope on ``channel_name``."""
        await bridge.bus.connect()
        envelope = await bridge.wait_for(
            channel_name,
            timeout=timeout_seconds,
            type_filter=type_filter or None,
            correlation_id=correlation_id or None,
        )
        if envelope is None:
            return {"ok": False, "timed_out": True, "channel": channel_name}
        return {"ok": True, "timed_out": False, "envelope": envelope.model_dump(mode="json")}

    @server.tool()
    def pubsub_channel_helpers(
        scope: str = "demo",
        entity_id: str = "1",
        mcp_server_id: str = "",
        service: str = "llm_generate",
    ) -> dict[str, str]:
        """Return well-known channel names for backend / MCP / service traffic."""
        sid = mcp_server_id or SERVER_ID
        return {
            "events": events_channel(scope, entity_id),
            "mcp": mcp_channel(sid),
            "external_mcp": external_mcp_channel(sid),
            "service": service_channel(service),
            "artifacts": service_channel("artifacts"),
            "objectives": service_channel("objectives"),
            "system": system_channel("health"),
            "custom_example": channel("custom", scope, entity_id),
        }

    @server.tool()
    async def pubsub_ping() -> dict[str, Any]:
        """Health-check the bus by publishing a system ping."""
        await bridge.bus.connect()
        envelope = await bridge.publish(
            system_channel("health"),
            "ping",
            {"from": SERVER_ID},
        )
        return {
            "ok": True,
            "adapter": bridge.bus.name,
            "server_id": SERVER_ID,
            "envelope_id": envelope.id,
        }

    register_artifact_tools(server, artifacts, bridge)
    register_objective_tools(server, objectives)
    return server


def main() -> None:
    transport = os.environ.get("AWS_MCP_TRANSPORT", "streamable-http")
    host = os.environ.get("AWS_MCP_HOST", "0.0.0.0")
    port = int(os.environ.get("AWS_MCP_PORT", os.environ.get("PORT", "3200")))
    server = build_mcp_server()
    if transport == "stdio":
        server.run(transport="stdio")
    elif transport == "sse":
        server.run(transport="sse", host=host, port=port)
    else:
        server.run(
            transport="streamable-http",
            host=host,
            port=port,
            streamable_http_path="/mcp",
        )


if __name__ == "__main__":
    main()
