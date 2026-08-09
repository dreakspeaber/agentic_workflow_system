"""Native MCP tools for artifact CRUD."""

from __future__ import annotations

import json
from typing import Any

from mcp.server import MCPServer

from agentic_workflow_system.services.artifacts import (
    ArtifactCreate,
    ArtifactFilter,
    ArtifactStore,
    ArtifactUpdate,
)
from agentic_workflow_system.services.pubsub import PubSubBridge, service_channel


def _parse_json_object(raw: str, *, field: str) -> dict[str, Any]:
    try:
        data = json.loads(raw) if raw else {}
    except json.JSONDecodeError as exc:
        raise ValueError(f"{field} must be valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{field} must decode to a JSON object")
    return data


def _parse_json_value(raw: str, *, field: str) -> Any:
    if raw == "":
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{field} must be valid JSON: {exc}") from exc


def register_artifact_tools(
    server: MCPServer[Any],
    store: ArtifactStore,
    bridge: PubSubBridge | None = None,
) -> None:
    @server.tool()
    async def artifact_create(
        run_id: str,
        name: str,
        content_json: str = "null",
        step_id: str = "",
        kind: str = "info",
        meta_json: str = "{}",
        tags_json: str = "[]",
        artifact_id: str = "",
    ) -> dict[str, Any]:
        """Create an artifact / info record produced on a workflow step."""
        meta = _parse_json_object(meta_json, field="meta_json")
        try:
            tags = json.loads(tags_json) if tags_json else []
        except json.JSONDecodeError as exc:
            raise ValueError(f"tags_json must be valid JSON: {exc}") from exc
        if not isinstance(tags, list):
            raise ValueError("tags_json must decode to a JSON array")
        content = _parse_json_value(content_json, field="content_json")
        artifact = await store.create(
            ArtifactCreate(
                id=artifact_id or None,
                run_id=run_id,
                name=name,
                content=content,
                step_id=step_id or None,
                kind=kind,
                meta=meta,
                tags=[str(t) for t in tags],
            )
        )
        if bridge is not None:
            await bridge.bus.connect()
            await bridge.publish(
                service_channel("artifacts"),
                "artifact_created",
                {"artifact_id": artifact.id, "run_id": run_id, "step_id": step_id or None},
            )
        return artifact.model_dump(mode="json")

    @server.tool()
    async def artifact_get(artifact_id: str) -> dict[str, Any]:
        """Fetch one artifact by id."""
        artifact = await store.get(artifact_id)
        if artifact is None:
            return {"ok": False, "error": "not_found", "artifact_id": artifact_id}
        return {"ok": True, "artifact": artifact.model_dump(mode="json")}

    @server.tool()
    async def artifact_update(
        artifact_id: str,
        name: str = "",
        content_json: str = "",
        kind: str = "",
        step_id: str = "",
        meta_json: str = "",
        tags_json: str = "",
    ) -> dict[str, Any]:
        """Update fields on an existing artifact (omit a field to leave it unchanged)."""
        patch: dict[str, Any] = {}
        if name:
            patch["name"] = name
        if content_json != "":
            patch["content"] = _parse_json_value(content_json, field="content_json")
        if kind:
            patch["kind"] = kind
        if step_id:
            patch["step_id"] = step_id
        if meta_json != "":
            patch["meta"] = _parse_json_object(meta_json, field="meta_json")
        if tags_json != "":
            try:
                tags = json.loads(tags_json)
            except json.JSONDecodeError as exc:
                raise ValueError(f"tags_json must be valid JSON: {exc}") from exc
            if not isinstance(tags, list):
                raise ValueError("tags_json must decode to a JSON array")
            patch["tags"] = [str(t) for t in tags]
        updated = await store.update(artifact_id, ArtifactUpdate(**patch))
        if updated is None:
            return {"ok": False, "error": "not_found", "artifact_id": artifact_id}
        if bridge is not None:
            await bridge.bus.connect()
            await bridge.publish(
                service_channel("artifacts"),
                "artifact_updated",
                {"artifact_id": artifact_id, "version": updated.version},
            )
        return {"ok": True, "artifact": updated.model_dump(mode="json")}

    @server.tool()
    async def artifact_delete(artifact_id: str) -> dict[str, Any]:
        """Delete an artifact by id."""
        deleted = await store.delete(artifact_id)
        if deleted and bridge is not None:
            await bridge.bus.connect()
            await bridge.publish(
                service_channel("artifacts"),
                "artifact_deleted",
                {"artifact_id": artifact_id},
            )
        return {"ok": deleted, "artifact_id": artifact_id}

    @server.tool()
    async def artifact_list(
        run_id: str = "",
        step_id: str = "",
        kind: str = "",
        name: str = "",
        tags_json: str = "[]",
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        """List / filter artifacts created on any step of a run."""
        try:
            tags = json.loads(tags_json) if tags_json else []
        except json.JSONDecodeError as exc:
            raise ValueError(f"tags_json must be valid JSON: {exc}") from exc
        if not isinstance(tags, list):
            raise ValueError("tags_json must decode to a JSON array")
        items = await store.list(
            ArtifactFilter(
                run_id=run_id or None,
                step_id=step_id or None,
                kind=kind or None,
                name=name or None,
                tags=[str(t) for t in tags],
                limit=limit,
                offset=offset,
            )
        )
        return {
            "ok": True,
            "count": len(items),
            "artifacts": [a.model_dump(mode="json") for a in items],
        }
