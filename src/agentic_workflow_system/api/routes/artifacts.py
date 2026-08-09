"""HTTP surface for artifact CRUD."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from agentic_workflow_system.api.deps import get_artifact_store_dep, get_bridge
from agentic_workflow_system.services.artifacts import (
    ArtifactCreate,
    ArtifactFilter,
    ArtifactStore,
    ArtifactUpdate,
)
from agentic_workflow_system.services.pubsub import PubSubBridge, service_channel

router = APIRouter(prefix="/api/artifacts", tags=["artifacts"])


class CreateBody(BaseModel):
    run_id: str
    name: str
    content: Any = None
    step_id: str | None = None
    kind: str = "info"
    meta: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)
    id: str | None = None


class UpdateBody(BaseModel):
    name: str | None = None
    content: Any = None
    kind: str | None = None
    step_id: str | None = None
    meta: dict[str, Any] | None = None
    tags: list[str] | None = None


@router.post("")
async def create_artifact(
    body: CreateBody,
    store: ArtifactStore = Depends(get_artifact_store_dep),
    bridge: PubSubBridge = Depends(get_bridge),
) -> dict[str, Any]:
    artifact = await store.create(ArtifactCreate(**body.model_dump()))
    await bridge.publish(
        service_channel("artifacts"),
        "artifact_created",
        {"artifact_id": artifact.id, "run_id": artifact.run_id, "step_id": artifact.step_id},
    )
    return artifact.model_dump(mode="json")


@router.get("/{artifact_id}")
async def get_artifact(
    artifact_id: str,
    store: ArtifactStore = Depends(get_artifact_store_dep),
) -> dict[str, Any]:
    artifact = await store.get(artifact_id)
    if artifact is None:
        raise HTTPException(status_code=404, detail="artifact not found")
    return artifact.model_dump(mode="json")


@router.patch("/{artifact_id}")
async def update_artifact(
    artifact_id: str,
    body: UpdateBody,
    store: ArtifactStore = Depends(get_artifact_store_dep),
    bridge: PubSubBridge = Depends(get_bridge),
) -> dict[str, Any]:
    updated = await store.update(
        artifact_id,
        ArtifactUpdate(**body.model_dump(exclude_unset=True)),
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="artifact not found")
    await bridge.publish(
        service_channel("artifacts"),
        "artifact_updated",
        {"artifact_id": artifact_id, "version": updated.version},
    )
    return updated.model_dump(mode="json")


@router.delete("/{artifact_id}")
async def delete_artifact(
    artifact_id: str,
    store: ArtifactStore = Depends(get_artifact_store_dep),
    bridge: PubSubBridge = Depends(get_bridge),
) -> dict[str, Any]:
    deleted = await store.delete(artifact_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="artifact not found")
    await bridge.publish(
        service_channel("artifacts"),
        "artifact_deleted",
        {"artifact_id": artifact_id},
    )
    return {"ok": True, "artifact_id": artifact_id}


@router.get("")
async def list_artifacts(
    run_id: str | None = None,
    step_id: str | None = None,
    kind: str | None = None,
    name: str | None = None,
    tags: list[str] = Query(default=[]),
    limit: int = 100,
    offset: int = 0,
    store: ArtifactStore = Depends(get_artifact_store_dep),
) -> dict[str, Any]:
    items = await store.list(
        ArtifactFilter(
            run_id=run_id,
            step_id=step_id,
            kind=kind,
            name=name,
            tags=tags,
            limit=limit,
            offset=offset,
        )
    )
    return {"count": len(items), "artifacts": [a.model_dump(mode="json") for a in items]}
