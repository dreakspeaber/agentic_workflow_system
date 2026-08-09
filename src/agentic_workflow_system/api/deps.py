"""Shared FastAPI dependencies."""

from __future__ import annotations

from agentic_workflow_system.services.artifacts import (
    ArtifactStore,
    get_artifact_store,
    reset_artifact_store,
)
from agentic_workflow_system.services.objectives import (
    ObjectiveService,
    get_objective_service,
    reset_objective_service,
)
from agentic_workflow_system.services.pubsub import (
    MessageSource,
    PubSubBridge,
    PubSubService,
    get_pubsub,
)

_bridge: PubSubBridge | None = None


async def get_bus() -> PubSubService:
    return await get_pubsub()


async def get_bridge() -> PubSubBridge:
    global _bridge
    bus = await get_bus()
    if _bridge is None or _bridge.bus is not bus:
        _bridge = PubSubBridge(
            bus,
            component_id="backend-api",
            source=MessageSource.BACKEND,
        )
    return _bridge


def reset_bridge() -> None:
    global _bridge
    _bridge = None


async def get_artifact_store_dep() -> ArtifactStore:
    return get_artifact_store()


async def get_objective_service_dep() -> ObjectiveService:
    bridge = await get_bridge()
    return get_objective_service(bridge=bridge)


def reset_stores() -> None:
    reset_artifact_store()
    reset_objective_service()
