"""Shared FastAPI dependencies."""

from __future__ import annotations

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
