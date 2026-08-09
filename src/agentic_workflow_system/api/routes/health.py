"""Health endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from agentic_workflow_system.api.deps import get_bridge
from agentic_workflow_system.services.pubsub import PubSubBridge, system_channel

router = APIRouter(tags=["health"])


@router.get("/health")
async def health(bridge: PubSubBridge = Depends(get_bridge)) -> dict[str, object]:
    envelope = await bridge.publish(
        system_channel("health"),
        "api_health",
        {"ok": True},
    )
    return {
        "ok": True,
        "pubsub_adapter": bridge.bus.name,
        "ping_id": envelope.id,
    }
