"""HTTP + SSE surface for the shared pub/sub bus."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agentic_workflow_system.api.deps import get_bridge
from agentic_workflow_system.services.pubsub import (
    Envelope,
    MessageSource,
    PubSubBridge,
    channel,
    events_channel,
    external_mcp_channel,
    mcp_channel,
    service_channel,
    system_channel,
)

router = APIRouter(prefix="/api/pubsub", tags=["pubsub"])


class PublishBody(BaseModel):
    channel: str
    type: str
    payload: dict[str, Any] = Field(default_factory=dict)
    correlation_id: str | None = None
    reply_to: str | None = None
    source: MessageSource | None = None
    source_id: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


class McpPublishBody(BaseModel):
    server_id: str
    type: str
    payload: dict[str, Any] = Field(default_factory=dict)
    external: bool = False
    correlation_id: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


class ServicePublishBody(BaseModel):
    service: str
    type: str
    payload: dict[str, Any] = Field(default_factory=dict)
    correlation_id: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


@router.get("/channels")
async def list_channel_helpers(
    scope: str = "demo",
    entity_id: str = "1",
    mcp_server_id: str = "native",
    service: str = "llm_generate",
) -> dict[str, str]:
    return {
        "events": events_channel(scope, entity_id),
        "mcp": mcp_channel(mcp_server_id),
        "external_mcp": external_mcp_channel(mcp_server_id),
        "service": service_channel(service),
        "system": system_channel("health"),
        "custom_example": channel("custom", scope, entity_id),
    }


@router.post("/publish", response_model=Envelope)
async def publish(
    body: PublishBody,
    bridge: PubSubBridge = Depends(get_bridge),
) -> Envelope:
    return await bridge.publish(
        body.channel,
        body.type,
        body.payload,
        correlation_id=body.correlation_id,
        reply_to=body.reply_to,
        meta=body.meta,
        source=body.source,
        source_id=body.source_id,
    )


@router.post("/mcp/publish", response_model=Envelope)
async def publish_mcp(
    body: McpPublishBody,
    bridge: PubSubBridge = Depends(get_bridge),
) -> Envelope:
    return await bridge.publish_mcp_event(
        body.server_id,
        body.type,
        body.payload,
        external=body.external,
        correlation_id=body.correlation_id,
        meta=body.meta,
    )


@router.post("/service/publish", response_model=Envelope)
async def publish_service(
    body: ServicePublishBody,
    bridge: PubSubBridge = Depends(get_bridge),
) -> Envelope:
    return await bridge.publish_service_event(
        body.service,
        body.type,
        body.payload,
        correlation_id=body.correlation_id,
        meta=body.meta,
    )


@router.get("/subscribe")
async def subscribe(
    channel_name: str = Query(..., alias="channel"),
    patterns: bool = False,
    bridge: PubSubBridge = Depends(get_bridge),
) -> StreamingResponse:
    """Server-Sent Events stream of envelopes on ``channel``."""

    async def event_stream() -> Any:
        # Open the subscription before the first await so the client is
        # registered even if Redis/memory has not delivered a message yet.
        stream = bridge.subscribe(channel_name, patterns=patterns)
        try:
            yield ": subscribed\n\n"
            async for envelope in stream:
                data = envelope.model_dump_json()
                yield f"event: message\ndata: {data}\n\n"
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            yield f"event: error\ndata: {json.dumps({'error': str(exc)})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
