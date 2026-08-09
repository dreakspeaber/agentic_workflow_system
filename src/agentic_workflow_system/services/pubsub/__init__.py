"""Redis-backed (or in-memory) pub/sub bus."""

from __future__ import annotations

from agentic_workflow_system.services.pubsub.bridge import PubSubBridge
from agentic_workflow_system.services.pubsub.channels import (
    PREFIX,
    channel,
    events_channel,
    external_mcp_channel,
    mcp_channel,
    reply_channel,
    service_channel,
    system_channel,
)
from agentic_workflow_system.services.pubsub.factory import (
    create_pubsub,
    get_pubsub,
    reset_pubsub,
)
from agentic_workflow_system.services.pubsub.interface import (
    Envelope,
    MessageSource,
    PubSubService,
)
from agentic_workflow_system.services.pubsub.memory_adapter import MemoryPubSubAdapter
from agentic_workflow_system.services.pubsub.redis_adapter import RedisPubSubAdapter

ADAPTERS: dict[str, type[PubSubService]] = {
    MemoryPubSubAdapter.name: MemoryPubSubAdapter,
    RedisPubSubAdapter.name: RedisPubSubAdapter,
}


def get_adapter(name: str, **kwargs: object) -> PubSubService:
    """Instantiate a registered adapter by name (``redis`` / ``memory``)."""
    try:
        adapter_cls = ADAPTERS[name]
    except KeyError as exc:
        known = ", ".join(sorted(ADAPTERS))
        raise ValueError(f"Unknown pubsub adapter {name!r}. Known: {known}") from exc
    return adapter_cls(**kwargs)  # type: ignore[arg-type]


__all__ = [
    "ADAPTERS",
    "PREFIX",
    "Envelope",
    "MemoryPubSubAdapter",
    "MessageSource",
    "PubSubBridge",
    "PubSubService",
    "RedisPubSubAdapter",
    "channel",
    "create_pubsub",
    "events_channel",
    "external_mcp_channel",
    "get_adapter",
    "get_pubsub",
    "mcp_channel",
    "reply_channel",
    "reset_pubsub",
    "service_channel",
    "system_channel",
]
