"""Construct a pub/sub adapter from environment / explicit settings."""

from __future__ import annotations

import logging
import os
from typing import Any

from agentic_workflow_system.services.pubsub.interface import PubSubService
from agentic_workflow_system.services.pubsub.memory_adapter import MemoryPubSubAdapter
from agentic_workflow_system.services.pubsub.redis_adapter import RedisPubSubAdapter

logger = logging.getLogger(__name__)

_DEFAULT: PubSubService | None = None


def create_pubsub(
    *,
    url: str | None = None,
    prefer: str | None = None,
    client: Any | None = None,
) -> PubSubService:
    """Create a pub/sub adapter.

    Resolution order:
      1. Explicit ``prefer`` (``redis`` / ``memory``)
      2. ``AWS_PUBSUB_ADAPTER`` env
      3. Redis if ``url`` / ``REDIS_URL`` / ``AWS_REDIS_URL`` is set
      4. Memory fallback
    """
    adapter_name = (prefer or os.environ.get("AWS_PUBSUB_ADAPTER") or "").strip().lower()
    redis_url = (
        url
        or os.environ.get("AWS_REDIS_URL")
        or os.environ.get("REDIS_URL")
        or ""
    ).strip()

    if adapter_name == "memory":
        return MemoryPubSubAdapter()
    if adapter_name == "redis" or client is not None:
        return RedisPubSubAdapter(redis_url or "redis://localhost:6379/0", client=client)
    if redis_url:
        return RedisPubSubAdapter(redis_url, client=client)
    logger.info("No REDIS_URL set — using in-memory pubsub")
    return MemoryPubSubAdapter()


async def get_pubsub(*, force_new: bool = False) -> PubSubService:
    """Process-wide singleton (connected)."""
    global _DEFAULT
    if force_new or _DEFAULT is None:
        _DEFAULT = create_pubsub()
        await _DEFAULT.connect()
    return _DEFAULT


async def reset_pubsub() -> None:
    """Close and clear the process singleton (tests)."""
    global _DEFAULT
    if _DEFAULT is not None:
        await _DEFAULT.close()
    _DEFAULT = None
