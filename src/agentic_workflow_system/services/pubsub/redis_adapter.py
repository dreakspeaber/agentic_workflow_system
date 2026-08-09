"""Redis pub/sub adapter (redis.asyncio)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Sequence
from typing import Any

from agentic_workflow_system.services.pubsub.interface import Envelope, PubSubService

logger = logging.getLogger(__name__)


class RedisPubSubAdapter(PubSubService):
    name = "redis"

    def __init__(
        self,
        url: str = "redis://localhost:6379/0",
        *,
        client: Any | None = None,
    ) -> None:
        self._url = url
        self._client = client
        self._owned_client = client is None
        self._closed = False

    async def connect(self) -> None:
        if self._client is not None:
            await self._client.ping()
            return
        from redis.asyncio import Redis

        self._client = Redis.from_url(self._url, decode_responses=True)
        self._owned_client = True
        await self._client.ping()
        logger.info("Redis pubsub connected (%s)", self._url.split("@")[-1])

    async def close(self) -> None:
        self._closed = True
        if self._client is not None and self._owned_client:
            await self._client.aclose()
        self._client = None

    async def _ensure(self) -> Any:
        if self._closed:
            raise RuntimeError("RedisPubSubAdapter is closed")
        if self._client is None:
            await self.connect()
        assert self._client is not None
        return self._client

    async def publish(self, envelope: Envelope) -> int:
        client = await self._ensure()
        count = await client.publish(envelope.channel, envelope.to_wire())
        return int(count)

    def subscribe(
        self,
        channels: str | Sequence[str],
        *,
        patterns: bool = False,
    ) -> AsyncIterator[Envelope]:
        channel_list = [channels] if isinstance(channels, str) else list(channels)
        if not channel_list:
            raise ValueError("subscribe requires at least one channel")

        async def _gen() -> AsyncIterator[Envelope]:
            client = await self._ensure()
            pubsub = client.pubsub()
            try:
                if patterns:
                    await pubsub.psubscribe(*channel_list)
                else:
                    await pubsub.subscribe(*channel_list)
                while not self._closed:
                    msg = await pubsub.get_message(
                        ignore_subscribe_messages=True,
                        timeout=1.0,
                    )
                    if msg is None:
                        await asyncio.sleep(0.01)
                        continue
                    if msg.get("type") not in ("message", "pmessage"):
                        continue
                    data = msg.get("data")
                    if not isinstance(data, (str, bytes)):
                        continue
                    try:
                        yield Envelope.from_wire(data)
                    except Exception:
                        logger.debug("skip invalid pubsub payload", exc_info=True)
            finally:
                try:
                    if patterns:
                        await pubsub.punsubscribe(*channel_list)
                    else:
                        await pubsub.unsubscribe(*channel_list)
                    await pubsub.aclose()
                except Exception:
                    logger.debug("pubsub cleanup failed", exc_info=True)

        return _gen()
