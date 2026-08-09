"""In-process pub/sub adapter for tests and Redis-less local runs."""

from __future__ import annotations

import asyncio
import fnmatch
from collections.abc import AsyncIterator, Sequence

from agentic_workflow_system.services.pubsub.interface import Envelope, PubSubService


class MemoryPubSubAdapter(PubSubService):
    name = "memory"

    def __init__(self) -> None:
        self._queues: list[tuple[frozenset[str], bool, asyncio.Queue[Envelope | None]]] = []
        self._lock = asyncio.Lock()
        self._closed = False

    async def connect(self) -> None:
        self._closed = False

    async def close(self) -> None:
        self._closed = True
        async with self._lock:
            for _, _, q in self._queues:
                q.put_nowait(None)
            self._queues.clear()

    async def publish(self, envelope: Envelope) -> int:
        if self._closed:
            raise RuntimeError("MemoryPubSubAdapter is closed")
        delivered = 0
        async with self._lock:
            for channels, patterns, q in list(self._queues):
                if self._matches(envelope.channel, channels, patterns):
                    q.put_nowait(envelope)
                    delivered += 1
        return delivered

    def subscribe(
        self,
        channels: str | Sequence[str],
        *,
        patterns: bool = False,
    ) -> AsyncIterator[Envelope]:
        channel_set = frozenset(
            [channels] if isinstance(channels, str) else [c for c in channels]
        )
        if not channel_set:
            raise ValueError("subscribe requires at least one channel")
        if self._closed:
            raise RuntimeError("MemoryPubSubAdapter is closed")

        # Register immediately so publishers cannot race past an unstarted
        # async-generator (important for SSE / ASGI streaming tests).
        q: asyncio.Queue[Envelope | None] = asyncio.Queue()
        entry = (channel_set, patterns, q)
        self._queues.append(entry)

        async def _gen() -> AsyncIterator[Envelope]:
            try:
                while True:
                    item = await q.get()
                    if item is None:
                        break
                    yield item
            finally:
                async with self._lock:
                    if entry in self._queues:
                        self._queues.remove(entry)

        return _gen()

    @staticmethod
    def _matches(channel: str, subscribed: frozenset[str], patterns: bool) -> bool:
        if patterns:
            return any(fnmatch.fnmatchcase(channel, pat) for pat in subscribed)
        return channel in subscribed
