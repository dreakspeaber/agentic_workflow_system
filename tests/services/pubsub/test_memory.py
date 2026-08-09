"""In-memory pub/sub adapter."""

from __future__ import annotations

import asyncio

import pytest

from agentic_workflow_system.services.pubsub import (
    Envelope,
    MemoryPubSubAdapter,
    MessageSource,
)


@pytest.mark.asyncio
async def test_publish_subscribe_roundtrip() -> None:
    bus = MemoryPubSubAdapter()
    await bus.connect()

    async def _reader() -> Envelope:
        async for env in bus.subscribe("aws:test"):
            return env
        raise AssertionError("no message")

    task = asyncio.create_task(_reader())
    await asyncio.sleep(0.01)
    sent = await bus.publish_event(
        "aws:test",
        "hello",
        {"n": 1},
        source=MessageSource.BACKEND,
        source_id="api",
    )
    got = await asyncio.wait_for(task, timeout=2)
    assert got.id == sent.id
    assert got.payload == {"n": 1}
    await bus.close()


@pytest.mark.asyncio
async def test_pattern_subscribe() -> None:
    bus = MemoryPubSubAdapter()
    await bus.connect()

    async def _reader() -> Envelope:
        async for env in bus.subscribe("aws:mcp:*", patterns=True):
            return env
        raise AssertionError("no message")

    task = asyncio.create_task(_reader())
    await asyncio.sleep(0.01)
    await bus.publish_event("aws:mcp:native:events", "ping", {})
    got = await asyncio.wait_for(task, timeout=2)
    assert got.channel == "aws:mcp:native:events"
    await bus.close()


@pytest.mark.asyncio
async def test_close_unblocks_subscribers() -> None:
    bus = MemoryPubSubAdapter()
    await bus.connect()

    async def _drain() -> int:
        count = 0
        async for _ in bus.subscribe("aws:x"):
            count += 1
        return count

    task = asyncio.create_task(_drain())
    await asyncio.sleep(0.01)
    await bus.close()
    assert await asyncio.wait_for(task, timeout=2) == 0
