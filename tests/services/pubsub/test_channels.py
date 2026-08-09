"""Channel naming helpers."""

from __future__ import annotations

import pytest

from agentic_workflow_system.services.pubsub import (
    PREFIX,
    channel,
    events_channel,
    external_mcp_channel,
    mcp_channel,
    reply_channel,
    service_channel,
    system_channel,
)


def test_channel_prefix() -> None:
    assert channel("events", "run", "1") == f"{PREFIX}:events:run:1"


def test_named_helpers() -> None:
    assert events_channel("run", "abc") == "aws:events:run:abc"
    assert mcp_channel("native") == "aws:mcp:native:events"
    assert external_mcp_channel("playwright", "tool") == "aws:mcp:external:playwright:tool"
    assert service_channel("llm_generate") == "aws:service:llm_generate:events"
    assert system_channel() == "aws:system:health"
    assert reply_channel("corr-1") == "aws:reply:corr-1"


def test_channel_requires_parts() -> None:
    with pytest.raises(ValueError):
        channel()
