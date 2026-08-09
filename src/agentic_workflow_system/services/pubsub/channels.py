"""Channel naming helpers for the shared bus.

Convention: ``aws:<domain>:<scope>:<id>`` (optional trailing segments).

Examples:
  - ``aws:events:run:abc123``
  - ``aws:mcp:native:events``
  - ``aws:mcp:external:playwright:tool``
  - ``aws:service:llm_generate:events``
  - ``aws:system:health``
"""

from __future__ import annotations

PREFIX = "aws"


def channel(*parts: str) -> str:
    """Join non-empty parts under the ``aws`` prefix."""
    cleaned = [p.strip().strip(":") for p in parts if p and p.strip()]
    if not cleaned:
        raise ValueError("channel requires at least one part")
    return ":".join([PREFIX, *cleaned])


def events_channel(scope: str, entity_id: str) -> str:
    """Backend / workflow lifecycle events for an entity."""
    return channel("events", scope, entity_id)


def mcp_channel(server_id: str, topic: str = "events") -> str:
    """Events scoped to a registered MCP server (native or external)."""
    return channel("mcp", server_id, topic)


def external_mcp_channel(server_id: str, topic: str = "events") -> str:
    """Events for an external MCP server (explicit namespace)."""
    return channel("mcp", "external", server_id, topic)


def service_channel(service: str, topic: str = "events") -> str:
    """Events emitted by a backend service package."""
    return channel("service", service, topic)


def system_channel(topic: str = "health") -> str:
    """Cross-cutting system topics."""
    return channel("system", topic)


def reply_channel(correlation_id: str) -> str:
    """Point-to-point reply channel for request/response over pub/sub."""
    return channel("reply", correlation_id)
