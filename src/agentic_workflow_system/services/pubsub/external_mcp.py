"""Bridge helpers for external MCP servers.

External MCP processes typically cannot import this package. They participate
by either:

1. Calling the backend REST ``/api/pubsub/*`` endpoints, or
2. Using the native MCP server's ``pubsub_*`` tools (which publish onto Redis),
   or
3. Having the backend wrap tool calls with :meth:`ExternalMcpBusRelay.wrap_call`,
   which emits ``tool_call`` / ``tool_result`` envelopes for observers.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from agentic_workflow_system.services.pubsub.bridge import PubSubBridge

logger = logging.getLogger(__name__)

ToolCaller = Callable[[str, Mapping[str, Any]], Awaitable[Any]]


class ExternalMcpBusRelay:
    """Publish external MCP tool traffic onto the shared bus."""

    def __init__(self, bridge: PubSubBridge, *, server_id: str) -> None:
        self.bridge = bridge
        self.server_id = server_id

    async def wrap_call(
        self,
        tool: str,
        arguments: Mapping[str, Any] | None,
        caller: ToolCaller,
        *,
        correlation_id: str | None = None,
    ) -> Any:
        await self.bridge.publish_mcp_event(
            self.server_id,
            "tool_call",
            {"tool": tool, "arguments": dict(arguments or {})},
            external=True,
            correlation_id=correlation_id,
        )
        error: str | None = None
        result: Any = None
        try:
            result = await caller(tool, arguments or {})
            return result
        except Exception as exc:
            error = str(exc)
            raise
        finally:
            try:
                await self.bridge.publish_tool_result(
                    self.server_id,
                    tool,
                    result if error is None else None,
                    external=True,
                    correlation_id=correlation_id,
                    error=error,
                )
            except Exception:
                logger.debug("failed to publish external mcp tool_result", exc_info=True)
