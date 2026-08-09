"""Service modules registry.

Each entry is a service package that exposes an `interface` module and
one or more adapter implementations that satisfy that interface.
"""

from __future__ import annotations

from agentic_workflow_system.services import llm_generate, pubsub

SERVICE_MODULES = (
    llm_generate,
    pubsub,
)

__all__ = [
    "SERVICE_MODULES",
    "llm_generate",
    "pubsub",
]
