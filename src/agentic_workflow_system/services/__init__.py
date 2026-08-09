"""Service modules registry.

Each entry is a service package that exposes an `interface` module and
one or more adapter implementations that satisfy that interface.
"""

from __future__ import annotations

from agentic_workflow_system.services import artifacts, llm_generate, objectives, pubsub

SERVICE_MODULES = (
    llm_generate,
    pubsub,
    artifacts,
    objectives,
)

__all__ = [
    "SERVICE_MODULES",
    "artifacts",
    "llm_generate",
    "objectives",
    "pubsub",
]
