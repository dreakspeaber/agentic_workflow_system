"""Construct / cache an objective service."""

from __future__ import annotations

import os

from agentic_workflow_system.services.artifacts import get_artifact_store
from agentic_workflow_system.services.objectives.interface import ObjectiveService
from agentic_workflow_system.services.objectives.planner import HighLevelPlanner
from agentic_workflow_system.services.objectives.service import MemoryObjectiveService
from agentic_workflow_system.services.pubsub import PubSubBridge

_DEFAULT: ObjectiveService | None = None


def create_objective_service(
    *,
    prefer: str | None = None,
    bridge: PubSubBridge | None = None,
) -> ObjectiveService:
    name = (prefer or os.environ.get("AWS_OBJECTIVE_STORE") or "memory").strip().lower()
    if name != "memory":
        raise ValueError(f"Unknown objective store {name!r}. Known: memory")
    return MemoryObjectiveService(
        artifacts=get_artifact_store(),
        planner=HighLevelPlanner(),
        bridge=bridge,
    )


def get_objective_service(
    *,
    force_new: bool = False,
    bridge: PubSubBridge | None = None,
) -> ObjectiveService:
    global _DEFAULT
    if force_new or _DEFAULT is None:
        _DEFAULT = create_objective_service(bridge=bridge)
    return _DEFAULT


def reset_objective_service() -> None:
    global _DEFAULT
    _DEFAULT = None
