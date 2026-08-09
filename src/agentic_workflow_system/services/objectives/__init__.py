"""Objective decomposition + Prefect adaptive execution."""

from __future__ import annotations

from agentic_workflow_system.services.objectives.adaptation import PlanAdapter
from agentic_workflow_system.services.objectives.factory import (
    create_objective_service,
    get_objective_service,
    reset_objective_service,
)
from agentic_workflow_system.services.objectives.interface import (
    AdaptAction,
    Adaptation,
    Objective,
    ObjectiveCreate,
    ObjectiveService,
    ObjectiveStatus,
    Plan,
    WorkItem,
    WorkItemHandler,
    WorkItemStatus,
    WorkRunResult,
)
from agentic_workflow_system.services.objectives.planner import HighLevelPlanner
from agentic_workflow_system.services.objectives.prefect_runner import (
    default_work_handler,
    ready_work_items,
    run_objective_flow,
)
from agentic_workflow_system.services.objectives.service import MemoryObjectiveService

ADAPTERS: dict[str, type[ObjectiveService]] = {
    MemoryObjectiveService.name: MemoryObjectiveService,
}


def get_adapter(name: str, **kwargs: object) -> ObjectiveService:
    try:
        adapter_cls = ADAPTERS[name]
    except KeyError as exc:
        known = ", ".join(sorted(ADAPTERS))
        raise ValueError(f"Unknown objectives adapter {name!r}. Known: {known}") from exc
    return adapter_cls(**kwargs)  # type: ignore[arg-type]


__all__ = [
    "ADAPTERS",
    "AdaptAction",
    "Adaptation",
    "HighLevelPlanner",
    "MemoryObjectiveService",
    "Objective",
    "ObjectiveCreate",
    "ObjectiveService",
    "ObjectiveStatus",
    "Plan",
    "PlanAdapter",
    "WorkItem",
    "WorkItemHandler",
    "WorkItemStatus",
    "WorkRunResult",
    "create_objective_service",
    "default_work_handler",
    "get_adapter",
    "get_objective_service",
    "ready_work_items",
    "reset_objective_service",
    "run_objective_flow",
]
