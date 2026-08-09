"""Prefect orchestration for adaptive objective execution.

High-level plan is fixed at the start of a cycle; after each work item the
plan is adapted from the run result, then the flow continues with whatever
work items are newly ready.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from prefect import flow, task

from agentic_workflow_system.services.objectives.adaptation import PlanAdapter
from agentic_workflow_system.services.objectives.interface import (
    AdaptAction,
    Adaptation,
    Objective,
    ObjectiveStatus,
    Plan,
    WorkItem,
    WorkItemHandler,
    WorkItemStatus,
    WorkRunResult,
)

PersistPlan = Callable[[Plan], Awaitable[Plan]]
PersistObjective = Callable[[Objective], Awaitable[Objective]]
EmitEvent = Callable[[str, dict[str, Any]], Awaitable[None]]


def ready_work_items(plan: Plan) -> list[WorkItem]:
    """Work items whose dependencies are all succeeded and that are still open."""
    by_id = {w.id: w for w in plan.work_items}
    ready: list[WorkItem] = []
    for item in plan.work_items:
        if item.status not in {WorkItemStatus.PENDING, WorkItemStatus.READY}:
            continue
        deps_ok = all(
            d in by_id and by_id[d].status == WorkItemStatus.SUCCEEDED for d in item.depends_on
        )
        if deps_ok:
            ready.append(item)
    return ready


@task(name="execute-work-item", retries=0)
async def execute_work_item_task(
    objective: Objective,
    plan: Plan,
    item: WorkItem,
    handler: WorkItemHandler,
) -> WorkRunResult:
    return await handler(objective, plan, item)


@task(name="adapt-plan")
def adapt_plan_task(plan: Plan, item: WorkItem, result: WorkRunResult) -> tuple[Plan, Adaptation]:
    adapter = PlanAdapter()
    decision = adapter.decide(plan, item, result)
    updated = adapter.apply(plan, item, result, decision)
    return updated, decision


@flow(name="objective-adaptive-run", log_prints=False)
async def run_objective_flow(
    objective: Objective,
    plan: Plan,
    *,
    handler: WorkItemHandler,
    persist_plan: PersistPlan,
    persist_objective: PersistObjective,
    emit: EmitEvent | None = None,
    max_adaptations: int = 20,
) -> Objective:
    """Attempt work items and adapt the path dynamically from each result."""
    objective = objective.model_copy(update={"status": ObjectiveStatus.RUNNING})
    objective = await persist_objective(objective)
    if emit:
        await emit("objective_started", {"objective_id": objective.id, "plan_id": plan.id})

    adaptations = 0
    while adaptations <= max_adaptations:
        ready = ready_work_items(plan)
        if not ready:
            all_done = all(
                w.status in {WorkItemStatus.SUCCEEDED, WorkItemStatus.SKIPPED, WorkItemStatus.CANCELLED}
                for w in plan.work_items
            )
            any_failed = any(w.status == WorkItemStatus.FAILED for w in plan.work_items)
            if all_done and not any_failed:
                objective = objective.model_copy(
                    update={
                        "status": ObjectiveStatus.SUCCEEDED,
                        "summary": "All work items succeeded.",
                    }
                )
            elif any_failed:
                objective = objective.model_copy(
                    update={
                        "status": ObjectiveStatus.FAILED,
                        "summary": "No ready work items remain; failures present.",
                    }
                )
            else:
                objective = objective.model_copy(
                    update={
                        "status": ObjectiveStatus.FAILED,
                        "summary": "Deadlock: pending items with unmet dependencies.",
                    }
                )
            objective = await persist_objective(objective)
            if emit:
                await emit(
                    "objective_finished",
                    {"objective_id": objective.id, "status": objective.status},
                )
            return objective

        # Perfect the path one ready item at a time so adaptations apply ASAP.
        item = ready[0]
        running = item.model_copy(
            update={"status": WorkItemStatus.RUNNING, "attempt": item.attempt + 1}
        )
        plan = plan.model_copy(
            update={
                "work_items": [running if w.id == item.id else w for w in plan.work_items],
            }
        )
        plan = await persist_plan(plan)
        if emit:
            await emit(
                "work_item_started",
                {
                    "objective_id": objective.id,
                    "work_item_id": item.id,
                    "attempt": running.attempt,
                },
            )

        result = await execute_work_item_task(objective, plan, running, handler)
        plan, decision = adapt_plan_task(plan, running, result)
        plan = await persist_plan(plan)
        adaptations += 1

        if emit:
            await emit(
                "work_item_finished",
                {
                    "objective_id": objective.id,
                    "work_item_id": item.id,
                    "success": result.success,
                    "adaptation": decision.action,
                },
            )

        if decision.action == AdaptAction.COMPLETE:
            objective = objective.model_copy(
                update={
                    "status": ObjectiveStatus.SUCCEEDED,
                    "summary": decision.reason or "Objective complete.",
                    "current_plan_id": plan.id,
                }
            )
            objective = await persist_objective(objective)
            if emit:
                await emit(
                    "objective_finished",
                    {"objective_id": objective.id, "status": objective.status},
                )
            return objective

        if decision.action == AdaptAction.ABORT:
            objective = objective.model_copy(
                update={
                    "status": ObjectiveStatus.ABORTED,
                    "summary": decision.reason or "Aborted by adaptation.",
                    "current_plan_id": plan.id,
                }
            )
            objective = await persist_objective(objective)
            if emit:
                await emit(
                    "objective_finished",
                    {"objective_id": objective.id, "status": objective.status},
                )
            return objective

    objective = objective.model_copy(
        update={
            "status": ObjectiveStatus.FAILED,
            "summary": f"Exceeded max adaptations ({max_adaptations}).",
            "current_plan_id": plan.id,
        }
    )
    return await persist_objective(objective)


async def default_work_handler(
    objective: Objective,
    plan: Plan,
    item: WorkItem,
) -> WorkRunResult:
    """Placeholder handler: marks the item successful with a structured summary.

    Real agents should inject a handler that calls tools / LLMs and writes
    artifacts via the artifact store.
    """
    _ = plan
    return WorkRunResult(
        work_item_id=item.id,
        success=True,
        summary=f"Completed '{item.title}' for objective {objective.id}",
        output={"title": item.title, "description": item.description},
    )
