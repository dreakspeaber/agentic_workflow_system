"""Adaptive Prefect objective run integration tests."""

from __future__ import annotations

import pytest

from agentic_workflow_system.services.artifacts import MemoryArtifactStore
from agentic_workflow_system.services.objectives import (
    MemoryObjectiveService,
    ObjectiveCreate,
    WorkItem,
    WorkItemStatus,
    WorkRunResult,
)


@pytest.mark.asyncio
async def test_objective_decompose_and_run_succeeds(prefect_db) -> None:
    artifacts = MemoryArtifactStore()
    service = MemoryObjectiveService(artifacts=artifacts)
    obj = await service.create(
        ObjectiveCreate(request="- Gather facts\n- Draft answer")
    )
    plan = await service.decompose(obj.id)
    assert len(plan.work_items) >= 2

    finished = await service.run(obj.id)
    assert finished.status == "succeeded"
    assert finished.current_plan_id is not None
    final_plan = await service.get_plan(finished.current_plan_id)
    assert final_plan is not None
    assert all(w.status == WorkItemStatus.SUCCEEDED for w in final_plan.work_items)

    stored = await artifacts.list()
    assert any(str(a.kind) == "plan" for a in stored)
    assert any(str(a.kind) == "result" for a in stored)


@pytest.mark.asyncio
async def test_objective_run_adapts_on_failure(prefect_db) -> None:
    artifacts = MemoryArtifactStore()
    service = MemoryObjectiveService(artifacts=artifacts)
    obj = await service.create(ObjectiveCreate(request="Do one fragile thing"))
    await service.decompose(obj.id)

    attempts: dict[str, int] = {}

    async def flaky_handler(objective, plan, item: WorkItem) -> WorkRunResult:
        _ = objective, plan
        attempts[item.id] = attempts.get(item.id, 0) + 1
        if "Repair" in item.title:
            return WorkRunResult(
                work_item_id=item.id,
                success=True,
                summary="repaired",
            )
        if item.attempt < item.max_attempts:
            return WorkRunResult(
                work_item_id=item.id,
                success=False,
                error="transient",
            )
        # Exhaust retries → adaptation inserts repair; this path marks failed.
        return WorkRunResult(
            work_item_id=item.id,
            success=False,
            error="still broken",
        )

    finished = await service.run(obj.id, handler=flaky_handler, max_adaptations=30)
    assert finished.status in {"succeeded", "failed", "aborted"}
    plan = await service.get_plan(finished.current_plan_id or "")
    assert plan is not None
    # Either retries succeeded eventually or a repair step was introduced.
    assert attempts
    titles = [w.title for w in plan.work_items]
    assert any("Repair" in t for t in titles) or any(
        w.status == WorkItemStatus.SUCCEEDED for w in plan.work_items
    )
