"""Planner + adaptation unit tests (no Prefect server)."""

from __future__ import annotations

import pytest

from agentic_workflow_system.services.objectives import (
    AdaptAction,
    HighLevelPlanner,
    Objective,
    Plan,
    PlanAdapter,
    WorkItem,
    WorkItemStatus,
    WorkRunResult,
)


@pytest.mark.asyncio
async def test_heuristic_planner_splits_bullets() -> None:
    planner = HighLevelPlanner(mode="heuristic")
    obj = Objective(request="- Research topic\n- Draft outline\n- Write summary")
    plan = await planner.plan(obj)
    titles = [w.title for w in plan.work_items]
    assert any("Research topic" in t for t in titles)
    assert any("Synthesize" in t for t in titles)
    # Chain dependencies.
    for prev, cur in zip(plan.work_items, plan.work_items[1:], strict=False):
        assert prev.id in cur.depends_on


def test_adaptation_inserts_follow_ups_on_success() -> None:
    item = WorkItem(id="w1", title="Do thing", status=WorkItemStatus.RUNNING, attempt=1)
    plan = Plan(objective_id="o1", work_items=[item])
    result = WorkRunResult(
        work_item_id="w1",
        success=True,
        summary="ok",
        suggest_follow_ups=["Also check edge cases"],
    )
    adapter = PlanAdapter()
    decision = adapter.decide(plan, item, result)
    assert decision.action == AdaptAction.INSERT
    updated = adapter.apply(plan, item, result, decision)
    assert updated.work_items[0].status == WorkItemStatus.SUCCEEDED
    assert any("Follow-up" in w.title for w in updated.work_items)


def test_adaptation_retries_then_repairs() -> None:
    item = WorkItem(
        id="w1",
        title="Fragile",
        status=WorkItemStatus.RUNNING,
        attempt=1,
        max_attempts=2,
    )
    plan = Plan(objective_id="o1", work_items=[item])
    result = WorkRunResult(work_item_id="w1", success=False, error="boom")
    adapter = PlanAdapter()
    decision = adapter.decide(plan, item, result)
    assert decision.action == AdaptAction.RETRY

    item.attempt = 2
    decision = adapter.decide(plan, item, result)
    assert decision.action == AdaptAction.INSERT
    updated = adapter.apply(plan, item, result, decision)
    assert updated.work_items[0].status == WorkItemStatus.SKIPPED
    assert any("Repair" in w.title for w in updated.work_items)
