"""In-memory ObjectiveService wiring planner + Prefect adaptive runner."""

from __future__ import annotations

import asyncio
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from agentic_workflow_system.services.artifacts.interface import (
    ArtifactCreate,
    ArtifactKind,
    ArtifactStore,
)
from agentic_workflow_system.services.objectives.interface import (
    Objective,
    ObjectiveCreate,
    ObjectiveService,
    ObjectiveStatus,
    Plan,
    WorkItemHandler,
)
from agentic_workflow_system.services.objectives.planner import HighLevelPlanner
from agentic_workflow_system.services.objectives.prefect_runner import (
    default_work_handler,
    run_objective_flow,
)
from agentic_workflow_system.services.pubsub.bridge import PubSubBridge
from agentic_workflow_system.services.pubsub.channels import events_channel, service_channel


class MemoryObjectiveService(ObjectiveService):
    name = "memory"

    def __init__(
        self,
        *,
        artifacts: ArtifactStore | None = None,
        planner: HighLevelPlanner | None = None,
        bridge: PubSubBridge | None = None,
    ) -> None:
        self._objectives: dict[str, Objective] = {}
        self._plans: dict[str, Plan] = {}
        self._lock = asyncio.Lock()
        self.artifacts = artifacts
        self.planner = planner or HighLevelPlanner()
        self.bridge = bridge

    async def create(self, data: ObjectiveCreate) -> Objective:
        obj = Objective(
            id=data.id or str(uuid4()),
            request=data.request,
            meta=dict(data.meta),
            run_id=data.run_id or str(uuid4()),
        )
        async with self._lock:
            if obj.id in self._objectives:
                raise ValueError(f"objective already exists: {obj.id}")
            self._objectives[obj.id] = obj
            return deepcopy(obj)

    async def get(self, objective_id: str) -> Objective | None:
        async with self._lock:
            item = self._objectives.get(objective_id)
            return deepcopy(item) if item else None

    async def list(self, *, limit: int = 100, offset: int = 0) -> list[Objective]:
        async with self._lock:
            items = sorted(self._objectives.values(), key=lambda o: o.created_at)
        return [deepcopy(o) for o in items[offset : offset + limit]]

    async def get_plan(self, plan_id: str) -> Plan | None:
        async with self._lock:
            item = self._plans.get(plan_id)
            return deepcopy(item) if item else None

    async def _save_objective(self, objective: Objective) -> Objective:
        updated = objective.model_copy(update={"updated_at": datetime.now(timezone.utc)})
        async with self._lock:
            self._objectives[updated.id] = updated
            return deepcopy(updated)

    async def _save_plan(self, plan: Plan) -> Plan:
        updated = plan.model_copy(update={"updated_at": datetime.now(timezone.utc)})
        async with self._lock:
            self._plans[updated.id] = updated
            return deepcopy(updated)

    async def _emit(self, objective_id: str, type: str, payload: dict[str, Any]) -> None:
        if self.bridge is None:
            return
        await self.bridge.bus.connect()
        body = {"objective_id": objective_id, **payload}
        await self.bridge.publish(events_channel("objective", objective_id), type, body)
        await self.bridge.publish(service_channel("objectives"), type, body)

    async def decompose(self, objective_id: str, *, force: bool = False) -> Plan:
        objective = await self.get(objective_id)
        if objective is None:
            raise KeyError(f"unknown objective: {objective_id}")
        if objective.current_plan_id and not force:
            existing = await self.get_plan(objective.current_plan_id)
            if existing is not None:
                return existing

        plan = await self.planner.plan(objective)
        plan = await self._save_plan(plan)
        objective = await self._save_objective(
            objective.model_copy(
                update={
                    "status": ObjectiveStatus.PLANNED,
                    "current_plan_id": plan.id,
                    "plan_ids": [*objective.plan_ids, plan.id],
                }
            )
        )
        if self.artifacts is not None:
            await self.artifacts.create(
                ArtifactCreate(
                    run_id=objective.run_id,
                    step_id=None,
                    kind=ArtifactKind.PLAN,
                    name=f"plan:{plan.id}",
                    content=plan.model_dump(mode="json"),
                    tags=["objective", "plan"],
                    meta={"objective_id": objective.id, "plan_version": plan.version},
                )
            )
        await self._emit(objective.id, "objective_planned", {"plan_id": plan.id})
        return plan

    async def run(
        self,
        objective_id: str,
        *,
        handler: WorkItemHandler | None = None,
        max_adaptations: int = 20,
    ) -> Objective:
        objective = await self.get(objective_id)
        if objective is None:
            raise KeyError(f"unknown objective: {objective_id}")
        if not objective.current_plan_id:
            await self.decompose(objective_id)
            objective = await self.get(objective_id)
            assert objective is not None
        plan = await self.get_plan(objective.current_plan_id or "")
        if plan is None:
            raise RuntimeError(f"plan missing for objective {objective_id}")

        work_handler = handler or self._artifact_aware_handler()

        async def persist_plan(p: Plan) -> Plan:
            saved = await self._save_plan(p)
            if self.artifacts is not None:
                await self.artifacts.create(
                    ArtifactCreate(
                        run_id=objective.run_id,
                        kind=ArtifactKind.PLAN,
                        name=f"plan:{saved.id}:v{saved.version}",
                        content=saved.model_dump(mode="json"),
                        tags=["objective", "plan", "adaptation"],
                        meta={
                            "objective_id": objective.id,
                            "plan_version": saved.version,
                        },
                    )
                )
            return saved

        async def persist_objective(o: Objective) -> Objective:
            return await self._save_objective(o)

        async def emit(type: str, payload: dict[str, Any]) -> None:
            await self._emit(objective_id, type, payload)

        return await run_objective_flow(
            objective,
            plan,
            handler=work_handler,
            persist_plan=persist_plan,
            persist_objective=persist_objective,
            emit=emit,
            max_adaptations=max_adaptations,
        )

    def _artifact_aware_handler(self) -> WorkItemHandler:
        artifacts = self.artifacts

        async def _handler(objective: Objective, plan: Plan, item: Any) -> Any:
            from agentic_workflow_system.services.objectives.interface import WorkRunResult

            result = await default_work_handler(objective, plan, item)
            if artifacts is None:
                return result
            created = await artifacts.create(
                ArtifactCreate(
                    run_id=objective.run_id,
                    step_id=item.id,
                    kind=ArtifactKind.RESULT,
                    name=f"result:{item.id}",
                    content={
                        "summary": result.summary,
                        "output": result.output,
                        "work_item": item.model_dump(mode="json"),
                    },
                    tags=["objective", "work_result"],
                    meta={"objective_id": objective.id, "plan_id": plan.id},
                )
            )
            return result.model_copy(update={"artifact_ids": [created.id]})

        return _handler
