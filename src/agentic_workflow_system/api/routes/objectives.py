"""HTTP surface for objective decomposition + adaptive runs."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from agentic_workflow_system.api.deps import get_objective_service_dep
from agentic_workflow_system.services.objectives import ObjectiveCreate, ObjectiveService

router = APIRouter(prefix="/api/objectives", tags=["objectives"])


class CreateBody(BaseModel):
    request: str
    meta: dict[str, Any] = Field(default_factory=dict)
    id: str | None = None
    run_id: str | None = None


class RunBody(BaseModel):
    max_adaptations: int = 20


@router.post("")
async def create_objective(
    body: CreateBody,
    service: ObjectiveService = Depends(get_objective_service_dep),
) -> dict[str, Any]:
    obj = await service.create(ObjectiveCreate(**body.model_dump()))
    return obj.model_dump(mode="json")


@router.get("")
async def list_objectives(
    limit: int = 100,
    offset: int = 0,
    service: ObjectiveService = Depends(get_objective_service_dep),
) -> dict[str, Any]:
    items = await service.list(limit=limit, offset=offset)
    return {"count": len(items), "objectives": [o.model_dump(mode="json") for o in items]}


@router.get("/{objective_id}")
async def get_objective(
    objective_id: str,
    service: ObjectiveService = Depends(get_objective_service_dep),
) -> dict[str, Any]:
    obj = await service.get(objective_id)
    if obj is None:
        raise HTTPException(status_code=404, detail="objective not found")
    plan = await service.get_plan(obj.current_plan_id) if obj.current_plan_id else None
    return {
        "objective": obj.model_dump(mode="json"),
        "plan": plan.model_dump(mode="json") if plan else None,
    }


@router.post("/{objective_id}/decompose")
async def decompose_objective(
    objective_id: str,
    force: bool = False,
    service: ObjectiveService = Depends(get_objective_service_dep),
) -> dict[str, Any]:
    try:
        plan = await service.decompose(objective_id, force=force)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="objective not found") from exc
    return plan.model_dump(mode="json")


@router.post("/{objective_id}/run")
async def run_objective(
    objective_id: str,
    body: RunBody | None = None,
    service: ObjectiveService = Depends(get_objective_service_dep),
) -> dict[str, Any]:
    body = body or RunBody()
    try:
        obj = await service.run(objective_id, max_adaptations=body.max_adaptations)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="objective not found") from exc
    plan = await service.get_plan(obj.current_plan_id) if obj.current_plan_id else None
    return {
        "objective": obj.model_dump(mode="json"),
        "plan": plan.model_dump(mode="json") if plan else None,
    }


@router.get("/plans/{plan_id}")
async def get_plan(
    plan_id: str,
    service: ObjectiveService = Depends(get_objective_service_dep),
) -> dict[str, Any]:
    plan = await service.get_plan(plan_id)
    if plan is None:
        raise HTTPException(status_code=404, detail="plan not found")
    return plan.model_dump(mode="json")
