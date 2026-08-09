"""Native MCP tools for objective decomposition + adaptive Prefect runs."""

from __future__ import annotations

import json
from typing import Any

from mcp.server import MCPServer

from agentic_workflow_system.services.objectives import (
    ObjectiveCreate,
    ObjectiveService,
)


def register_objective_tools(
    server: MCPServer[Any],
    objectives: ObjectiveService,
) -> None:
    @server.tool()
    async def objective_create(
        request: str,
        meta_json: str = "{}",
        objective_id: str = "",
        run_id: str = "",
    ) -> dict[str, Any]:
        """Create an objective from a high-level user request."""
        try:
            meta = json.loads(meta_json) if meta_json else {}
        except json.JSONDecodeError as exc:
            raise ValueError(f"meta_json must be valid JSON: {exc}") from exc
        if not isinstance(meta, dict):
            raise ValueError("meta_json must decode to a JSON object")
        obj = await objectives.create(
            ObjectiveCreate(
                request=request,
                meta=meta,
                id=objective_id or None,
                run_id=run_id or None,
            )
        )
        return obj.model_dump(mode="json")

    @server.tool()
    async def objective_get(objective_id: str) -> dict[str, Any]:
        """Fetch an objective and its current plan id."""
        obj = await objectives.get(objective_id)
        if obj is None:
            return {"ok": False, "error": "not_found", "objective_id": objective_id}
        plan = None
        if obj.current_plan_id:
            plan = await objectives.get_plan(obj.current_plan_id)
        return {
            "ok": True,
            "objective": obj.model_dump(mode="json"),
            "plan": plan.model_dump(mode="json") if plan else None,
        }

    @server.tool()
    async def objective_list(limit: int = 100, offset: int = 0) -> dict[str, Any]:
        """List known objectives."""
        items = await objectives.list(limit=limit, offset=offset)
        return {
            "ok": True,
            "count": len(items),
            "objectives": [o.model_dump(mode="json") for o in items],
        }

    @server.tool()
    async def objective_decompose(
        objective_id: str,
        force: bool = False,
    ) -> dict[str, Any]:
        """Build a high-level plan of work items that would enable the request."""
        try:
            plan = await objectives.decompose(objective_id, force=force)
        except KeyError:
            return {"ok": False, "error": "not_found", "objective_id": objective_id}
        return {"ok": True, "plan": plan.model_dump(mode="json")}

    @server.tool()
    async def objective_run(
        objective_id: str,
        max_adaptations: int = 20,
    ) -> dict[str, Any]:
        """Prefect-run the plan, adapting remaining steps from each work result."""
        try:
            obj = await objectives.run(
                objective_id,
                max_adaptations=max_adaptations,
            )
        except KeyError:
            return {"ok": False, "error": "not_found", "objective_id": objective_id}
        plan = None
        if obj.current_plan_id:
            plan = await objectives.get_plan(obj.current_plan_id)
        return {
            "ok": True,
            "objective": obj.model_dump(mode="json"),
            "plan": plan.model_dump(mode="json") if plan else None,
        }

    @server.tool()
    async def objective_get_plan(plan_id: str) -> dict[str, Any]:
        """Fetch a plan (including adapted versions stored under the same id)."""
        plan = await objectives.get_plan(plan_id)
        if plan is None:
            return {"ok": False, "error": "not_found", "plan_id": plan_id}
        return {"ok": True, "plan": plan.model_dump(mode="json")}
