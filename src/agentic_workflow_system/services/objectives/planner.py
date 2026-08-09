"""High-level objective → plan decomposition.

Uses a deterministic heuristic by default so tests and offline runs work
without LLM credentials. When ``AWS_OBJECTIVE_PLANNER=llm`` and an LLM
adapter is available, the planner asks the model for structured work items.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any
from uuid import uuid4

from agentic_workflow_system.services.objectives.interface import (
    Objective,
    Plan,
    WorkItem,
    WorkItemStatus,
)


class HighLevelPlanner:
    """Produce an initial plan that would enable the request."""

    def __init__(self, *, mode: str | None = None) -> None:
        self.mode = (mode or os.environ.get("AWS_OBJECTIVE_PLANNER") or "heuristic").lower()

    async def plan(self, objective: Objective) -> Plan:
        if self.mode == "llm":
            try:
                return await self._plan_with_llm(objective)
            except Exception:
                # Fall back rather than block the workflow loop.
                pass
        return self._plan_heuristic(objective)

    def _plan_heuristic(self, objective: Objective) -> Plan:
        request = objective.request.strip()
        bullets = self._split_request(request)
        work_items: list[WorkItem] = []
        prev_id: str | None = None
        for idx, text in enumerate(bullets, start=1):
            item_id = str(uuid4())
            work_items.append(
                WorkItem(
                    id=item_id,
                    title=f"Step {idx}: {text[:72]}",
                    description=text,
                    depends_on=[prev_id] if prev_id else [],
                    status=WorkItemStatus.PENDING,
                )
            )
            prev_id = item_id
        # Always close with a synthesize / verify step when multi-step.
        if len(work_items) > 1:
            close_id = str(uuid4())
            work_items.append(
                WorkItem(
                    id=close_id,
                    title="Synthesize and verify outcome",
                    description=(
                        "Combine prior step outputs, verify the objective is met, "
                        f"and record the final answer for: {request}"
                    ),
                    depends_on=[work_items[-1].id],
                )
            )
        return Plan(
            objective_id=objective.id,
            version=1,
            rationale="Heuristic decomposition of the request into ordered work items.",
            work_items=work_items,
        )

    async def _plan_with_llm(self, objective: Objective) -> Plan:
        from agentic_workflow_system.services.llm_generate import (
            ContentPart,
            GenerateRequest,
            Message,
            OutputModality,
            Role,
            get_adapter,
        )

        adapter_name = os.environ.get("AWS_LLM_ADAPTER", "google_genai")
        llm = get_adapter(adapter_name)
        prompt = (
            "Decompose the user objective into an ordered JSON list of work items.\n"
            "Return ONLY JSON: {\"rationale\": str, \"work_items\": "
            "[{\"title\": str, \"description\": str}]}\n"
            f"Objective: {objective.request}"
        )
        response = await llm.generate(
            GenerateRequest(
                messages=[
                    Message(role=Role.USER, parts=[ContentPart.from_text(prompt)]),
                ],
                output_modalities=[OutputModality.TEXT],
            )
        )
        text = ""
        for part in response.message.parts:
            if part.text:
                text += part.text
        data = self._extract_json(text)
        items_raw = data.get("work_items") or []
        work_items: list[WorkItem] = []
        prev_id: str | None = None
        for raw in items_raw:
            item_id = str(uuid4())
            work_items.append(
                WorkItem(
                    id=item_id,
                    title=str(raw.get("title") or "Work item"),
                    description=str(raw.get("description") or ""),
                    depends_on=[prev_id] if prev_id else [],
                )
            )
            prev_id = item_id
        if not work_items:
            return self._plan_heuristic(objective)
        return Plan(
            objective_id=objective.id,
            version=1,
            rationale=str(data.get("rationale") or "LLM decomposition"),
            work_items=work_items,
        )

    @staticmethod
    def _split_request(request: str) -> list[str]:
        # Numbered / bulleted lines first.
        lines = [ln.strip() for ln in request.splitlines() if ln.strip()]
        bullets: list[str] = []
        for ln in lines:
            m = re.match(r"^(?:[-*]|\d+[.)])\s+(.*)$", ln)
            if m:
                bullets.append(m.group(1).strip())
        if bullets:
            return bullets
        # Sentence split for prose.
        parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", request) if p.strip()]
        if len(parts) >= 2:
            return parts[:8]
        # Keyword-ish clauses joined by "and then" / ";" / ",".
        clauses = [
            c.strip()
            for c in re.split(r"\band then\b|;|\s+then\s+", request, flags=re.I)
            if c.strip()
        ]
        if len(clauses) >= 2:
            return clauses[:8]
        return [
            f"Clarify scope and success criteria for: {request}",
            f"Gather inputs and constraints needed for: {request}",
            f"Execute the core work to satisfy: {request}",
            f"Validate the result against: {request}",
        ]

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any]:
        text = text.strip()
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            data = json.loads(text[start : end + 1])
            if isinstance(data, dict):
                return data
        raise ValueError("LLM response did not contain a JSON object")
