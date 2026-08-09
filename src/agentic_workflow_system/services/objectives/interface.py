"""Objective decomposition contract.

Flow:
  1. Accept a high-level request (objective)
  2. Produce a plan of work items that would enable it
  3. Attempt work items (Prefect-orchestrated)
  4. Adapt remaining steps from each work-run result
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class ObjectiveStatus(StrEnum):
    DRAFT = "draft"
    PLANNED = "planned"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    ABORTED = "aborted"


class WorkItemStatus(StrEnum):
    PENDING = "pending"
    READY = "ready"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"
    CANCELLED = "cancelled"


class AdaptAction(StrEnum):
    KEEP = "keep"
    RETRY = "retry"
    INSERT = "insert"
    REMOVE = "remove"
    REPLACE_REMAINING = "replace_remaining"
    COMPLETE = "complete"
    ABORT = "abort"


class WorkItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: str(uuid4()))
    title: str
    description: str = ""
    depends_on: list[str] = Field(default_factory=list)
    status: WorkItemStatus = WorkItemStatus.PENDING
    attempt: int = 0
    max_attempts: int = 2
    result_summary: str | None = None
    artifact_ids: list[str] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: str(uuid4()))
    objective_id: str
    version: int = 1
    rationale: str = ""
    work_items: list[WorkItem] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_utcnow)
    updated_at: datetime = Field(default_factory=_utcnow)


class Objective(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: str(uuid4()))
    request: str
    status: ObjectiveStatus = ObjectiveStatus.DRAFT
    current_plan_id: str | None = None
    plan_ids: list[str] = Field(default_factory=list)
    run_id: str = Field(default_factory=lambda: str(uuid4()))
    summary: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=_utcnow)
    updated_at: datetime = Field(default_factory=_utcnow)


class WorkRunResult(BaseModel):
    """Outcome of attempting a single work item."""

    model_config = ConfigDict(extra="forbid")

    work_item_id: str
    success: bool
    summary: str = ""
    output: Any = None
    error: str | None = None
    artifact_ids: list[str] = Field(default_factory=list)
    suggest_follow_ups: list[str] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)


class Adaptation(BaseModel):
    """How the remaining plan should change after a work-run result."""

    model_config = ConfigDict(extra="forbid")

    action: AdaptAction = AdaptAction.KEEP
    reason: str = ""
    insert_items: list[WorkItem] = Field(default_factory=list)
    remove_item_ids: list[str] = Field(default_factory=list)
    replace_remaining: list[WorkItem] = Field(default_factory=list)


class ObjectiveCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request: str
    meta: dict[str, Any] = Field(default_factory=dict)
    id: str | None = None
    run_id: str | None = None


WorkItemHandler = Callable[[Objective, Plan, WorkItem], Awaitable[WorkRunResult]]


class ObjectiveService(ABC):
    """Persist objectives / plans and drive decompose → run → adapt."""

    name: str

    @abstractmethod
    async def create(self, data: ObjectiveCreate) -> Objective:
        raise NotImplementedError

    @abstractmethod
    async def get(self, objective_id: str) -> Objective | None:
        raise NotImplementedError

    @abstractmethod
    async def list(self, *, limit: int = 100, offset: int = 0) -> list[Objective]:
        raise NotImplementedError

    @abstractmethod
    async def get_plan(self, plan_id: str) -> Plan | None:
        raise NotImplementedError

    @abstractmethod
    async def decompose(self, objective_id: str, *, force: bool = False) -> Plan:
        """Build (or rebuild) a high-level plan for the objective."""
        raise NotImplementedError

    @abstractmethod
    async def run(
        self,
        objective_id: str,
        *,
        handler: WorkItemHandler | None = None,
        max_adaptations: int = 20,
    ) -> Objective:
        """Prefect-orchestrate work items, adapting the plan from results."""
        raise NotImplementedError
