"""Artifact store contract.

Artifacts are any structured info produced (or updated) on a workflow step —
plans, intermediate results, notes, errors, documents, etc.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class ArtifactKind(StrEnum):
    INFO = "info"
    DOCUMENT = "document"
    PLAN = "plan"
    RESULT = "result"
    ERROR = "error"
    NOTE = "note"
    CUSTOM = "custom"


class Artifact(BaseModel):
    """A versioned piece of info tied to a run / step."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: str(uuid4()))
    run_id: str
    step_id: str | None = None
    kind: ArtifactKind | str = ArtifactKind.INFO
    name: str
    content: Any = None
    meta: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)
    version: int = 1
    created_at: datetime = Field(default_factory=_utcnow)
    updated_at: datetime = Field(default_factory=_utcnow)


class ArtifactCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    name: str
    content: Any = None
    step_id: str | None = None
    kind: ArtifactKind | str = ArtifactKind.INFO
    meta: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)
    id: str | None = None


class ArtifactUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    content: Any = None
    kind: ArtifactKind | str | None = None
    step_id: str | None = None
    meta: dict[str, Any] | None = None
    tags: list[str] | None = None


class ArtifactFilter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str | None = None
    step_id: str | None = None
    kind: ArtifactKind | str | None = None
    name: str | None = None
    tags: list[str] = Field(default_factory=list)
    limit: int = 100
    offset: int = 0


class ArtifactStore(ABC):
    """CRUD interface for step / run artifacts."""

    name: str

    @abstractmethod
    async def create(self, data: ArtifactCreate) -> Artifact:
        raise NotImplementedError

    @abstractmethod
    async def get(self, artifact_id: str) -> Artifact | None:
        raise NotImplementedError

    @abstractmethod
    async def update(self, artifact_id: str, data: ArtifactUpdate) -> Artifact | None:
        raise NotImplementedError

    @abstractmethod
    async def delete(self, artifact_id: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    async def list(self, filters: ArtifactFilter | None = None) -> list[Artifact]:
        raise NotImplementedError
