"""In-memory artifact store for tests and local runs."""

from __future__ import annotations

import asyncio
from copy import deepcopy
from datetime import datetime, timezone
from uuid import uuid4

from agentic_workflow_system.services.artifacts.interface import (
    Artifact,
    ArtifactCreate,
    ArtifactFilter,
    ArtifactStore,
    ArtifactUpdate,
)


class MemoryArtifactStore(ArtifactStore):
    name = "memory"

    def __init__(self) -> None:
        self._items: dict[str, Artifact] = {}
        self._lock = asyncio.Lock()

    async def create(self, data: ArtifactCreate) -> Artifact:
        artifact = Artifact(
            id=data.id or str(uuid4()),
            run_id=data.run_id,
            step_id=data.step_id,
            kind=data.kind,
            name=data.name,
            content=deepcopy(data.content),
            meta=dict(data.meta),
            tags=list(data.tags),
        )
        async with self._lock:
            if artifact.id in self._items:
                raise ValueError(f"artifact already exists: {artifact.id}")
            self._items[artifact.id] = artifact
            return deepcopy(artifact)

    async def get(self, artifact_id: str) -> Artifact | None:
        async with self._lock:
            item = self._items.get(artifact_id)
            return deepcopy(item) if item else None

    async def update(self, artifact_id: str, data: ArtifactUpdate) -> Artifact | None:
        async with self._lock:
            current = self._items.get(artifact_id)
            if current is None:
                return None
            patch = data.model_dump(exclude_unset=True)
            merged = current.model_dump()
            for key, value in patch.items():
                merged[key] = deepcopy(value)
            merged["version"] = current.version + 1
            merged["updated_at"] = datetime.now(timezone.utc)
            updated = Artifact.model_validate(merged)
            self._items[artifact_id] = updated
            return deepcopy(updated)

    async def delete(self, artifact_id: str) -> bool:
        async with self._lock:
            return self._items.pop(artifact_id, None) is not None

    async def list(self, filters: ArtifactFilter | None = None) -> list[Artifact]:
        filters = filters or ArtifactFilter()
        async with self._lock:
            items = list(self._items.values())
        if filters.run_id is not None:
            items = [a for a in items if a.run_id == filters.run_id]
        if filters.step_id is not None:
            items = [a for a in items if a.step_id == filters.step_id]
        if filters.kind is not None:
            items = [a for a in items if str(a.kind) == str(filters.kind)]
        if filters.name is not None:
            items = [a for a in items if a.name == filters.name]
        if filters.tags:
            wanted = set(filters.tags)
            items = [a for a in items if wanted.issubset(set(a.tags))]
        items.sort(key=lambda a: a.created_at)
        start = max(filters.offset, 0)
        end = start + max(filters.limit, 0)
        return [deepcopy(a) for a in items[start:end]]
