"""Artifact CRUD service — step/run info produced during workflows."""

from __future__ import annotations

from agentic_workflow_system.services.artifacts.factory import (
    create_artifact_store,
    get_artifact_store,
    reset_artifact_store,
)
from agentic_workflow_system.services.artifacts.interface import (
    Artifact,
    ArtifactCreate,
    ArtifactFilter,
    ArtifactKind,
    ArtifactStore,
    ArtifactUpdate,
)
from agentic_workflow_system.services.artifacts.memory_adapter import MemoryArtifactStore

ADAPTERS: dict[str, type[ArtifactStore]] = {
    MemoryArtifactStore.name: MemoryArtifactStore,
}


def get_adapter(name: str, **kwargs: object) -> ArtifactStore:
    try:
        adapter_cls = ADAPTERS[name]
    except KeyError as exc:
        known = ", ".join(sorted(ADAPTERS))
        raise ValueError(f"Unknown artifacts adapter {name!r}. Known: {known}") from exc
    return adapter_cls(**kwargs)  # type: ignore[arg-type]


__all__ = [
    "ADAPTERS",
    "Artifact",
    "ArtifactCreate",
    "ArtifactFilter",
    "ArtifactKind",
    "ArtifactStore",
    "ArtifactUpdate",
    "MemoryArtifactStore",
    "create_artifact_store",
    "get_adapter",
    "get_artifact_store",
    "reset_artifact_store",
]
