"""Construct / cache an artifact store."""

from __future__ import annotations

import os

from agentic_workflow_system.services.artifacts.interface import ArtifactStore
from agentic_workflow_system.services.artifacts.memory_adapter import MemoryArtifactStore

_DEFAULT: ArtifactStore | None = None


def create_artifact_store(*, prefer: str | None = None) -> ArtifactStore:
    """Resolution: explicit prefer → ``AWS_ARTIFACT_STORE`` → memory."""
    name = (prefer or os.environ.get("AWS_ARTIFACT_STORE") or "memory").strip().lower()
    if name == "memory":
        return MemoryArtifactStore()
    raise ValueError(f"Unknown artifact store {name!r}. Known: memory")


def get_artifact_store(*, force_new: bool = False) -> ArtifactStore:
    global _DEFAULT
    if force_new or _DEFAULT is None:
        _DEFAULT = create_artifact_store()
    return _DEFAULT


def reset_artifact_store() -> None:
    global _DEFAULT
    _DEFAULT = None
