"""Artifact store CRUD tests."""

from __future__ import annotations

import pytest

from agentic_workflow_system.services.artifacts import (
    ArtifactCreate,
    ArtifactFilter,
    ArtifactKind,
    ArtifactUpdate,
    MemoryArtifactStore,
)


@pytest.mark.asyncio
async def test_artifact_crud_roundtrip() -> None:
    store = MemoryArtifactStore()
    created = await store.create(
        ArtifactCreate(
            run_id="run-1",
            step_id="step-a",
            kind=ArtifactKind.INFO,
            name="note",
            content={"text": "hello"},
            tags=["t1"],
        )
    )
    assert created.version == 1
    fetched = await store.get(created.id)
    assert fetched is not None
    assert fetched.content == {"text": "hello"}

    updated = await store.update(
        created.id,
        ArtifactUpdate(content={"text": "world"}, tags=["t1", "t2"]),
    )
    assert updated is not None
    assert updated.version == 2
    assert updated.content == {"text": "world"}

    listed = await store.list(ArtifactFilter(run_id="run-1", tags=["t1"]))
    assert len(listed) == 1

    assert await store.delete(created.id) is True
    assert await store.get(created.id) is None


@pytest.mark.asyncio
async def test_artifact_list_filters() -> None:
    store = MemoryArtifactStore()
    await store.create(
        ArtifactCreate(run_id="r1", step_id="s1", name="a", kind="result", content=1)
    )
    await store.create(
        ArtifactCreate(run_id="r1", step_id="s2", name="b", kind="info", content=2)
    )
    await store.create(
        ArtifactCreate(run_id="r2", step_id="s1", name="c", kind="result", content=3)
    )
    only_r1 = await store.list(ArtifactFilter(run_id="r1"))
    assert {a.name for a in only_r1} == {"a", "b"}
    only_s1 = await store.list(ArtifactFilter(step_id="s1"))
    assert {a.name for a in only_s1} == {"a", "c"}
    results = await store.list(ArtifactFilter(kind="result"))
    assert {a.name for a in results} == {"a", "c"}
