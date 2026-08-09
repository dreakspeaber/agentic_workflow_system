"""API routes for artifacts and objectives."""

from __future__ import annotations

import os

import pytest
from httpx import ASGITransport, AsyncClient

os.environ["AWS_PUBSUB_ADAPTER"] = "memory"

from agentic_workflow_system.api.app import create_app
from agentic_workflow_system.api.deps import reset_bridge, reset_stores
from agentic_workflow_system.services.pubsub import reset_pubsub


@pytest.fixture
async def client():
    reset_bridge()
    reset_stores()
    await reset_pubsub()
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac
    reset_bridge()
    reset_stores()
    await reset_pubsub()


@pytest.mark.asyncio
async def test_artifact_api_crud(client: AsyncClient) -> None:
    res = await client.post(
        "/api/artifacts",
        json={
            "run_id": "r1",
            "name": "note",
            "content": {"v": 1},
            "step_id": "s1",
            "kind": "info",
        },
    )
    assert res.status_code == 200
    art_id = res.json()["id"]
    got = await client.get(f"/api/artifacts/{art_id}")
    assert got.status_code == 200
    listed = await client.get("/api/artifacts", params={"run_id": "r1"})
    assert listed.json()["count"] == 1
    patched = await client.patch(
        f"/api/artifacts/{art_id}",
        json={"content": {"v": 2}},
    )
    assert patched.json()["content"] == {"v": 2}
    deleted = await client.delete(f"/api/artifacts/{art_id}")
    assert deleted.status_code == 200


@pytest.mark.asyncio
async def test_objective_api_decompose_run(client: AsyncClient, prefect_db) -> None:
    created = await client.post(
        "/api/objectives",
        json={"request": "- Step one\n- Step two"},
    )
    assert created.status_code == 200
    oid = created.json()["id"]
    plan = await client.post(f"/api/objectives/{oid}/decompose")
    assert plan.status_code == 200
    assert len(plan.json()["work_items"]) >= 2
    ran = await client.post(f"/api/objectives/{oid}/run", json={})
    assert ran.status_code == 200
    assert ran.json()["objective"]["status"] == "succeeded"
