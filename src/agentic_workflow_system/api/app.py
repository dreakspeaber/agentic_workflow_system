"""FastAPI application factory for the base backend API."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from agentic_workflow_system.api.deps import get_bridge, reset_bridge, reset_stores
from agentic_workflow_system.api.routes import artifacts, health, objectives, pubsub
from agentic_workflow_system.services.pubsub import reset_pubsub


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    await get_bridge()
    try:
        yield
    finally:
        reset_bridge()
        reset_stores()
        await reset_pubsub()


def create_app() -> FastAPI:
    app = FastAPI(
        title="Agentic Workflow System",
        description=(
            "Base backend API. Pub/sub is shared with the native MCP server "
            "and external MCP servers via Redis."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(health.router)
    app.include_router(pubsub.router)
    app.include_router(artifacts.router)
    app.include_router(objectives.router)
    return app


app = create_app()
