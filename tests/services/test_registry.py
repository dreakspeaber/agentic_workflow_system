"""Cross-cutting checks for the services registry."""

from __future__ import annotations

from agentic_workflow_system.services import SERVICE_MODULES


def test_service_modules_are_registered() -> None:
    names = {module.__name__.rsplit(".", 1)[-1] for module in SERVICE_MODULES}
    assert {
        "llm_generate",
        "pubsub",
        "artifacts",
        "objectives",
    } <= names
