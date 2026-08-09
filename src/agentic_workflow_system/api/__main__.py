"""Run the backend API: ``python -m agentic_workflow_system.api``."""

from __future__ import annotations

import os

import uvicorn


def main() -> None:
    host = os.environ.get("AWS_API_HOST", "0.0.0.0")
    port = int(os.environ.get("AWS_API_PORT", "8000"))
    uvicorn.run(
        "agentic_workflow_system.api.app:app",
        host=host,
        port=port,
        reload=os.environ.get("AWS_API_RELOAD", "").lower() in {"1", "true", "yes"},
    )


if __name__ == "__main__":
    main()
