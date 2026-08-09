# Agentic Workflow System

Backend services, base API, and native MCP server for agentic workflows — wired
together by a Redis pub/sub bus.

## Layout

```
src/agentic_workflow_system/
  services/
    llm_generate/          # LLM multimodal generate service
    pubsub/                # Shared Redis / memory pub-sub bus
    artifacts/             # CRUD for step/run artifacts & info
    objectives/            # High-level plan → Prefect adaptive run
  api/                     # FastAPI base backend
  mcp_server/              # Native MCP server (pubsub / artifact / objective tools)

tests/
  services/
  api/
  mcp_server/
```

| Participant | How it joins the bus |
|-------------|----------------------|
| Backend API / services | `PubSubBridge` + `/api/pubsub/*` |
| Native MCP server | tools via `python -m agentic_workflow_system.mcp_server` |
| External MCP servers | REST publish, native MCP tools, or `ExternalMcpBusRelay.wrap_call` |

## Install

```bash
pip install -e ".[dev]"
```

Optional Redis (defaults to in-memory when unset):

```bash
export REDIS_URL=redis://localhost:6379/0
# or force an adapter:
export AWS_PUBSUB_ADAPTER=memory   # | redis
```

## Artifacts (step / run info)

Any info produced on a workflow step is stored as an artifact (`info`,
`document`, `plan`, `result`, `error`, …). CRUD is available on the native MCP
server and the REST API.

| MCP tool | REST |
|----------|------|
| `artifact_create` | `POST /api/artifacts` |
| `artifact_get` | `GET /api/artifacts/{id}` |
| `artifact_update` | `PATCH /api/artifacts/{id}` |
| `artifact_delete` | `DELETE /api/artifacts/{id}` |
| `artifact_list` | `GET /api/artifacts` |

```python
from agentic_workflow_system.services.artifacts import (
    ArtifactCreate,
    create_artifact_store,
)

store = create_artifact_store()
await store.create(
    ArtifactCreate(run_id="r1", step_id="s1", name="draft", content={"text": "…"})
)
```

## Objective decomposition (plan → Prefect → adapt)

1. **Decompose** the request into a high-level plan of work items.
2. **Prefect** runs ready work items one at a time.
3. After each **work-run result**, adapt the remaining path (retry, insert
   follow-ups/repairs, rewire dependencies, complete, or abort).
4. Plans and step results are persisted as artifacts.

| MCP tool | REST |
|----------|------|
| `objective_create` | `POST /api/objectives` |
| `objective_get` | `GET /api/objectives/{id}` |
| `objective_list` | `GET /api/objectives` |
| `objective_decompose` | `POST /api/objectives/{id}/decompose` |
| `objective_run` | `POST /api/objectives/{id}/run` |
| `objective_get_plan` | `GET /api/objectives/plans/{plan_id}` |

```python
from agentic_workflow_system.services.objectives import (
    ObjectiveCreate,
    create_objective_service,
)

svc = create_objective_service()
obj = await svc.create(ObjectiveCreate(request="- Research\n- Draft\n- Verify"))
await svc.decompose(obj.id)
finished = await svc.run(obj.id)   # Prefect adaptive loop
```

Planner mode: `AWS_OBJECTIVE_PLANNER=heuristic` (default) or `llm`.

Inject a custom work-item handler to call tools / LLMs; the default handler
records a success artifact per step.

## Pub/sub

Channel convention: `aws:<domain>:<scope>:<id>`

```python
from agentic_workflow_system.services.pubsub import (
    create_pubsub,
    PubSubBridge,
    MessageSource,
    events_channel,
)

bus = create_pubsub()
await bus.connect()
bridge = PubSubBridge(bus, component_id="api", source=MessageSource.BACKEND)
await bridge.publish(events_channel("objective", "o1"), "objective_started", {})
```

### Backend API

```bash
python -m agentic_workflow_system.api
# aws-api
```

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/health` | Liveness + bus ping |
| GET | `/api/pubsub/channels` | Well-known channel names |
| POST | `/api/pubsub/publish` | Publish an envelope |
| POST | `/api/pubsub/mcp/publish` | Publish on MCP / external MCP channels |
| POST | `/api/pubsub/service/publish` | Publish on a service channel |
| GET | `/api/pubsub/subscribe?channel=…` | SSE stream of envelopes |
| * | `/api/artifacts` | Artifact CRUD |
| * | `/api/objectives` | Objective create / decompose / run |

### Native MCP server

```bash
python -m agentic_workflow_system.mcp_server
# AWS_MCP_TRANSPORT=stdio|sse|streamable-http (default streamable-http)
# AWS_MCP_PORT=3200
```

Tools: `pubsub_*`, `artifact_*`, `objective_*`.

### External MCP

```python
from agentic_workflow_system.services.pubsub.external_mcp import ExternalMcpBusRelay

relay = ExternalMcpBusRelay(bridge, server_id="playwright")
result = await relay.wrap_call("navigate", {"url": "..."}, my_mcp_caller)
```

## LLM generate

Adapters: `Aioboto3LLMGenerateAdapter`, `GoogleGenaiLLMGenerateAdapter`.

```bash
python -m agentic_workflow_system.services.llm_generate.test_kit --fake-only --json
AWS_PUBSUB_ADAPTER=memory pytest
```
