# Agentic Workflow System

Backend services, base API, and native MCP server for agentic workflows — wired
together by a Redis pub/sub bus.

## Layout

```
src/agentic_workflow_system/
  services/
    llm_generate/          # LLM multimodal generate service
    pubsub/                # Shared Redis / memory pub-sub bus
    artifacts/             # Step/run artifact CRUD
    objectives/            # Objective decompose + Prefect adaptive runs
  api/                     # FastAPI base backend
  mcp_server/              # Native MCP server (pubsub_*, artifact_*, objective_*)

tests/
  services/   api/   mcp_server/
```

The pub/sub bus is the cross-process fabric used by:

| Participant | How it joins the bus |
|-------------|----------------------|
| Backend API / services | `PubSubBridge` + `/api/pubsub/*` |
| Native MCP server | `pubsub_*` tools (`python -m agentic_workflow_system.mcp_server`) |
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

## Pub/sub

Channel convention: `aws:<domain>:<scope>:<id>`

```python
from agentic_workflow_system.services.pubsub import (
    create_pubsub,
    PubSubBridge,
    MessageSource,
    events_channel,
)

bus = create_pubsub()          # redis if REDIS_URL else memory
await bus.connect()
bridge = PubSubBridge(bus, component_id="api", source=MessageSource.BACKEND)

await bridge.publish(events_channel("run", "r1"), "run_started", {"runId": "r1"})
await bridge.publish_mcp_event("native", "ready", {})
await bridge.publish_mcp_event("playwright", "tool_call", {"tool": "navigate"}, external=True)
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
| * | `/api/artifacts` | Artifact CRUD (events on `aws:service:artifacts:events`) |
| * | `/api/objectives` | Objective create / decompose / run |

### Native MCP server

```bash
python -m agentic_workflow_system.mcp_server
# AWS_MCP_TRANSPORT=stdio|sse|streamable-http (default streamable-http)
# AWS_MCP_PORT=3200
```

Tools include `pubsub_publish`, `pubsub_publish_mcp`, `pubsub_wait`,
`pubsub_channel_helpers`, `pubsub_ping`, plus artifact and objective tools.

### External MCP

External servers do not need this package installed. Options:

1. HTTP `POST /api/pubsub/mcp/publish` with `"external": true`
2. Call native MCP `pubsub_publish_mcp(external=true, …)`
3. From the backend, wrap tool invocations:

```python
from agentic_workflow_system.services.pubsub.external_mcp import ExternalMcpBusRelay

relay = ExternalMcpBusRelay(bridge, server_id="playwright")
result = await relay.wrap_call("navigate", {"url": "..."}, my_mcp_caller)
```

## LLM generate

Supports text + media → text and voice + media → voice and/or text.
Adapters: `Aioboto3LLMGenerateAdapter`, `GoogleGenaiLLMGenerateAdapter`.

```bash
python -m agentic_workflow_system.services.llm_generate.test_kit --fake-only --json
AWS_PUBSUB_ADAPTER=memory pytest
```
