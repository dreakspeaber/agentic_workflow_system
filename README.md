# Agentic Workflow System

Backend services, base API, and native MCP server for agentic workflows — wired
together by a Redis pub/sub bus.

## Layout

```
src/agentic_workflow_system/
  services/
    llm_generate/          # LLM multimodal generate service
      interface.py         # Contract + shared request/response models
      aioboto3_adapter.py  # Amazon Bedrock (+ Polly for voice out)
      google_genai_adapter.py
      test_kit/            # Interface cases + adapter run → structured results
    pubsub/                # Shared Redis / memory pub-sub bus
      interface.py         # Envelope + PubSubService contract
      redis_adapter.py
      memory_adapter.py
      channels.py          # aws:<domain>:… naming helpers
      bridge.py            # Backend ↔ MCP façade
      external_mcp.py      # Wrap external MCP tool traffic onto the bus
  api/                     # FastAPI base backend
  mcp/                     # Native MCP server (pubsub_* tools)

tests/
  services/
    test_registry.py       # SERVICE_MODULES registry checks
    llm_generate/
    pubsub/
  api/
  mcp/
```

Each service lives in its own package with an `interface.py` and one or more
adapters. Tests mirror that: one module under `tests/services/<service>/` per
service. The pub/sub bus is the cross-process fabric used by:

| Participant | How it joins the bus |
|-------------|----------------------|
| Backend API / services | `PubSubBridge` + `/api/pubsub/*` |
| Native MCP server | `pubsub_*` tools (`python -m agentic_workflow_system.mcp`) |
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
    mcp_channel,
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

### Native MCP server

```bash
python -m agentic_workflow_system.mcp
# AWS_MCP_TRANSPORT=stdio|sse|streamable-http (default streamable-http)
# AWS_MCP_PORT=3200
```

Tools: `pubsub_publish`, `pubsub_publish_mcp`, `pubsub_wait`,
`pubsub_channel_helpers`, `pubsub_ping`.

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

Supports:

- **text + media → text** conversation
- **voice + media → voice and/or text**

Adapters: `Aioboto3LLMGenerateAdapter`, `GoogleGenaiLLMGenerateAdapter`.

### Interface test kit

`llm_generate.test_kit` defines cases against `LLMGenerateService`. Run them on any
adapter that satisfies the interface and get structured results:

```python
from agentic_workflow_system.services.llm_generate import get_adapter
from agentic_workflow_system.services.llm_generate.test_kit import (
    run_on_adapter,
    run_on_adapters,
    run_registered_adapters,
)

report = await run_on_adapter(get_adapter("google_genai", api_key="..."))
assert report.ok
print(report.summary())

suite = await run_on_adapters([get_adapter("aioboto3"), get_adapter("google_genai")])
print(suite.model_dump_json(indent=2))
```

Offline / CI (fake adapter, no credentials):

```bash
python -m agentic_workflow_system.services.llm_generate.test_kit --fake-only --json
AWS_PUBSUB_ADAPTER=memory pytest
```
