# Agentic Workflow System

Backend services for agentic workflows.

## Layout

```
src/agentic_workflow_system/
  services/
    llm_generate/          # LLM multimodal generate service
      interface.py         # Contract + shared request/response models
      aioboto3_adapter.py  # Amazon Bedrock (+ Polly for voice out)
      google_genai_adapter.py
      test_kit/            # Interface cases + adapter run → structured results

tests/
  services/
    test_registry.py       # SERVICE_MODULES registry checks
    llm_generate/          # one test module per service
      test_interface.py
      test_kit.py
```

Each service lives in its own package with an `interface.py` and one or more adapters that satisfy that interface. Tests mirror that: one module under `tests/services/<service>/` per service.

## Install

```bash
pip install -e ".[dev]"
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
pytest
```