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
```

Each service lives in its own package with an `interface.py` and one or more adapters that satisfy that interface.

## Install

```bash
pip install -e ".[dev]"
```

## LLM generate

Supports:

- **text + media → text** conversation
- **voice + media → voice and/or text**

Adapters: `Aioboto3LLMGenerateAdapter`, `GoogleGenaiLLMGenerateAdapter`.
