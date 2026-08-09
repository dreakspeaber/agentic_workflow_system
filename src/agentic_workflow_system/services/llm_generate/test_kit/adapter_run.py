"""Execute the interface test kit against adapters and return results.

This is the adapter-facing entrypoint: construct services that satisfy
``LLMGenerateService``, run ``run_test_kit`` / ``run_adapters``, and return
structured ``SuiteTestReport`` / ``AdapterTestReport`` values.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from agentic_workflow_system.services.llm_generate import ADAPTERS, get_adapter
from agentic_workflow_system.services.llm_generate.interface import LLMGenerateService
from agentic_workflow_system.services.llm_generate.test_kit.cases import TestCase
from agentic_workflow_system.services.llm_generate.test_kit.fake import (
    FakeLLMGenerateAdapter,
)
from agentic_workflow_system.services.llm_generate.test_kit.results import (
    AdapterTestReport,
    SuiteTestReport,
)
from agentic_workflow_system.services.llm_generate.test_kit.runner import (
    run_adapter_factories,
    run_adapters,
    run_test_kit,
)


async def run_on_adapter(
    adapter: LLMGenerateService,
    *,
    cases: Sequence[TestCase] | None = None,
    case_names: Iterable[str] | None = None,
) -> AdapterTestReport:
    """Run the interface kit on one adapter instance and return its report."""
    return await run_test_kit(adapter, cases=cases, case_names=case_names)


async def run_on_adapters(
    adapters: Sequence[LLMGenerateService] | Mapping[str, LLMGenerateService],
    *,
    cases: Sequence[TestCase] | None = None,
    case_names: Iterable[str] | None = None,
) -> SuiteTestReport:
    """Run the interface kit on many adapters and return the suite report."""
    return await run_adapters(adapters, cases=cases, case_names=case_names)


async def run_registered_adapters(
    *,
    names: Sequence[str] | None = None,
    adapter_kwargs: Mapping[str, Mapping[str, Any]] | None = None,
    include_fake: bool = False,
    cases: Sequence[TestCase] | None = None,
    case_names: Iterable[str] | None = None,
) -> SuiteTestReport:
    """Construct registered adapters (optionally plus fake) and run the kit.

    ``adapter_kwargs`` maps adapter name → constructor kwargs (e.g. injected
    clients/sessions for offline runs). Construction failures are reported as
    ERROR results rather than raising.
    """
    kwargs_by_name = {k: dict(v) for k, v in (adapter_kwargs or {}).items()}
    selected = list(names) if names is not None else sorted(ADAPTERS)

    factories: dict[str, Any] = {}
    for name in selected:
        if name not in ADAPTERS:
            known = ", ".join(sorted(ADAPTERS))
            raise ValueError(f"Unknown adapter {name!r}. Known: {known}")
        factories[name] = (lambda n=name: get_adapter(n, **kwargs_by_name.get(n, {})))

    if include_fake:
        factories["fake"] = FakeLLMGenerateAdapter

    return await run_adapter_factories(factories, cases=cases, case_names=case_names)
