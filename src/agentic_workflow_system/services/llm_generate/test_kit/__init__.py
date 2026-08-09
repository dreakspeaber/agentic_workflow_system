"""LLM generate interface test kit.

The kit defines cases against ``LLMGenerateService``. Use ``run_test_kit`` /
``run_adapters`` to execute them on any adapter that satisfies the interface
and receive structured results.
"""

from __future__ import annotations

from agentic_workflow_system.services.llm_generate.test_kit.cases import (
    DEFAULT_CASES,
    TestCase,
)
from agentic_workflow_system.services.llm_generate.test_kit.fake import (
    FakeLLMGenerateAdapter,
)
from agentic_workflow_system.services.llm_generate.test_kit.results import (
    AdapterTestReport,
    SuiteTestReport,
    TestCaseResult,
    TestStatus,
)
from agentic_workflow_system.services.llm_generate.test_kit.adapter_run import (
    run_on_adapter,
    run_on_adapters,
    run_registered_adapters,
)
from agentic_workflow_system.services.llm_generate.test_kit.runner import (
    run_adapter_factories,
    run_adapters,
    run_test_kit,
)

__all__ = [
    "DEFAULT_CASES",
    "AdapterTestReport",
    "FakeLLMGenerateAdapter",
    "SuiteTestReport",
    "TestCase",
    "TestCaseResult",
    "TestStatus",
    "run_adapter_factories",
    "run_adapters",
    "run_on_adapter",
    "run_on_adapters",
    "run_registered_adapters",
    "run_test_kit",
]
