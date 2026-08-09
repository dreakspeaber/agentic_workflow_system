"""Run the LLM generate test kit against adapters that satisfy the interface."""

from __future__ import annotations

import time
import traceback
from collections.abc import Callable, Iterable, Mapping, Sequence

from agentic_workflow_system.services.llm_generate.interface import LLMGenerateService
from agentic_workflow_system.services.llm_generate.test_kit.cases import (
    DEFAULT_CASES,
    TestCase,
)
from agentic_workflow_system.services.llm_generate.test_kit.results import (
    AdapterTestReport,
    SuiteTestReport,
    TestCaseResult,
    TestStatus,
)

AdapterFactory = Callable[[], LLMGenerateService]


async def run_test_kit(
    service: LLMGenerateService,
    *,
    cases: Sequence[TestCase] | None = None,
    case_names: Iterable[str] | None = None,
) -> AdapterTestReport:
    """Execute interface test cases against a single adapter instance.

    Returns a structured ``AdapterTestReport`` (does not raise on case failure).
    """
    selected = _select_cases(cases or DEFAULT_CASES, case_names)
    results: list[TestCaseResult] = []

    for case in selected:
        started = time.perf_counter()
        try:
            await case.run(service)
        except AssertionError as exc:
            results.append(
                TestCaseResult(
                    name=case.name,
                    status=TestStatus.FAILED,
                    message=str(exc) or "assertion failed",
                    duration_ms=_elapsed_ms(started),
                    details={"description": case.description},
                )
            )
        except Exception as exc:  # noqa: BLE001 - kit must always return results
            results.append(
                TestCaseResult(
                    name=case.name,
                    status=TestStatus.ERROR,
                    message=f"{type(exc).__name__}: {exc}",
                    duration_ms=_elapsed_ms(started),
                    details={
                        "description": case.description,
                        "traceback": traceback.format_exc(),
                    },
                )
            )
        else:
            results.append(
                TestCaseResult(
                    name=case.name,
                    status=TestStatus.PASSED,
                    duration_ms=_elapsed_ms(started),
                    details={"description": case.description},
                )
            )

    return AdapterTestReport(adapter_name=getattr(service, "name", "unknown"), results=results)


async def run_adapters(
    adapters: Mapping[str, LLMGenerateService] | Sequence[LLMGenerateService],
    *,
    cases: Sequence[TestCase] | None = None,
    case_names: Iterable[str] | None = None,
) -> SuiteTestReport:
    """Run the test kit on each adapter and return a suite report."""
    services: list[LLMGenerateService]
    if isinstance(adapters, Mapping):
        services = list(adapters.values())
    else:
        services = list(adapters)

    reports: list[AdapterTestReport] = []
    for service in services:
        reports.append(await run_test_kit(service, cases=cases, case_names=case_names))
    return SuiteTestReport(reports=reports)


async def run_adapter_factories(
    factories: Mapping[str, AdapterFactory],
    *,
    cases: Sequence[TestCase] | None = None,
    case_names: Iterable[str] | None = None,
) -> SuiteTestReport:
    """Instantiate adapters from factories, run the kit, return suite results.

    Factory construction errors are captured as a single ERROR result for that
    adapter name so the suite still returns a complete report.
    """
    reports: list[AdapterTestReport] = []
    for name, factory in factories.items():
        started = time.perf_counter()
        try:
            service = factory()
        except Exception as exc:  # noqa: BLE001 - report construction failures
            reports.append(
                AdapterTestReport(
                    adapter_name=name,
                    results=[
                        TestCaseResult(
                            name="adapter_construction",
                            status=TestStatus.ERROR,
                            message=f"{type(exc).__name__}: {exc}",
                            duration_ms=_elapsed_ms(started),
                            details={"traceback": traceback.format_exc()},
                        )
                    ],
                )
            )
            continue
        reports.append(await run_test_kit(service, cases=cases, case_names=case_names))
    return SuiteTestReport(reports=reports)


def _select_cases(
    cases: Sequence[TestCase], case_names: Iterable[str] | None
) -> list[TestCase]:
    if case_names is None:
        return list(cases)
    wanted = set(case_names)
    selected = [case for case in cases if case.name in wanted]
    missing = wanted - {case.name for case in selected}
    if missing:
        known = ", ".join(sorted(case.name for case in cases))
        raise ValueError(f"Unknown test case(s): {sorted(missing)}. Known: {known}")
    return selected


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000.0
