"""Structured results returned by the LLM generate test kit."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, computed_field


class TestStatus(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    ERROR = "error"
    SKIPPED = "skipped"


# Prevent pytest from treating these models as test containers.
TestStatus.__test__ = False  # type: ignore[attr-defined]


class TestCaseResult(BaseModel):
    """Outcome of a single interface-level test case against one adapter."""

    __test__ = False
    model_config = ConfigDict(frozen=True)

    name: str
    status: TestStatus
    message: str | None = None
    duration_ms: float = 0.0
    details: dict[str, Any] = Field(default_factory=dict)


class AdapterTestReport(BaseModel):
    """Aggregate results for one adapter run through the test kit."""

    model_config = ConfigDict(frozen=True)

    adapter_name: str
    results: list[TestCaseResult] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.status is TestStatus.PASSED)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def failed(self) -> int:
        return sum(1 for r in self.results if r.status is TestStatus.FAILED)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def errors(self) -> int:
        return sum(1 for r in self.results if r.status is TestStatus.ERROR)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def skipped(self) -> int:
        return sum(1 for r in self.results if r.status is TestStatus.SKIPPED)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total(self) -> int:
        return len(self.results)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def ok(self) -> bool:
        return self.failed == 0 and self.errors == 0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def duration_ms(self) -> float:
        return sum(r.duration_ms for r in self.results)

    def summary(self) -> str:
        state = "OK" if self.ok else "FAILED"
        return (
            f"{self.adapter_name}: {state} "
            f"(passed={self.passed} failed={self.failed} "
            f"errors={self.errors} skipped={self.skipped} "
            f"total={self.total} duration_ms={self.duration_ms:.1f})"
        )


class SuiteTestReport(BaseModel):
    """Results from running the kit across one or more adapters."""

    model_config = ConfigDict(frozen=True)

    reports: list[AdapterTestReport] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def ok(self) -> bool:
        return all(report.ok for report in self.reports)

    def summary(self) -> str:
        if not self.reports:
            return "No adapters tested"
        lines = [report.summary() for report in self.reports]
        state = "OK" if self.ok else "FAILED"
        return f"Suite {state}\n" + "\n".join(lines)
