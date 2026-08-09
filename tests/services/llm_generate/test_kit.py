"""Interface test kit and adapter-run coverage for ``llm_generate``."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from agentic_workflow_system.services.llm_generate import (
    Aioboto3LLMGenerateAdapter,
    GoogleGenaiLLMGenerateAdapter,
)
from agentic_workflow_system.services.llm_generate.test_kit import (
    DEFAULT_CASES,
    FakeLLMGenerateAdapter,
    TestStatus,
    run_on_adapter,
    run_on_adapters,
    run_registered_adapters,
    run_test_kit,
)


@pytest.mark.asyncio
async def test_kit_passes_on_fake_adapter() -> None:
    report = await run_test_kit(FakeLLMGenerateAdapter())
    assert report.ok
    assert report.adapter_name == "fake"
    assert report.passed == len(DEFAULT_CASES)
    assert report.failed == 0
    assert report.errors == 0


@pytest.mark.asyncio
async def test_kit_reports_failure_when_adapter_breaks_contract() -> None:
    class BrokenAdapter(FakeLLMGenerateAdapter):
        name = "broken"

        async def generate(self, request):  # type: ignore[no-untyped-def]
            from agentic_workflow_system.services.llm_generate.interface import (
                GenerateResponse,
            )

            return GenerateResponse(text=None, model="broken")

    report = await run_on_adapter(
        BrokenAdapter(), case_names=["generate_text", "adapter_has_name"]
    )
    by_name = {result.name: result for result in report.results}
    assert by_name["adapter_has_name"].status is TestStatus.PASSED
    assert by_name["generate_text"].status is TestStatus.FAILED
    assert not report.ok


@pytest.mark.asyncio
async def test_run_on_adapters_suite_summary() -> None:
    suite = await run_on_adapters(
        [FakeLLMGenerateAdapter()], case_names=["adapter_has_name"]
    )
    assert suite.ok
    assert "fake" in suite.summary()


@pytest.mark.asyncio
async def test_kit_unknown_case_name_raises() -> None:
    with pytest.raises(ValueError, match="Unknown test case"):
        await run_test_kit(FakeLLMGenerateAdapter(), case_names=["does_not_exist"])


@pytest.mark.asyncio
async def test_kit_passes_on_mocked_aioboto3_adapter(
    mock_aioboto3_session: MagicMock,
) -> None:
    adapter = Aioboto3LLMGenerateAdapter(session=mock_aioboto3_session)
    report = await run_on_adapter(adapter)
    assert report.ok, report.summary()
    assert report.adapter_name == "aioboto3"


@pytest.mark.asyncio
async def test_kit_passes_on_mocked_google_genai_adapter(
    mock_google_client: MagicMock,
) -> None:
    adapter = GoogleGenaiLLMGenerateAdapter(client=mock_google_client)
    report = await run_on_adapter(adapter)
    assert report.ok, report.summary()
    assert report.adapter_name == "google_genai"


@pytest.mark.asyncio
async def test_run_registered_adapters_with_injected_clients(
    mock_aioboto3_session: MagicMock,
    mock_google_client: MagicMock,
) -> None:
    suite = await run_registered_adapters(
        names=["aioboto3", "google_genai"],
        adapter_kwargs={
            "aioboto3": {"session": mock_aioboto3_session},
            "google_genai": {"client": mock_google_client},
        },
        include_fake=True,
    )
    assert suite.ok, suite.summary()
    assert {r.adapter_name for r in suite.reports} == {
        "aioboto3",
        "google_genai",
        "fake",
    }
