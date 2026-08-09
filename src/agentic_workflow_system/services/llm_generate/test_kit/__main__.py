"""CLI: run the LLM generate interface test kit on adapters.

Examples:
  python -m agentic_workflow_system.services.llm_generate.test_kit --fake
  python -m agentic_workflow_system.services.llm_generate.test_kit --adapters aioboto3
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from agentic_workflow_system.services.llm_generate.test_kit.adapter_run import (
    run_registered_adapters,
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run LLM generate interface tests against adapters"
    )
    parser.add_argument(
        "--adapters",
        nargs="*",
        default=None,
        help="Adapter names to run (default: all registered). Ignored with --fake-only.",
    )
    parser.add_argument(
        "--fake",
        action="store_true",
        help="Also include the in-memory fake adapter",
    )
    parser.add_argument(
        "--fake-only",
        action="store_true",
        help="Run only the in-memory fake adapter (no provider credentials needed)",
    )
    parser.add_argument(
        "--cases",
        nargs="*",
        default=None,
        help="Optional subset of case names to run",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full SuiteTestReport as JSON",
    )
    return parser.parse_args(argv)


async def _async_main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if args.fake_only:
        from agentic_workflow_system.services.llm_generate.test_kit.fake import (
            FakeLLMGenerateAdapter,
        )
        from agentic_workflow_system.services.llm_generate.test_kit.runner import (
            run_adapters,
        )

        report = await run_adapters([FakeLLMGenerateAdapter()], case_names=args.cases)
    else:
        report = await run_registered_adapters(
            names=args.adapters,
            include_fake=args.fake,
            case_names=args.cases,
        )

    if args.json:
        print(report.model_dump_json(indent=2))
    else:
        print(report.summary())
        for adapter_report in report.reports:
            for result in adapter_report.results:
                mark = {
                    "passed": "PASS",
                    "failed": "FAIL",
                    "error": "ERROR",
                    "skipped": "SKIP",
                }[result.status]
                suffix = f" — {result.message}" if result.message else ""
                print(f"  [{mark}] {adapter_report.adapter_name}::{result.name}{suffix}")

    return 0 if report.ok else 1


def main(argv: list[str] | None = None) -> None:
    raise SystemExit(asyncio.run(_async_main(argv)))


if __name__ == "__main__":
    main(sys.argv[1:])
