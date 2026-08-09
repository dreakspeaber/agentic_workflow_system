"""Shared fixtures."""

from __future__ import annotations

import os

import pytest
from prefect.testing.utilities import prefect_test_harness

os.environ.setdefault("AWS_PUBSUB_ADAPTER", "memory")


@pytest.fixture(scope="session")
def prefect_db():
    """Ephemeral Prefect API for adaptive objective flow tests."""
    with prefect_test_harness():
        yield
