"""The speed tests run only when asked for: ``pytest -m bench`` (F.5.3)."""

from __future__ import annotations

import pytest


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if "bench" in (config.getoption("markexpr") or ""):
        return
    skip = pytest.mark.skip(reason="speed test: run with -m bench")
    for item in items:
        if "bench" in item.keywords:
            item.add_marker(skip)
