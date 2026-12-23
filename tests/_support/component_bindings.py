"""Binding stores owned by one component test."""

from __future__ import annotations

from typing import Any

import pytest

BINDING_STORES: list[Any] = []


@pytest.fixture(autouse=True)
def close_bindings() -> Any:
    yield
    for store in BINDING_STORES:
        store.close()
    BINDING_STORES.clear()
