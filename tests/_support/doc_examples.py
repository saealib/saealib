"""Helpers for executing Python examples embedded in the documentation."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

_DOCS = Path(__file__).resolve().parents[2] / "docs"
_BLOCK = re.compile(r"```python\n(.*?)```", re.DOTALL)


def example(language: str, page: str, needle: str, name: str) -> dict[str, Any]:
    """Execute and return the namespace for the matching documentation block."""
    path = _DOCS / language / page
    text = path.read_text(encoding="utf-8")
    for match in _BLOCK.finditer(text):
        block = match.group(1)
        if needle in block:
            namespace: dict[str, Any] = {"__name__": "__main__"}
            exec(compile(block, name, "exec"), namespace)
            return namespace
    raise AssertionError(f"no python block with {needle!r} in {path}")
