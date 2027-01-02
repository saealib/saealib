"""The diagnostic codes the driven runtime's commit point and requests report."""

from __future__ import annotations

import ast
from pathlib import Path
from types import ModuleType

from saealib import transition
from saealib.diagnostics import DIAGNOSTIC_CODES
from saealib.execution import (
    _step_execution as driver,
)
from saealib.execution import commit

_CODE_KEYWORD = "code"
_CODE_FUNCTIONS = frozenset({"_config_error", "_diagnostic", "_reject"})


def _module_strings(module: ModuleType) -> dict[str, str]:
    """Return the string constants the module declares."""
    return {name: value for name, value in vars(module).items() if type(value) is str}


def _text_of(node: ast.expr, strings: dict[str, str]) -> str | None:
    """Return the text one expression names, if the module can resolve it."""
    if isinstance(node, ast.Constant) and type(node.value) is str:
        return node.value
    if isinstance(node, ast.Name):
        return strings.get(node.id)
    return None


def _reported_codes(module: ModuleType) -> set[str]:
    """Return the code strings one module reports, read from its own source."""
    strings = _module_strings(module)
    assert module.__file__ is not None
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    codes: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        for keyword in node.keywords:
            if keyword.arg == _CODE_KEYWORD:
                text = _text_of(keyword.value, strings)
                if text is not None:
                    codes.add(text)
        if (
            isinstance(node.func, ast.Name)
            and node.func.id in _CODE_FUNCTIONS
            and len(node.args) >= 3
        ):
            text = _text_of(node.args[2], strings)
            if text is not None:
                codes.add(text)
    return codes


def test_the_driven_runtime_reports_only_registered_codes() -> None:
    commit_codes = _reported_codes(commit)
    driver_codes = _reported_codes(driver)
    codes = commit_codes | driver_codes | _reported_codes(transition)

    assert commit_codes
    assert driver_codes
    for code in sorted(codes):
        descriptor = DIAGNOSTIC_CODES.get(code)
        assert descriptor is not None
        assert descriptor.description
        assert "\n" not in descriptor.description
