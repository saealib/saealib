"""Where shared vocabularies are defined and which modules may import them."""

from __future__ import annotations

import ast
import subprocess
import sys
from collections.abc import Iterator
from importlib import import_module
from pathlib import Path

import pytest

import saealib

SRC = Path(saealib.__file__).parent
CORE = "saealib.core"
VOCABULARY_MODULES = (
    "saealib._observations",
    "saealib._preparation_vocabulary",
    "saealib._vocabulary",
    "saealib.space.representation",
    "saealib.space.services",
)


def _core_imports(path: Path) -> Iterator[tuple[int, str]]:
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and f"{node.module}.".startswith(
            f"{CORE}."
        ):
            for alias in node.names:
                yield node.lineno, alias.name


def test_vocabulary_modules_do_not_import_the_core_package() -> None:
    found = [
        f"{module}:{line}: {name}"
        for module in VOCABULARY_MODULES
        for line, name in _core_imports(
            SRC.joinpath(*module.split(".")[1:]).with_suffix(".py")
        )
    ]
    assert found == []


def test_modules_outside_core_import_vocabulary_names_from_their_definition() -> None:
    names = {
        name for module in VOCABULARY_MODULES for name in import_module(module).__all__
    }
    found = [
        f"{path.relative_to(SRC)}:{line}: {name}"
        for path in sorted(SRC.rglob("*.py"))
        if path.relative_to(SRC).parts[0] != "core"
        for line, name in _core_imports(path)
        if name in names
    ]
    assert found == []


@pytest.mark.parametrize(
    "order",
    [
        ("saealib.diagnostics", "saealib.space.representation"),
        ("saealib.space.representation", "saealib.diagnostics"),
        ("saealib.core.contracts", "saealib._observations"),
        ("saealib._observations", "saealib.core.contracts"),
    ],
)
def test_vocabulary_modules_import_in_either_order(order: tuple[str, str]) -> None:
    subprocess.run(
        [sys.executable, "-c", f"import {order[0]}; import {order[1]}"],
        check=True,
        timeout=60,
    )


@pytest.mark.parametrize(
    ("name", "module"),
    [
        ("ProblemView", "saealib.problem"),
        ("PostCrossover", "saealib.operators"),
        ("PostMutation", "saealib.operators"),
        ("PostFitSurrogate", "saealib.surrogate"),
        ("PostFitComparisonSurrogate", "saealib.surrogate"),
    ],
)
def test_views_and_hook_wrappers_are_exported(name: str, module: str) -> None:
    home = import_module(module)
    assert name in home.__all__
    assert name in saealib.__all__
    assert getattr(saealib, name) is getattr(home, name)
