"""Where shared vocabularies are defined and which modules may import them."""

from __future__ import annotations

import subprocess
import sys
from importlib import import_module

import pytest

import saealib


@pytest.mark.parametrize(
    "order",
    [
        ("saealib.diagnostics", "saealib.space.representation"),
        ("saealib.space.representation", "saealib.diagnostics"),
    ],
)
def test_vocabulary_modules_import_in_either_order(order: tuple[str, str]) -> None:
    subprocess.run(
        [sys.executable, "-c", f"import {order[0]}; import {order[1]}"],
        check=True,
        timeout=60,
    )


@pytest.mark.parametrize(
    ("name", "module", "root_exported"),
    [
        ("ProblemView", "saealib.problem", True),
        ("Post", "saealib.crossover", False),
        ("Post", "saealib.mutation", False),
        ("PostFitSurrogate", "saealib.surrogate", False),
        ("PostFitComparison", "saealib.surrogate", False),
    ],
)
def test_views_and_hook_wrappers_are_exported(
    name: str, module: str, root_exported: bool
) -> None:
    home = import_module(module)
    assert name in home.__all__
    if root_exported:
        assert name in saealib.__all__
        assert getattr(saealib, name) is getattr(home, name)
    else:
        assert name not in saealib.__all__
        assert not hasattr(saealib, name)
