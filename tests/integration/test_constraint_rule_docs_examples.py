"""The constraint-rule, augmented-Lagrangian, and custom-comparator docs run."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_DOCS = Path(__file__).parents[2] / "docs"
_BLOCK = re.compile(r"```python\n(.*?)```", re.DOTALL)


def _example_block(path: Path, needle: str) -> str:
    text = path.read_text(encoding="utf-8")
    for match in _BLOCK.finditer(text):
        block = match.group(1)
        if needle in block:
            return block
    raise AssertionError(f"no python block with {needle!r} in {path}")


def _run(block: str, name: str) -> None:
    namespace: dict[str, object] = {"__name__": "__main__"}
    exec(compile(block, name, "exec"), namespace)


@pytest.mark.parametrize("language", ["en", "ja"])
def test_the_constraint_rule_example_runs(language: str) -> None:
    path = _DOCS / language / "concepts" / "problem_and_ranking" / "constraints.md"
    _run(_example_block(path, "class ViolationAsObjective"), str(path))


@pytest.mark.parametrize("language", ["en", "ja"])
def test_the_augmented_lagrangian_controller_example_runs(language: str) -> None:
    path = _DOCS / language / "concepts" / "problem_and_ranking" / "constraints.md"
    _run(_example_block(path, "class AugmentedLagrangian"), str(path))


@pytest.mark.parametrize("language", ["en", "ja"])
def test_the_custom_comparator_example_runs(language: str) -> None:
    path = _DOCS / language / "concepts" / "problem_and_ranking" / "comparators.md"
    _run(_example_block(path, "class FirstObjectiveComparator"), str(path))
