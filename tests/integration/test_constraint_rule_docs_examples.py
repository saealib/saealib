"""The constraint-rule, augmented-Lagrangian, and custom-comparator docs run."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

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


def _run(block: str, name: str) -> dict[str, object]:
    namespace: dict[str, object] = {"__name__": "__main__"}
    exec(compile(block, name, "exec"), namespace)
    return namespace


@pytest.mark.parametrize("language", ["en", "ja"])
def test_the_constraint_rule_example_runs(language: str) -> None:
    path = _DOCS / language / "concepts" / "problem_and_ranking" / "constraints.md"
    namespace = _run(_example_block(path, "class ViolationAsObjective"), str(path))
    state: Any = namespace["state"]
    assert len(state.archive) > 0


@pytest.mark.parametrize("language", ["en", "ja"])
def test_the_augmented_lagrangian_controller_example_runs(language: str) -> None:
    path = _DOCS / language / "concepts" / "problem_and_ranking" / "constraints.md"
    namespace = _run(_example_block(path, "class AugmentedLagrangian"), str(path))
    runtime: Any = namespace["runtime"]
    state: Any = namespace["state"]
    rule = runtime.optimizer.comparator.constraint_rule
    assert float(rule.lam[0]) == pytest.approx(1.0, abs=0.05)
    archive = state.archive
    feasible = archive.get_array("g").reshape(-1) <= 0.0
    assert feasible.any()
    best_f = float(archive.get_array("f").reshape(-1)[feasible].min())
    assert best_f == pytest.approx(0.5, abs=0.05)


@pytest.mark.parametrize("language", ["en", "ja"])
def test_the_custom_comparator_example_runs(language: str) -> None:
    path = _DOCS / language / "concepts" / "problem_and_ranking" / "comparators.md"
    namespace = _run(_example_block(path, "class FirstObjectiveComparator"), str(path))
    state: Any = namespace["state"]
    assert len(state.archive) > 0
