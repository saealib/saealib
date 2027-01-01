"""Custom operator examples in the documentation repeat with the run seed."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from saealib import (
    Optimizer,
    Problem,
    max_fe,
)
from saealib.algorithm import GA
from saealib.crossover import BLXAlpha
from saealib.initializer import LHS
from saealib.mutation import Uniform
from saealib.parent_selection import Sequential
from saealib.strategy import Direct
from saealib.survivor_selection import Truncation

_DOCS = Path(__file__).resolve().parents[2] / "docs"
_CASES = (
    ("tutorials/custom_components.md", "MyMutation"),
    ("tutorials/custom_components.md", "MyCrossover"),
    ("framework/component.md", "ScaledMutation"),
    ("concepts/search_algorithms/mutation.md", "MidpointMutation"),
    ("concepts/search_algorithms/crossover.md", "AverageCrossover"),
)


def _doc_class(language: str, page: str, name: str):
    text = (_DOCS / language / page).read_text()
    for block in re.findall(r"^```python\n(.*?)^```", text, re.S | re.M):
        if re.search(rf"class {name}\b", block):
            namespace = {"__name__": "docpage"}
            exec(block, namespace)
            return namespace[name]
    raise AssertionError(f"class {name} not found in {language}/{page}")


def _problem() -> Problem:
    return Problem(
        func=lambda x: float(np.sum(np.asarray(x) ** 2)),
        dim=3,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0] * 3,
        ub=[2.0] * 3,
    )


def _algorithm(language: str, page: str, name: str) -> GA:
    operator = _doc_class(language, page, name)
    if name in ("MyMutation", "ScaledMutation", "MidpointMutation"):
        return GA(
            crossover=BLXAlpha(prob=0.7, alpha=0.4),
            mutation=operator(),
            parent_selection=Sequential(),
            survivor_selection=Truncation(),
        )
    if name == "MyCrossover":
        return GA(
            crossover=operator(0.9),
            mutation=Uniform(prob_var=0.3),
            parent_selection=Sequential(),
            survivor_selection=Truncation(),
        )
    return GA(
        crossover=operator(),
        mutation=Uniform(prob_var=0.3),
        parent_selection=Sequential(),
        survivor_selection=Truncation(),
    )


def _run_example(language: str, page: str, name: str, checked_runtime, seed: int):
    optimizer = Optimizer(
        _problem(),
        strategy=Direct(algorithm=_algorithm(language, page, name)),
        initializer=LHS(6, 4, seed),
        termination=max_fe(30),
    )
    with checked_runtime(optimizer, seed=seed) as runtime:
        runtime.run()
        result = runtime.result()
    return np.asarray(result.x, dtype=float), np.asarray(result.f, dtype=float)


@pytest.mark.parametrize("language", ["en", "ja"])
@pytest.mark.parametrize(
    ("page", "name"),
    _CASES,
    ids=[name for _, name in _CASES],
)
def test_documented_custom_operator_repeats_with_same_seed(
    checked_runtime, language: str, page: str, name: str
) -> None:
    first = _run_example(language, page, name, checked_runtime, 7)
    second = _run_example(language, page, name, checked_runtime, 7)
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])
