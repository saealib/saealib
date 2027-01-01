"""Documented evaluation plans and genome-native operator examples run."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from saealib import (
    Optimizer,
    Problem,
    max_fe,
)
from saealib.algorithm import GenomeGA
from saealib.crossover import Crossover
from saealib.initializer import Genome
from saealib.mutation import Mutation
from saealib.parent_selection import Sequential
from saealib.space import PermutationSpace
from saealib.strategy import Direct
from saealib.survivor_selection import Truncation

_DOCS = Path(__file__).parents[2] / "docs"
_BLOCK = re.compile(r"```python\n(.*?)```", re.DOTALL)
_LANGUAGES = ("en", "ja")


def _example(language: str, page: str, needle: str, name: str) -> dict[str, Any]:
    path = _DOCS / language / page
    text = path.read_text(encoding="utf-8")
    for match in _BLOCK.finditer(text):
        block = match.group(1)
        if needle in block:
            namespace: dict[str, Any] = {"__name__": "__main__"}
            exec(compile(block, name, "exec"), namespace)
            return namespace
    raise AssertionError(f"no python block with {needle!r} in {path}")


@pytest.mark.parametrize("language", _LANGUAGES)
def test_the_evaluation_plan_example_runs(language: str) -> None:
    namespace = _example(
        language,
        "concepts/execution_and_evaluation/evaluation.md",
        "EvaluationPlan.of(",
        "evaluation_plan_example",
    )
    plan = namespace["plan"]
    request = plan.requests[0]
    assert request.candidate_ids.tolist() == [3, 5]
    assert request.replicates == 2
    assert request.fidelity is None
    assert request.metadata == {"source": "docs"}


@pytest.mark.parametrize("language", _LANGUAGES)
def test_the_crossover_genomes_example_runs(language: str) -> None:
    namespace = _example(
        language,
        "concepts/search_algorithms/crossover.md",
        "crossover_genomes(",
        "crossover_genomes_example",
    )
    assert namespace["children"].array.tolist() == [[2, 1, 0], [0, 1, 2]]


@pytest.mark.parametrize("language", _LANGUAGES)
def test_the_mutate_genomes_example_runs(language: str) -> None:
    namespace = _example(
        language,
        "concepts/search_algorithms/mutation.md",
        "mutate_genomes(",
        "mutate_genomes_example",
    )
    assert namespace["mutated"].array.tolist() == [[2, 1, 0], [0, 1, 2]]


def test_the_documented_genome_operators_run_in_genome_ga(checked_runtime: Any) -> None:
    crossover = _example(
        "en",
        "concepts/search_algorithms/crossover.md",
        "crossover_genomes(",
        "crossover_operator",
    )["ReverseParentsCrossover"]
    mutation = _example(
        "en",
        "concepts/search_algorithms/mutation.md",
        "mutate_genomes(",
        "mutation_operator",
    )["ReverseMutation"]
    assert issubclass(crossover, Crossover)
    assert issubclass(mutation, Mutation)
    problem = Problem(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float))),
        dim=3,
        n_obj=1,
        direction=np.array([-1.0]),
        space=PermutationSpace(3),
    )
    optimizer = Optimizer(
        problem,
        strategy=Direct(
            algorithm=GenomeGA(
                crossover(),
                mutation(),
                Sequential(),
                Truncation(),
            )
        ),
        initializer=Genome(2, 2),
        termination=max_fe(4),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
        result = runtime.result()
    assert result.fe == 4
    assert len(result.archive) > 0
