"""Feedback-builder roles inside the driven runtime.

A builder child of a strategy reads the objective count from the problem the
run bound to it, and a wrapper records its own call and the call of the builder
it holds.
"""

from __future__ import annotations

import numpy as np
from _support.driven_runtimes import scripted_runtime
from _support.strategy_nodes import ScriptedStrategy

from saealib.comparators import SingleObjectiveComparator
from saealib.exceptions import ConfigurationError
from saealib.execution.driving import StepStatus
from saealib.feedback import (
    ComparatorWorstFallback,
    MixedFeedback,
    NoFeedback,
)
from saealib.population import Population, PopulationAttribute
from saealib.problem import ProblemView


def _comparator() -> SingleObjectiveComparator:
    return SingleObjectiveComparator(direction=np.array([-1.0]))


def _candidates() -> Population:
    attributes = [
        PopulationAttribute("id", np.int64, (), default=-1),
        PopulationAttribute("x", np.float64, (1,)),
        PopulationAttribute("f", np.float64, (1,)),
        PopulationAttribute("g", np.float64, (0,)),
        PopulationAttribute("cv", np.float64, (), default=0.0),
    ]
    population = Population(attributes, 2)
    population._extend_internal(
        {
            "id": np.array([10, 11], dtype=np.int64),
            "x": np.array([[0.1], [0.2]], dtype=np.float64),
            "f": np.array([[1.0], [3.0]], dtype=np.float64),
            "g": np.empty((2, 0), dtype=np.float64),
            "cv": np.zeros(2, dtype=np.float64),
        },
        preserve_ids=True,
    )
    return population


class Reading(ScriptedStrategy):
    """A strategy whose builder reads the bound problem's objective count."""

    def __init__(self) -> None:
        super().__init__()
        self.builder = NoFeedback()
        self.result = None
        self.unbound = None

    def _propose(self, population, progress, limit):
        try:
            NoFeedback().build(
                population,
                None,
                None,
                [],
                population=population,
                comparator=_comparator(),
            )
        except ConfigurationError as error:
            self.unbound = error.code
        self.result = self.builder.build(
            population,
            None,
            None,
            [],
            population=population,
            comparator=_comparator(),
        )
        return super()._propose(population, progress, limit)


class Wrapping(ScriptedStrategy):
    """A strategy whose feedback builder holds another builder."""

    def __init__(self) -> None:
        super().__init__()
        self.builder = ComparatorWorstFallback(MixedFeedback())

    def _propose(self, population, progress, limit):
        candidates = _candidates()
        self.builder.build(
            candidates,
            None,
            None,
            [],
            population=candidates,
            comparator=_comparator(),
        )
        return super()._propose(population, progress, limit)


def _records(runtime, role: str) -> list[tuple[str, str, str]]:
    """Return (position, method, status) of the trace records of one role."""
    return [
        (str(record.position), record.method, record.status)
        for record in runtime.hooks.trace or []
        if record.role == role
    ]


def test_a_builder_without_a_problem_reads_the_bound_one() -> None:
    node = Reading()
    runtime = scripted_runtime(node)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert node.unbound == "component_unbound"
        assert node.result.f.shape == (0, 1)
        assert isinstance(node.builder.problem, ProblemView)
        assert node.builder.problem is runtime.optimization.observation.problem
    finally:
        runtime.close()


def test_a_wrapper_records_at_its_own_and_the_inner_builder_position() -> None:
    node = Wrapping()
    runtime = scripted_runtime(node, trace=True)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        outer = runtime.tree.position_of(node.builder)
        inner = runtime.tree.position_of(node.builder.inner)
        assert outer != inner
        assert _records(runtime, "feedback") == [
            (str(outer), "build", "ok"),
            (str(inner), "build", "ok"),
        ]
    finally:
        runtime.close()
