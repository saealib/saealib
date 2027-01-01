"""End-to-end parent and cooperative-coevolution examples for child optimizations."""

from __future__ import annotations

from typing import Any

import numpy as np
from _evaluator_limits import _runtime_configured
from _support.scripted_evaluators import ScriptedEvaluator
from _support.sticky import StickyDict
from _support.strategy_nodes import ScriptedStrategy

from saealib import (
    Problem,
    max_gen,
)
from saealib.execution.optimizer import (
    Optimizer,
)
from saealib.execution.step_status import (
    StepStatus,
)
from saealib.initializer import Random
from saealib.strategy import Proposal


class _Alternating(Optimizer):
    _required_children = ()

    def __init__(self, first: Optimizer, second: Optimizer) -> None:
        super().__init__(strategy=None, initializer=None, termination=max_gen(5))
        self.first = first
        self.second = second

    def initialize(self, population, archive, pareto_archive, *, limit):
        return Proposal(candidates=population.empty_like())

    def propose(self, population, archive, pareto_archive, *, limit):
        assert self.first is not None
        assert self.second is not None
        self.first.step_once()
        self.second.step_once()
        return Proposal(candidates=population.empty_like())

    def apply_results(self, results, population, archive, pareto_archive):
        pass
        return population


def _problem(dim: int, func: Any | None = None) -> Problem:
    def default(x: Any) -> np.ndarray:
        return np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))])

    return Problem(
        func=default if func is None else func,
        dim=dim,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0] * dim,
        ub=[5.0] * dim,
    )


def test_two_children_of_different_dimensions_advance_alternately() -> None:
    first = Optimizer(
        strategy=ScriptedStrategy(n=2),
        initializer=Random(2, 2),
        termination=max_gen(1),
        problem=_problem(2),
    )
    second = Optimizer(
        strategy=ScriptedStrategy(n=2),
        initializer=Random(2, 2),
        termination=max_gen(1),
        problem=_problem(3),
    )
    root = _Alternating(first, second)
    runtime = _runtime_configured(root, _problem(1), ScriptedEvaluator(), seed=3)
    try:
        runtime.run()
        assert first.observation.finish_reason == "termination"
        assert second.observation.finish_reason == "termination"
        assert len(first.observation.archive) > 0
        assert len(second.observation.archive) > 0
        assert first.observation.archive.get_array("x").shape[1] == 2
        assert second.observation.archive.get_array("x").shape[1] == 3
        assert first.observation.position != second.observation.position
        assert first.observation.fe > 0
        assert second.observation.fe > 0
    finally:
        runtime.close()
    assert first.observation.finish_reason == "termination"
    assert second.observation.finish_reason == "termination"


class _Cooperative(Optimizer):
    _required_children = ()

    def __init__(self, fail: dict[str, bool] | None = None) -> None:
        super().__init__(strategy=None, initializer=None, termination=None)
        self.block_values = np.zeros(4)
        self.first: Optimizer | None = None
        self.second: Optimizer | None = None
        self.fail = None if fail is None else StickyDict(fail)

    def initialize(self, population, archive, pareto_archive, *, limit):
        return Proposal(candidates=population.empty_like())

    def propose(self, population, archive, pareto_archive, *, limit):
        assert self.first is not None
        assert self.second is not None
        self.first.step_once()
        self.block_values = self._with_block(
            self.block_values, 0, self.first.observation.archive
        )
        if self.fail is not None and self.fail["once"]:
            self.fail["once"] = False
            raise RuntimeError("the middle of the step failed")
        self.second.step_once()
        self.block_values = self._with_block(
            self.block_values, 2, self.second.observation.archive
        )
        return Proposal(candidates=population.empty_like())

    def apply_results(self, results, population, archive, pareto_archive):
        pass
        return population

    def should_stop(self, observation: Any) -> bool:
        assert self.first is not None
        assert self.second is not None
        return (
            self.first.observation.finish_reason is not None
            and self.second.observation.finish_reason is not None
        )

    @staticmethod
    def _with_block(shared: np.ndarray, start: int, archive: Any) -> np.ndarray:
        if not len(archive):
            return shared
        best = int(np.argmin(archive.get_array("f")[:, 0]))
        values = np.asarray(shared, dtype=float).copy()
        values[start : start + 2] = archive.get_array("x")[best]
        return values


def _cooperative_run(fail_once: bool) -> tuple[Any, ...]:
    target = np.zeros(4)
    parent = _Cooperative({"once": True} if fail_once else None)

    def block(start: int) -> Any:
        def objective(x: Any) -> np.ndarray:
            values = np.asarray(parent.block_values, dtype=float).copy()
            values[start : start + 2] = np.asarray(x, dtype=float)
            return np.array([float(np.sum((values - target) ** 2))])

        return objective

    first = Optimizer(
        strategy=ScriptedStrategy(n=2),
        initializer=Random(2, 2),
        termination=max_gen(1),
        problem=_problem(2, block(0)),
    )
    second = Optimizer(
        strategy=ScriptedStrategy(n=2),
        initializer=Random(2, 2),
        termination=max_gen(1),
        problem=_problem(2, block(2)),
    )
    parent.first = first
    parent.second = second
    evaluator = ScriptedEvaluator()
    runtime = _runtime_configured(parent, _problem(1), evaluator, seed=7)
    try:
        failed = False
        while True:
            try:
                status = runtime.step()
            except RuntimeError as error:
                assert str(error) == "the middle of the step failed"
                failed = True
                continue
            if status is StepStatus.FINISHED:
                break
        assert failed is fail_once
        return (
            parent.block_values.tolist(),
            first.observation.fe,
            second.observation.fe,
            first.observation.archive.get_array("id")[
                : len(first.observation.archive)
            ].tolist(),
            second.observation.archive.get_array("id")[
                : len(second.observation.archive)
            ].tolist(),
            first.observation.archive.get_array("x")[
                : len(first.observation.archive)
            ].tolist(),
            second.observation.archive.get_array("x")[
                : len(second.observation.archive)
            ].tolist(),
            runtime.ledger.charged,
            len(evaluator.submitted),
        )
    finally:
        runtime.close()


def test_cooperative_coevolution_matches_after_a_mid_step_failure() -> None:
    uninterrupted = _cooperative_run(False)
    interrupted = _cooperative_run(True)
    assert interrupted == uninterrupted
    assert any(value != 0.0 for value in uninterrupted[0])
