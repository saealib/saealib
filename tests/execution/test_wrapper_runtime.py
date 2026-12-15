"""Wrapping components inside the driven runtime."""

from __future__ import annotations

from contextlib import closing
from typing import Any

import numpy as np
import pytest
from test_driver import Strategy, _make

from saealib.exceptions import ReplacementRejectedError
from saealib.execution.commit import SetParameter
from saealib.execution.driving import StepStatus
from saealib.operators import CrossoverBLXAlpha, MutationUniform
from saealib.surrogate.rbf import RBFSurrogate
from saealib.surrogate.rbf_kernels import GaussianKernel
from saealib.wrappers import (
    _PostCrossover,
    _PostFitSurrogate,
    _PostMutation,
)

CANDIDATES = np.array([[0.25, 0.5], [0.75, 1.0]])
PARENTS = np.stack([CANDIDATES, CANDIDATES[::-1]], axis=0)
BOUNDS = (np.full(2, -2.0), np.full(2, 2.0))
TRAIN_X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]])
TRAIN_Y = np.array([[1.0], [2.0], [3.0]])


class WrapperStrategy(Strategy):
    """A strategy that calls wrapped operators and a wrapped surrogate."""

    def __init__(
        self,
        crossover_hook: Any,
        mutation_hook: Any,
        fit_hook: Any,
    ) -> None:
        super().__init__()
        self.crossover = _PostCrossover(
            CrossoverBLXAlpha(prob=1.0, alpha=0.4), (crossover_hook,)
        )
        self.mutation = _PostMutation(
            MutationUniform(prob=1.0, prob_var=1.0), (mutation_hook,)
        )
        self.model = _PostFitSurrogate(RBFSurrogate(GaussianKernel()), (fit_hook,))

    def _propose(self, population, progress, limit):
        self.crossover.crossover_batch(PARENTS, BOUNDS)
        self.mutation.mutate_batch(CANDIDATES, BOUNDS)
        self.model.fit(TRAIN_X, TRAIN_Y)
        return super()._propose(population, progress, limit)


def _records(runtime: Any, role: str) -> list[tuple[str, str, str]]:
    return [
        (str(record.position), record.method, record.status)
        for record in runtime.hooks.trace or []
        if record.role == role
    ]


def test_wrapped_operators_record_both_positions_and_mark_inner_calls_nested() -> None:
    crossover_rng: list[Any] = []
    mutation_rng: list[Any] = []
    fit_rng: list[Any] = []
    node = WrapperStrategy(
        lambda offspring, parents, rng: crossover_rng.append(rng) or offspring,
        lambda offspring, mutate_range, rng: mutation_rng.append(rng) or offspring,
        lambda train_x, train_y, rng: fit_rng.append(rng),
    )
    runtime = _make(node, trace=True)
    traces: list[tuple[str, str, str, bool]] = []
    runtime.hooks.subscribe(
        lambda event: traces.append(
            (event.role, str(event.position), event.phase, event.nested)
        ),
        role="crossover",
    )
    runtime.hooks.subscribe(
        lambda event: traces.append(
            (event.role, str(event.position), event.phase, event.nested)
        ),
        role="mutation",
    )
    runtime.hooks.subscribe(
        lambda event: traces.append(
            (event.role, str(event.position), event.phase, event.nested)
        ),
        role="surrogate",
    )
    with closing(runtime):
        assert runtime.step() is StepStatus.ADVANCED
        crossover = runtime.tree.position_of(node.crossover)
        crossover_inner = runtime.tree.position_of(node.crossover.inner)
        mutation = runtime.tree.position_of(node.mutation)
        mutation_inner = runtime.tree.position_of(node.mutation.inner)
        model = runtime.tree.position_of(node.model)
        model_inner = runtime.tree.position_of(node.model.inner)
        assert _records(runtime, "crossover") == [
            (str(crossover), "crossover_batch", "ok"),
            (str(crossover_inner), "crossover_batch", "ok"),
        ]
        assert _records(runtime, "mutation") == [
            (str(mutation), "mutate_batch", "ok"),
            (str(mutation_inner), "mutate_batch", "ok"),
        ]
        assert _records(runtime, "surrogate") == [
            (str(model), "fit", "ok"),
            (str(model_inner), "fit", "ok"),
        ]
        expected = [
            ("crossover", str(crossover), "before", False),
            ("crossover", str(crossover_inner), "before", True),
            ("crossover", str(crossover_inner), "after", True),
            ("crossover", str(crossover), "after", False),
            ("mutation", str(mutation), "before", False),
            ("mutation", str(mutation_inner), "before", True),
            ("mutation", str(mutation_inner), "after", True),
            ("mutation", str(mutation), "after", False),
            ("surrogate", str(model), "before", False),
            ("surrogate", str(model_inner), "before", True),
            ("surrogate", str(model_inner), "after", True),
            ("surrogate", str(model), "after", False),
        ]
        assert traces == expected
        assert crossover_rng == [node.crossover.rng] * len(PARENTS)
        assert mutation_rng == [node.mutation.rng] * len(CANDIDATES)
        assert fit_rng == [node.model.rng]
        assert all(rng is not node.crossover.inner.rng for rng in crossover_rng)
        assert all(rng is not node.mutation.inner.rng for rng in mutation_rng)
        assert node.crossover.rng is not node.crossover.inner.rng
        assert node.mutation.rng is not node.mutation.inner.rng
        assert node.model.rng is not node.model.inner.rng


def test_setting_a_parameter_on_the_wrapper_is_rejected_and_on_inner_is_applied() -> (
    None
):
    node = WrapperStrategy(
        lambda offspring, parents, rng: offspring,
        lambda offspring, mutate_range, rng: offspring,
        lambda train_x, train_y, rng: None,
    )
    runtime = _make(node)
    with closing(runtime):
        inner_position = runtime.tree.position_of(node.crossover.inner)
        runtime.request(SetParameter(inner_position, "prob", 0.25))
        assert runtime.step() is StepStatus.ADVANCED
        assert node.crossover.inner.prob == 0.25
        assert node.crossover.prob == 0.25

    rejected_node = WrapperStrategy(
        lambda offspring, parents, rng: offspring,
        lambda offspring, mutate_range, rng: offspring,
        lambda train_x, train_y, rng: None,
    )
    rejecting = _make(rejected_node, on_rejection="stop")
    with closing(rejecting):
        wrapper_position = rejecting.tree.position_of(rejected_node.crossover)
        rejecting.request(SetParameter(wrapper_position, "prob", 0.25))
        with pytest.raises(ReplacementRejectedError):
            rejecting.step()
        assert rejected_node.crossover.prob == 1.0
