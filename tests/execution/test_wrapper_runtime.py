"""Wrapping components inside the driven runtime."""

from __future__ import annotations

from contextlib import closing
from typing import Any, ClassVar

import numpy as np
import pytest
from _support.component_fakes import (
    WRAPPER_BOUNDS,
    WRAPPER_CANDIDATES,
    WRAPPER_PARENTS,
    WRAPPER_TRAIN_X,
    WRAPPER_TRAIN_Y,
    WrappedComponentStrategy,
)
from _support.driven_runtimes import scripted_runtime
from _support.strategy_nodes import ScriptedStrategy

from saealib.crossover import (
    Crossover,
    PostCrossover,
)
from saealib.exceptions import ReplacementRejectedError
from saealib.execution.commit import SetParameter
from saealib.execution.driving import StepStatus
from saealib.mutation import (
    Mutation,
    PostMutation,
)
from saealib.surrogate import (
    ComparisonSurrogate,
    PostFitComparisonSurrogate,
    PostFitSurrogate,
)
from saealib.surrogate.prediction import SurrogatePrediction
from saealib.surrogate.rbf import RBFSurrogate
from saealib.surrogate.rbf_kernels import GaussianKernel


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
    node = WrappedComponentStrategy(
        lambda offspring, parents, rng: crossover_rng.append(rng) or offspring,
        lambda offspring, mutate_range, rng: mutation_rng.append(rng) or offspring,
        lambda train_x, train_y, rng: fit_rng.append(rng),
    )
    runtime = scripted_runtime(node, trace=True)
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
        assert crossover_rng == [node.crossover.rng] * len(WRAPPER_PARENTS)
        assert mutation_rng == [node.mutation.rng] * len(WRAPPER_CANDIDATES)
        assert fit_rng == [node.model.rng]
        assert all(rng is not node.crossover.inner.rng for rng in crossover_rng)
        assert all(rng is not node.mutation.inner.rng for rng in mutation_rng)
        assert node.crossover.rng is not node.crossover.inner.rng
        assert node.mutation.rng is not node.mutation.inner.rng
        assert node.model.rng is not node.model.inner.rng


def test_setting_a_parameter_on_the_wrapper_is_rejected_and_on_inner_is_applied() -> (
    None
):
    node = WrappedComponentStrategy(
        lambda offspring, parents, rng: offspring,
        lambda offspring, mutate_range, rng: offspring,
        lambda train_x, train_y, rng: None,
    )
    runtime = scripted_runtime(node)
    with closing(runtime):
        inner_position = runtime.tree.position_of(node.crossover.inner)
        runtime.request(SetParameter(inner_position, "prob", 0.25))
        assert runtime.step() is StepStatus.ADVANCED
        assert node.crossover.inner.prob == 0.25
        assert node.crossover.prob == 0.25

    rejected_node = WrappedComponentStrategy(
        lambda offspring, parents, rng: offspring,
        lambda offspring, mutate_range, rng: offspring,
        lambda train_x, train_y, rng: None,
    )
    rejecting = scripted_runtime(rejected_node, on_rejection="stop")
    with closing(rejecting):
        wrapper_position = rejecting.tree.position_of(rejected_node.crossover)
        rejecting.request(SetParameter(wrapper_position, "prob", 0.25))
        with pytest.raises(ReplacementRejectedError):
            rejecting.step()
        assert rejected_node.crossover.prob == 1.0


class _MeanCrossover(Crossover):
    def crossover_batch(self, parents_batch, bounds=None, rng=None):
        mean = np.asarray(parents_batch, dtype=float).mean(axis=1)
        return np.repeat(mean[:, None, :], self.n_children, axis=1)


class _ShiftMutation(Mutation):
    def mutate_batch(self, candidates_batch, mutate_range, rng=None):
        return np.asarray(candidates_batch, dtype=float) + 0.125


class _SequenceStrategy(ScriptedStrategy):
    """A strategy whose wrapped parts apply two hooks that change values."""

    def __init__(self, log: list[str]) -> None:
        super().__init__()
        self.crossover_order: list[str] = []
        self.mutation_order: list[str] = []
        self.fit_order: list[str] = []

        def first_crossover(offspring, parents, rng):
            self.crossover_order.append("first")
            return offspring + 0.25

        def second_crossover(offspring, parents, rng):
            self.crossover_order.append("second")
            return offspring * 2.0

        def first_mutation(offspring, mutate_range, rng):
            self.mutation_order.append("first")
            return offspring + 0.5

        def second_mutation(offspring, mutate_range, rng):
            self.mutation_order.append("second")
            return offspring * 2.0

        def first_fit(train_x, train_y, rng):
            self.fit_order.append("first")
            log.append("first_fit")

        def second_fit(train_x, train_y, rng):
            self.fit_order.append("second")
            log.append("second_fit")

        self.crossover = PostCrossover(
            _MeanCrossover(),
            (first_crossover, second_crossover),
        )
        self.mutation = PostMutation(
            _ShiftMutation(),
            (first_mutation, second_mutation),
        )
        self.model = PostFitSurrogate(
            RBFSurrogate(GaussianKernel()), (first_fit, second_fit)
        )
        self.values: list[tuple[np.ndarray, np.ndarray]] = []

    def _propose(self, population, progress, limit):
        crossover_value = self.crossover.crossover_batch(
            WRAPPER_PARENTS, WRAPPER_BOUNDS
        )
        mutation_value = self.mutation.mutate_batch(WRAPPER_CANDIDATES, WRAPPER_BOUNDS)
        self.model.fit(WRAPPER_TRAIN_X, WRAPPER_TRAIN_Y)
        self.values.append(
            (np.array(crossover_value, copy=True), np.array(mutation_value, copy=True))
        )
        return super()._propose(population, progress, limit)


def test_wrapper_parts_apply_several_hooks_in_order_and_change_driven_values() -> None:
    log: list[str] = []
    node = _SequenceStrategy(log)
    runtime = scripted_runtime(node)
    with closing(runtime):
        assert runtime.step() is StepStatus.ADVANCED
        assert node.crossover_order == ["first", "second"] * len(WRAPPER_PARENTS)
        assert node.mutation_order == ["first", "second"] * len(WRAPPER_CANDIDATES)
        assert node.fit_order == ["first", "second"]
        assert log == ["first_fit", "second_fit"]
        crossover_value, mutation_value = node.values[0]
        mean = WRAPPER_PARENTS.astype(float).mean(axis=1)
        expected_crossover = (np.repeat(mean[:, None, :], 2, axis=1) + 0.25) * 2.0
        expected_mutation = (WRAPPER_CANDIDATES.astype(float) + 0.125 + 0.5) * 2.0
        np.testing.assert_array_equal(crossover_value, expected_crossover)
        np.testing.assert_array_equal(mutation_value, expected_mutation)
        assert node.crossover.rng is not node.crossover.inner.rng
        assert node.mutation.rng is not node.mutation.inner.rng
        assert node.model.rng is not node.model.inner.rng


class _ComparisonModel(ComparisonSurrogate):
    default_transform: ClassVar = {"x": None}
    provides_uncertainty = True

    def __init__(self) -> None:
        self.fitted = False
        self.probed: list[np.ndarray] = []

    def fit(self, train_x, train_y) -> None:
        self.fitted = True

    def predict_proba(self, test_x):
        self.probed.append(np.asarray(test_x))
        return SurrogatePrediction.objective(np.full((len(test_x), 1), 0.25))


class ComparisonWrapperStrategy(ScriptedStrategy):
    """A strategy that calls a wrapped comparison surrogate in a driven run."""

    def __init__(self, hook: Any) -> None:
        super().__init__()
        self.comparison = PostFitComparisonSurrogate(_ComparisonModel(), (hook,))

    def _propose(self, population, progress, limit):
        self.comparison.fit(WRAPPER_TRAIN_X, np.array([0, 1, 0]))
        self.prediction = self.comparison.predict_proba(WRAPPER_CANDIDATES)
        return super()._propose(population, progress, limit)


def test_a_wrapped_comparison_surrogate_runs_in_a_driven_run() -> None:
    seen: list[Any] = []
    node = ComparisonWrapperStrategy(lambda train_x, train_y, rng: seen.append(rng))
    runtime = scripted_runtime(node)
    with closing(runtime):
        assert runtime.step() is StepStatus.ADVANCED
        assert seen == [node.comparison.rng]
        assert node.comparison.inner.fitted is True
        assert node.comparison.inner.probed == [WRAPPER_CANDIDATES]
        np.testing.assert_array_equal(
            node.prediction.value, np.full((len(WRAPPER_CANDIDATES), 1), 0.25)
        )
        assert node.comparison.rng is not node.comparison.inner.rng
