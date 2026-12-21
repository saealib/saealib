"""Rebuilding a component for a constructor argument value."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from saealib import (
    GA,
    Controller,
    CrossoverBLXAlpha,
    DirectStrategy,
    MutationUniform,
    Optimizer,
    Problem,
    RandomInitializer,
    SequentialSelection,
    SetParameter,
    TruncationSelection,
    max_gen,
)
from saealib.component import Component
from saealib.component.parameters import runtime_parameters
from saealib.exceptions import ConfigurationError
from saealib.execution.driving import StepStatus


class _Sibling(Component):
    """A child component kept as another constructor argument."""

    def __init__(self, label: str = "sibling") -> None:
        self.label = label


@runtime_parameters("tag")
class _ScaledUniform(MutationUniform):
    """Uniform mutation with a plain constructor argument and a derived attribute."""

    def __init__(
        self,
        prob: float = 1.0,
        *,
        prob_var: float | None = None,
        scale: float = 1.0,
        offset: float = 0.0,
        tag: str = "initial",
        note: Any = "note",
        sibling: Component | None = None,
    ) -> None:
        if scale <= 0.0:
            raise ValueError("scale must be positive")
        super().__init__(prob, prob_var=prob_var)
        self.scale = scale
        self.offset = offset
        self.doubled = scale * 2.0
        self.combined = scale * 2.0 + offset
        self.tag = tag
        self.note = note
        self.sibling = sibling


def _problem() -> Problem:
    return Problem(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-4.0, -4.0],
        ub=[4.0, 4.0],
    )


def _optimizer() -> tuple[Optimizer, _Sibling, _ScaledUniform]:
    sibling = _Sibling("kept")
    mutation = _ScaledUniform(
        prob=0.6, prob_var=0.25, scale=1.5, tag="initial", sibling=sibling
    )
    algorithm = GA(
        crossover=CrossoverBLXAlpha(prob=0.8, alpha=0.4),
        mutation=mutation,
        parent_selection=SequentialSelection(),
        survivor_selection=TruncationSelection(),
    )
    optimizer = Optimizer(
        problem=_problem(),
        strategy=DirectStrategy(algorithm=algorithm),
        initializer=RandomInitializer(4, 2),
        termination=max_gen(4),
    )
    return optimizer, sibling, mutation


def _current(runtime: Any) -> tuple[_ScaledUniform, _Sibling, Any, Any]:
    strategy = runtime.optimizer.strategy
    algorithm = strategy.algorithm
    mutation = algorithm.mutation
    return mutation, mutation.sibling, strategy, algorithm


def test_pending_constructor_argument_rebuilds_the_owner(checked_runtime) -> None:
    optimizer, user_sibling, user_mutation = _optimizer()
    with checked_runtime(optimizer, seed=3) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        old_mutation, old_sibling, old_strategy, old_algorithm = _current(runtime)

        old_mutation.pending.scale = 3.0
        assert old_mutation.pending.scale == 3.0
        assert old_mutation.scale == 1.5
        assert old_mutation.doubled == 3.0
        assert user_mutation.scale == 1.5

        assert runtime.step() is StepStatus.ADVANCED
        mutation, sibling, strategy, algorithm = _current(runtime)
        assert mutation is not old_mutation
        assert mutation.scale == 3.0
        assert mutation.doubled == 6.0
        assert mutation.prob == pytest.approx(0.6)
        assert mutation.prob_var == pytest.approx(0.25)
        assert mutation.tag == "initial"
        assert mutation.sibling is old_sibling
        assert sibling is old_sibling
        assert old_mutation.scale == 1.5
        assert old_mutation.sibling is old_sibling
        assert user_sibling is not old_sibling
        assert user_mutation.scale == 1.5
        assert strategy is old_strategy
        assert algorithm is old_algorithm
        assert runtime.step() is StepStatus.ADVANCED


@pytest.mark.parametrize("path", ("request", "controller"))
def test_set_parameter_constructor_argument_rebuilds_the_same_owner(
    checked_runtime, path: str
) -> None:
    optimizer, _, _ = _optimizer()
    with checked_runtime(optimizer, seed=5) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        old_mutation, old_sibling, old_strategy, old_algorithm = _current(runtime)
        if path == "request":
            runtime.request(SetParameter("strategy.algorithm.mutation", "scale", 2.5))
            assert runtime.step() is StepStatus.ADVANCED
        else:

            class _Changer(Controller):
                def __init__(self) -> None:
                    self.done = False

                def decide(self, state: Any) -> list[Any]:
                    if self.done or state.step == 0:
                        return []
                    self.done = True
                    return [SetParameter("strategy.algorithm.mutation", "scale", 2.5)]

            runtime.add_controller(_Changer())
            assert runtime.step() is StepStatus.ADVANCED
            assert runtime.step() is StepStatus.ADVANCED

        mutation, sibling, strategy, algorithm = _current(runtime)
        assert mutation is not old_mutation
        assert mutation.scale == 2.5
        assert mutation.doubled == 5.0
        assert mutation.prob == pytest.approx(0.6)
        assert mutation.prob_var == pytest.approx(0.25)
        assert mutation.sibling is old_sibling
        assert sibling is old_sibling
        assert strategy is old_strategy
        assert algorithm is old_algorithm
        assert old_mutation.scale == 1.5
        assert runtime.step() is StepStatus.ADVANCED


def test_declared_updates_and_child_placement_keep_the_current_paths(
    checked_runtime,
) -> None:
    optimizer, _, _ = _optimizer()
    with checked_runtime(optimizer, seed=7) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        mutation, sibling, _, _ = _current(runtime)
        mutation.pending.tag = "updated"
        assert runtime.step() is StepStatus.ADVANCED
        same_mutation, same_sibling, _, _ = _current(runtime)
        assert same_mutation is mutation
        assert same_mutation.tag == "updated"
        assert same_sibling is sibling

        replacement = _Sibling("replacement")
        same_mutation.pending.sibling = replacement
        assert runtime.step() is StepStatus.ADVANCED
        next_mutation, next_sibling, _, _ = _current(runtime)
        assert next_mutation is mutation
        assert next_sibling is replacement
        assert mutation.sibling is replacement
        assert runtime.step() is StepStatus.ADVANCED


def test_pending_changes_to_two_constructor_arguments_both_apply(
    checked_runtime,
) -> None:
    optimizer, _, _ = _optimizer()
    with checked_runtime(optimizer, seed=13) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        mutation, sibling, _, _ = _current(runtime)
        mutation.pending.scale = 3.0
        mutation.pending.offset = 1.0
        assert mutation.pending.scale == 3.0
        assert mutation.pending.offset == 1.0
        assert runtime.step() is StepStatus.ADVANCED
        rebuilt, next_sibling, _, _ = _current(runtime)
        assert rebuilt is not mutation
        assert rebuilt.scale == 3.0
        assert rebuilt.offset == 1.0
        assert rebuilt.doubled == 6.0
        assert rebuilt.combined == 7.0
        assert rebuilt.sibling is sibling
        assert next_sibling is sibling


def test_pending_constructor_argument_can_be_cancelled(checked_runtime) -> None:
    optimizer, _, _ = _optimizer()
    with checked_runtime(optimizer, seed=11) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        mutation, sibling, _, _ = _current(runtime)
        mutation.pending.scale = 4.0
        assert mutation.pending.scale == 4.0
        del mutation.pending.scale
        assert mutation.pending.scale == 1.5
        assert runtime.step() is StepStatus.ADVANCED
        same_mutation, same_sibling, _, _ = _current(runtime)
        assert same_mutation is mutation
        assert same_sibling is sibling
        assert mutation.scale == 1.5


@pytest.mark.parametrize(
    ("cancelled", "expected_scale", "expected_offset"),
    [("scale", 1.5, 1.0), ("offset", 3.0, 0.0)],
)
def test_two_pending_constructor_arguments_cancel_independently(
    checked_runtime, cancelled: str, expected_scale: float, expected_offset: float
) -> None:
    optimizer, _, _ = _optimizer()
    with checked_runtime(optimizer, seed=15) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        mutation, sibling, _, _ = _current(runtime)
        mutation.pending.scale = 3.0
        mutation.pending.offset = 1.0
        delattr(mutation.pending, cancelled)
        assert mutation.pending.scale == expected_scale
        assert mutation.pending.offset == expected_offset
        assert runtime.step() is StepStatus.ADVANCED
        rebuilt, next_sibling, _, _ = _current(runtime)
        assert rebuilt is not mutation
        assert rebuilt.scale == expected_scale
        assert rebuilt.offset == expected_offset
        assert rebuilt.doubled == expected_scale * 2.0
        assert rebuilt.combined == expected_scale * 2.0 + expected_offset
        assert rebuilt.sibling is sibling
        assert next_sibling is sibling


def test_committed_child_replacement_survives_a_constructor_rebuild(
    checked_runtime,
) -> None:
    optimizer, _, _ = _optimizer()
    with checked_runtime(optimizer, seed=17) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        mutation, _, _, _ = _current(runtime)
        mutation.pending.tag = "changed"
        replacement = _Sibling("replacement")
        mutation.pending.sibling = replacement
        assert runtime.step() is StepStatus.ADVANCED
        committed, sibling, _, _ = _current(runtime)
        assert committed is mutation
        assert sibling is replacement

        mutation.pending.scale = 3.0
        assert runtime.step() is StepStatus.ADVANCED
        rebuilt, next_sibling, _, _ = _current(runtime)
        assert rebuilt is not mutation
        assert rebuilt.scale == 3.0
        assert rebuilt.tag == "changed"
        assert rebuilt.sibling is sibling
        assert next_sibling is sibling
        assert sibling.label == "replacement"


def test_pre_run_child_assignment_survives_a_constructor_rebuild(
    checked_runtime,
) -> None:
    optimizer, _, user_mutation = _optimizer()
    pre_replacement = _Sibling("assigned")
    user_mutation.sibling = pre_replacement
    with checked_runtime(optimizer, seed=19) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        mutation, sibling, _, _ = _current(runtime)
        assert sibling.label == "assigned"
        mutation.pending.scale = 2.0
        assert runtime.step() is StepStatus.ADVANCED
        rebuilt, next_sibling, _, _ = _current(runtime)
        assert rebuilt is not mutation
        assert rebuilt.scale == 2.0
        assert rebuilt.sibling is sibling
        assert next_sibling is sibling
        assert sibling.label == "assigned"


@pytest.mark.parametrize("path", ("pending", "request"))
@pytest.mark.parametrize("value", [None, ("a", 1), {"key": 2}])
def test_plain_none_and_containers_rebuild_for_both_inputs(
    checked_runtime, path: str, value: Any
) -> None:
    optimizer, _, _ = _optimizer()
    with checked_runtime(optimizer, seed=21) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        mutation, sibling, _, _ = _current(runtime)
        if path == "pending":
            mutation.pending.note = value
            assert mutation.pending.note == value
        else:
            runtime.request(SetParameter("strategy.algorithm.mutation", "note", value))
        assert runtime.step() is StepStatus.ADVANCED
        rebuilt, next_sibling, _, _ = _current(runtime)
        assert rebuilt is not mutation
        assert rebuilt.note == value
        assert rebuilt.sibling is sibling
        assert next_sibling is sibling


def test_refused_constructor_changes_leave_the_run_usable(checked_runtime) -> None:
    optimizer, _, _ = _optimizer()
    with checked_runtime(optimizer, seed=9) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        mutation, sibling, _, _ = _current(runtime)

        with pytest.raises(ConfigurationError) as unknown_pending:
            mutation.pending.unknown = 1
        assert unknown_pending.value.code == "component_placement_changed"
        with pytest.raises(ConfigurationError) as unknown_request:
            runtime.request(SetParameter("strategy.algorithm.mutation", "unknown", 1))
        assert unknown_request.value.code == "parameter_not_settable"
        with pytest.raises(ConfigurationError) as reserved_pending:
            mutation.pending.seed = 2
        assert reserved_pending.value.code == "reserved_attribute"
        with pytest.raises(ConfigurationError) as invalid_pending:
            mutation.pending.scale = -1.0
        assert invalid_pending.value.code == "parameter_change_refused"
        with pytest.raises(ConfigurationError) as invalid_request:
            runtime.request(SetParameter("strategy.algorithm.mutation", "scale", -1.0))
        assert invalid_request.value.code == "parameter_change_refused"

        assert mutation.scale == 1.5
        assert mutation.pending.scale == 1.5
        assert mutation.tag == "initial"
        assert mutation.sibling is sibling
        assert runtime.step() is StepStatus.ADVANCED
        assert _current(runtime)[0] is mutation
