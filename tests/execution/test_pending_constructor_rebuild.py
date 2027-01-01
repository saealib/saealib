"""Rebuilding a component for a constructor argument value."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.narrowing import require
from _support.run_copies import run_copy

from saealib import (
    Optimizer,
    Problem,
    ReplaceComponent,
    SetParameter,
    max_gen,
)
from saealib.algorithm import GA
from saealib.component import Component
from saealib.component.parameters import runtime_parameters
from saealib.controller import Controller
from saealib.crossover import BLXAlpha
from saealib.exceptions import ConfigurationError
from saealib.execution.step_status import StepStatus
from saealib.initializer import Random
from saealib.mutation import Uniform
from saealib.parent_selection import Sequential
from saealib.strategy import Direct
from saealib.survivor_selection import Truncation
from saealib.transition import (
    Transition,
    TransitionContext,
)


class _Sibling(Component):
    """A child component kept as another constructor argument."""

    def __init__(self, label: str = "sibling") -> None:
        self.label = label


@runtime_parameters("payload")
class _PayloadMutation(Uniform):
    """Mutation with a declared mutable runtime value."""

    def __init__(self, prob: float = 1.0, *, payload: Any = None) -> None:
        super().__init__(prob=prob)
        self.payload = payload


@runtime_parameters("tag")
class _ScaledUniform(Uniform):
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
        super().__init__(prob=prob, prob_var=prob_var)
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
        crossover=BLXAlpha(prob=0.8, alpha=0.4),
        mutation=mutation,
        parent_selection=Sequential(),
        survivor_selection=Truncation(),
    )
    optimizer = Optimizer(
        problem=_problem(),
        strategy=Direct(algorithm=algorithm),
        initializer=Random(4, 2),
        termination=max_gen(4),
    )
    return optimizer, sibling, mutation


class _Recorder(Transition):
    """Transition that records each context it receives."""

    def __init__(self) -> None:
        self.contexts: list[TransitionContext] = []

    def apply(self, tctx: TransitionContext) -> Any:
        self.contexts.append(tctx)
        yield from ()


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
        replacement = run_copy(runtime, replacement)
        assert next_sibling is replacement
        assert mutation.sibling is replacement
        assert runtime.step() is StepStatus.ADVANCED


def test_second_constructor_argument_write_in_one_step_is_refused(
    checked_runtime,
) -> None:
    optimizer, _, _ = _optimizer()
    with checked_runtime(optimizer, seed=13) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        mutation, sibling, _, _ = _current(runtime)
        mutation.pending.scale = 3.0
        with pytest.raises(ConfigurationError) as refused:
            mutation.pending.offset = 1.0
        assert refused.value.code == "parameter_change_refused"
        assert "strategy.algorithm.mutation" in str(refused.value)
        assert "offset" in str(refused.value)
        assert "staged replacement" in str(refused.value)
        assert mutation.pending.scale == 3.0
        assert mutation.pending.offset == 0.0
        assert runtime.step() is StepStatus.ADVANCED
        rebuilt, next_sibling, _, _ = _current(runtime)
        assert rebuilt is not mutation
        assert rebuilt.scale == 3.0
        assert rebuilt.offset == 0.0
        assert rebuilt.doubled == 6.0
        assert rebuilt.combined == 6.0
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


def test_cancelling_a_pending_constructor_argument_keeps_committed_values(
    checked_runtime,
) -> None:
    optimizer, _, _ = _optimizer()
    with checked_runtime(optimizer, seed=15) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        mutation, sibling, _, _ = _current(runtime)
        mutation.pending.scale = 3.0
        assert runtime.step() is StepStatus.ADVANCED
        committed = _current(runtime)[0]
        assert committed is not mutation
        assert committed.scale == 3.0
        committed.pending.offset = 1.0
        assert committed.pending.offset == 1.0
        del committed.pending.offset
        assert committed.pending.offset == 0.0
        assert runtime.step() is StepStatus.ADVANCED
        same, next_sibling, _, _ = _current(runtime)
        assert same is committed
        assert same.scale == 3.0
        assert same.offset == 0.0
        assert same.doubled == 6.0
        assert same.sibling is sibling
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
        replacement = run_copy(runtime, replacement)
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


def test_rebuild_preserves_pre_run_plain_assignments(checked_runtime) -> None:
    optimizer, _, user_mutation = _optimizer()
    user_mutation.tag = "edited"
    user_mutation.offset = 18.0
    with checked_runtime(optimizer, seed=23) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        mutation, sibling, _, _ = _current(runtime)
        assert mutation.tag == "edited"
        assert mutation.offset == 18.0
        mutation.pending.scale = 3.0
        assert runtime.step() is StepStatus.ADVANCED
        rebuilt, next_sibling, _, _ = _current(runtime)
        assert rebuilt is not mutation
        assert rebuilt.scale == 3.0
        assert rebuilt.offset == 18.0
        assert rebuilt.tag == "edited"
        assert rebuilt.doubled == 6.0
        assert rebuilt.combined == 24.0
        assert rebuilt.sibling is sibling
        assert next_sibling is sibling
        assert mutation.offset == 18.0
        assert mutation.scale == 1.5


@pytest.mark.parametrize("order", ("declared first", "rebuild first"))
def test_staged_declared_update_survives_a_constructor_rebuild(
    checked_runtime, order: str
) -> None:
    optimizer, _, _ = _optimizer()
    with checked_runtime(optimizer, seed=25) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        mutation, sibling, _, _ = _current(runtime)
        if order == "declared first":
            mutation.pending.tag = "edited"
            mutation.pending.scale = 3.0
        else:
            mutation.pending.scale = 3.0
            mutation.pending.tag = "edited"
        assert runtime.step() is StepStatus.ADVANCED
        rebuilt, next_sibling, _, _ = _current(runtime)
        assert rebuilt is not mutation
        assert rebuilt.scale == 3.0
        assert rebuilt.tag == "edited"
        assert rebuilt.offset == 0.0
        assert rebuilt.sibling is sibling
        assert next_sibling is sibling


@pytest.mark.parametrize("path", ("pending", "request"))
def test_constructor_write_after_staged_replacement_is_refused(
    checked_runtime, path: str
) -> None:
    optimizer, _, _ = _optimizer()
    with checked_runtime(optimizer, seed=27) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        mutation, sibling, _, _ = _current(runtime)
        transition = _Recorder()
        replacement = _ScaledUniform(
            prob=0.6,
            prob_var=0.25,
            scale=8.0,
            offset=10.0,
            tag="replacement",
            sibling=sibling,
        )
        runtime.request(
            ReplaceComponent(
                "strategy.algorithm.mutation", replacement, transition=transition
            )
        )
        with pytest.raises(ConfigurationError) as refused:
            if path == "pending":
                mutation.pending.scale = 2.0
            else:
                runtime.request(
                    SetParameter("strategy.algorithm.mutation", "scale", 2.0)
                )
        assert refused.value.code == "parameter_change_refused"
        assert "strategy.algorithm.mutation" in str(refused.value)
        assert "staged replacement" in str(refused.value)
        assert mutation.scale == 1.5
        assert mutation.pending.scale == 1.5
        assert runtime.step() is StepStatus.ADVANCED
        applied = _current(runtime)[0]
        replacement = run_copy(runtime, replacement, changed=("sibling",))
        assert applied is replacement
        assert applied.scale == 8.0
        assert applied.offset == 10.0
        assert len(transition.contexts) == 1
        assert str(transition.contexts[0].position) == "strategy.algorithm.mutation"


@pytest.mark.parametrize("path", ("pending", "request"))
def test_constructor_write_after_staged_child_replacement_is_refused(
    checked_runtime, path: str
) -> None:
    optimizer, _, _ = _optimizer()
    with checked_runtime(optimizer, seed=29) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        mutation, sibling, _, _ = _current(runtime)
        replacement = _Sibling("new")
        mutation.pending.sibling = replacement
        with pytest.raises(ConfigurationError) as refused:
            if path == "pending":
                mutation.pending.scale = 3.0
            else:
                runtime.request(
                    SetParameter("strategy.algorithm.mutation", "scale", 3.0)
                )
        assert refused.value.code == "parameter_change_refused"
        assert "strategy.algorithm.mutation" in str(refused.value)
        assert "strategy.algorithm.mutation.sibling" in str(refused.value)
        assert mutation.pending.sibling.label == "new"
        assert mutation.pending.scale == 1.5
        assert runtime.step() is StepStatus.ADVANCED
        same, next_sibling, _, _ = _current(runtime)
        assert same is mutation
        assert same.scale == 1.5
        assert next_sibling is run_copy(runtime, replacement)
        assert sibling.label == "kept"


def test_parent_rebuild_then_child_placement_applies_in_order(
    checked_runtime,
) -> None:
    optimizer, _, _ = _optimizer()
    with checked_runtime(optimizer, seed=31) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        mutation, sibling, _, _ = _current(runtime)
        mutation.pending.scale = 3.0
        replacement = _Sibling("new")
        mutation.pending.sibling = replacement
        assert runtime.step() is StepStatus.ADVANCED
        rebuilt, next_sibling, _, _ = _current(runtime)
        assert rebuilt is not mutation
        assert rebuilt.scale == 3.0
        assert rebuilt.doubled == 6.0
        replacement = run_copy(runtime, replacement)
        assert rebuilt.sibling is replacement
        assert next_sibling is replacement
        assert sibling.label == "kept"


@pytest.mark.parametrize("path", ("pending", "request"))
def test_unmappable_constructor_record_is_refused(checked_runtime, path: str) -> None:
    class _AliasedMutation(Uniform):
        def __init__(self, child: Component, scale: float = 1.0) -> None:
            super().__init__(prob=1.0)
            self.sibling = child
            self.scale = scale

    optimizer, _, _ = _optimizer()
    require(optimizer.strategy).algorithm.mutation = _AliasedMutation(_Sibling("old"))
    with checked_runtime(optimizer, seed=33) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        mutation = _current(runtime)[0]
        replacement = _Sibling("new")
        mutation.pending.sibling = replacement
        assert runtime.step() is StepStatus.ADVANCED
        committed = _current(runtime)[0]
        replacement = run_copy(runtime, replacement)
        assert committed.sibling is replacement
        assert committed.scale == 1.0
        with pytest.raises(ConfigurationError) as refused:
            if path == "pending":
                committed.pending.scale = 3.0
            else:
                runtime.request(
                    SetParameter("strategy.algorithm.mutation", "scale", 3.0)
                )
        assert refused.value.code == "parameter_change_refused"
        message = str(refused.value)
        assert "strategy.algorithm.mutation" in message
        assert "'child'" in message
        assert "public configuration" in message
        assert committed.pending.scale == 1.0
        assert committed.sibling is replacement
        assert runtime.step() is StepStatus.ADVANCED
        same = _current(runtime)[0]
        assert same is committed
        assert same.scale == 1.0
        assert same.sibling is replacement


def test_pending_constructor_read_returns_an_independent_copy(
    checked_runtime,
) -> None:
    optimizer, _, _ = _optimizer()
    with checked_runtime(optimizer, seed=35) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        mutation, sibling, _, _ = _current(runtime)
        mutation.pending.note = {"items": [1]}
        first = mutation.pending.note
        assert first == {"items": [1]}
        first["items"].append(2)
        assert mutation.pending.note == {"items": [1]}
        assert runtime.step() is StepStatus.ADVANCED
        rebuilt, next_sibling, _, _ = _current(runtime)
        assert rebuilt is not mutation
        assert rebuilt.note == {"items": [1]}
        assert rebuilt.sibling is sibling
        assert next_sibling is sibling
        rebuilt.pending.scale = 3.0
        held = rebuilt.pending.note
        held["items"].append(3)
        assert rebuilt.pending.note == {"items": [1]}
        assert runtime.step() is StepStatus.ADVANCED
        final, _, _, _ = _current(runtime)
        assert final.scale == 3.0
        assert final.note == {"items": [1]}


def test_pending_declared_read_returns_an_independent_copy(
    checked_runtime,
) -> None:
    optimizer, _, _ = _optimizer()
    require(optimizer.strategy).algorithm.mutation = _PayloadMutation(
        0.6, payload={"x": [1]}
    )
    with checked_runtime(optimizer, seed=37) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        mutation = runtime.optimizer.strategy.algorithm.mutation
        mutation.pending.payload = {"x": [1]}
        first = mutation.pending.payload
        first["x"].append(2)
        assert mutation.pending.payload == {"x": [1]}
        assert runtime.step() is StepStatus.ADVANCED
        assert mutation.payload == {"x": [1]}


def _ancestor_replacement() -> tuple[GA, _ScaledUniform]:
    mutation = _ScaledUniform(
        prob=0.6,
        prob_var=0.25,
        scale=2.0,
        offset=13.0,
        tag="replacement",
        sibling=_Sibling("new"),
    )
    algorithm = GA(
        crossover=BLXAlpha(prob=0.8, alpha=0.4),
        mutation=mutation,
        parent_selection=Sequential(),
        survivor_selection=Truncation(),
    )
    return algorithm, mutation


@pytest.mark.parametrize("path", ("pending", "request"))
def test_constructor_write_after_staged_ancestor_replacement_is_refused(
    checked_runtime, path: str
) -> None:
    optimizer, _, _ = _optimizer()
    with checked_runtime(optimizer, seed=43) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        mutation, sibling, strategy, _ = _current(runtime)
        replacement, replacement_mutation = _ancestor_replacement()
        strategy.pending.algorithm = replacement
        with pytest.raises(ConfigurationError) as refused:
            if path == "pending":
                mutation.pending.scale = 4.0
            else:
                runtime.request(
                    SetParameter("strategy.algorithm.mutation", "scale", 4.0)
                )
        assert refused.value.code == "parameter_change_refused"
        message = str(refused.value)
        assert "strategy.algorithm.mutation" in message
        assert "strategy.algorithm" in message
        assert "staged replacement" in message
        assert mutation.pending.scale == 1.5
        assert runtime.step() is StepStatus.ADVANCED
        applied_mutation, applied_sibling, _, applied_algorithm = _current(runtime)
        assert applied_algorithm is run_copy(runtime, replacement)
        assert applied_mutation is applied_algorithm.mutation
        assert type(applied_mutation) is type(replacement_mutation)
        assert replacement.mutation is replacement_mutation
        assert applied_mutation is not replacement_mutation
        assert applied_mutation.scale == 2.0
        assert applied_mutation.offset == 13.0
        assert applied_mutation.tag == "replacement"
        assert applied_sibling.label == "new"
        assert sibling.label == "kept"


def test_constructor_write_after_ancestor_replacement_retaining_the_child_is_allowed(
    checked_runtime,
) -> None:
    optimizer, _, _ = _optimizer()
    with checked_runtime(optimizer, seed=45) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        mutation, sibling, _, algorithm = _current(runtime)
        replacement = Direct(algorithm=algorithm)
        runtime.request(ReplaceComponent("strategy", replacement))
        mutation.pending.scale = 4.0
        assert runtime.step() is StepStatus.ADVANCED
        applied_mutation, applied_sibling, applied_strategy, applied_algorithm = (
            _current(runtime)
        )
        assert type(applied_strategy) is Direct
        assert applied_strategy is not replacement
        assert applied_algorithm is algorithm
        assert applied_mutation is not mutation
        assert applied_mutation.scale == 4.0
        assert applied_mutation.offset == 0.0
        assert applied_mutation.tag == "initial"
        assert applied_sibling is sibling


def test_ancestor_replacement_after_constructor_rebuild_keeps_the_replacement(
    checked_runtime,
) -> None:
    optimizer, _, _ = _optimizer()
    with checked_runtime(optimizer, seed=47) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        mutation, _, strategy, _ = _current(runtime)
        replacement, replacement_mutation = _ancestor_replacement()
        mutation.pending.scale = 4.0
        strategy.pending.algorithm = replacement
        assert runtime.step() is StepStatus.ADVANCED
        applied_mutation, _, _, applied_algorithm = _current(runtime)
        assert applied_algorithm is run_copy(runtime, replacement)
        assert applied_mutation is applied_algorithm.mutation
        assert type(applied_mutation) is type(replacement_mutation)
        assert replacement.mutation is replacement_mutation
        assert applied_mutation is not replacement_mutation
        assert applied_mutation.scale == 2.0
        assert applied_mutation.offset == 13.0
        assert applied_mutation.tag == "replacement"


def test_constructor_write_after_sibling_replacement_is_allowed(
    checked_runtime,
) -> None:
    optimizer, _, _ = _optimizer()
    with checked_runtime(optimizer, seed=49) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        mutation, sibling, _, algorithm = _current(runtime)
        algorithm.pending.crossover = BLXAlpha(prob=0.7, alpha=0.45)
        mutation.pending.scale = 4.0
        assert runtime.step() is StepStatus.ADVANCED
        applied_mutation, applied_sibling, _, applied_algorithm = _current(runtime)
        assert applied_algorithm is algorithm
        assert applied_algorithm.crossover.alpha == pytest.approx(0.45)
        assert applied_mutation is not mutation
        assert applied_mutation.scale == 4.0
        assert applied_mutation.offset == 0.0
        assert applied_sibling is sibling


def test_explicit_child_replacement_after_staged_ancestor_is_allowed(
    checked_runtime,
) -> None:
    optimizer, _, _ = _optimizer()
    with checked_runtime(optimizer, seed=51) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        _, sibling, strategy, _ = _current(runtime)
        replacement_algorithm, _ = _ancestor_replacement()
        explicit_mutation = _ScaledUniform(
            prob=0.6,
            prob_var=0.25,
            scale=9.0,
            offset=20.0,
            tag="explicit",
            sibling=sibling,
        )
        strategy.pending.algorithm = replacement_algorithm
        runtime.request(
            ReplaceComponent("strategy.algorithm.mutation", explicit_mutation)
        )
        assert runtime.step() is StepStatus.ADVANCED
        applied_mutation, _, _, applied_algorithm = _current(runtime)
        replacement_algorithm = run_copy(
            runtime, replacement_algorithm, changed=("mutation",)
        )
        assert applied_algorithm is replacement_algorithm
        assert applied_mutation is run_copy(
            runtime, explicit_mutation, changed=("sibling",)
        )
        assert applied_mutation.scale == 9.0
        assert applied_mutation.offset == 20.0


@pytest.mark.parametrize("path", ("pending", "request"))
def test_constructor_write_refuses_to_drop_a_child_outside_constructor_arguments(
    checked_runtime, path: str
) -> None:
    class _OffspringOnlyStrategy(Direct):
        def __init__(self, n_offspring: int = 2) -> None:
            super().__init__(n_offspring)

    optimizer, _, _ = _optimizer()
    other, _, _ = _optimizer()
    assert other.strategy is not None
    algorithm = other.strategy.algorithm
    optimizer.strategy = _OffspringOnlyStrategy()
    optimizer.strategy.algorithm = algorithm
    with checked_runtime(optimizer, seed=53) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        strategy = runtime.optimizer.strategy
        applied_algorithm = strategy.algorithm
        assert applied_algorithm is not None
        with pytest.raises(ConfigurationError) as refused:
            if path == "pending":
                strategy.pending.n_offspring = 1
            else:
                runtime.request(SetParameter("strategy", "n_offspring", 1))
        assert refused.value.code == "parameter_change_refused"
        message = str(refused.value)
        assert "strategy.algorithm" in message
        assert "n_offspring" in message
        assert strategy.n_offspring == 2
        assert strategy.algorithm is applied_algorithm
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.optimizer.strategy is strategy
        assert strategy.algorithm is applied_algorithm
