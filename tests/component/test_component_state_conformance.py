"""State copying, serialization, and rebuild behavior of user components."""

from __future__ import annotations

import copy
import pickle
from typing import Any, cast

import numpy as np
import pytest
from _support.component_doubles import SingleObjectiveProblemStub
from _support.component_state_cases import (
    FAIL_NEXT_STATE_CALL,
    STATE_CALLS,
    BoundStateMutation,
    Child,
    ChildResetMutation,
    ContainerStateMutation,
    CustomCopyStateMutation,
    DataclassStateMutation,
    DefaultChildMutation,
    DefaultStateMutation,
    DynamicChildrenMutation,
    ExternalModelStateMutation,
    FailingStateMutation,
    NewArgumentMutation,
    ObjectDefaultMutation,
    PositionalOnlyMutation,
    PostConstructedAttributeMutation,
    RenamedArgumentMutation,
    SharedStateMutation,
    SlotsAliasMutation,
    SlotsStateMutation,
    StateCrossover,
    StateMutation,
    StateSurrogate,
    copy_round_trip,
    draw,
    post_constructed_mutation,
)
from _support.narrowing import require
from _support.problems import sphere_problem_bounded_by_five
from _support.values import recorded_problem

from saealib import Optimizer, ReplaceComponent, SetParameter, max_gen, standalone
from saealib.algorithm import GA
from saealib.crossover import SBX
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution.step_status import StepStatus
from saealib.initializer import Random
from saealib.parent_selection import Tournament
from saealib.population import Population
from saealib.strategy import Direct, OptimizationStrategy, Proposal
from saealib.surrogate.manager import Global, Local, Single
from saealib.survivor_selection import Truncation
from saealib.transition import Transition


@pytest.mark.parametrize(
    ("build", "documented"),
    [
        pytest.param(StateMutation, False, id="ordinary-values"),
        pytest.param(
            lambda: ContainerStateMutation(Child(7)),
            False,
            id="child-in-containers",
        ),
        pytest.param(SharedStateMutation, False, id="shared-value"),
        pytest.param(
            lambda: DynamicChildrenMutation([Child(3), Child(4)]),
            False,
            id="dynamic-children",
        ),
        pytest.param(lambda: BoundStateMutation(Child(11)), False, id="bound-methods"),
        pytest.param(SlotsStateMutation, False, id="slots"),
        pytest.param(SlotsAliasMutation, False, id="slot-and-set-alias"),
        pytest.param(DataclassStateMutation, False, id="dataclass"),
        pytest.param(CustomCopyStateMutation, False, id="custom-copy-and-pickle-state"),
        pytest.param(ExternalModelStateMutation, False, id="external-model"),
        pytest.param(DefaultStateMutation, False, id="constructor-defaults"),
        pytest.param(DefaultChildMutation, False, id="default-child"),
        pytest.param(post_constructed_mutation, False, id="post-construction-state"),
    ],
)
def test_deepcopy_and_pickle_keep_component_state(build: Any, documented: bool) -> None:
    component = build()
    assert draw(component)[0, 0] == component.shift + 1

    shallow, deep, loaded, _ = copy_round_trip(component, include_spec=False)
    for rebuilt in (shallow, deep, loaded):
        assert draw(rebuilt)[0, 0] == component.shift + 2, (
            f"unexpected result in documented={documented} cell"
        )

    if isinstance(component, SharedStateMutation):
        assert deep.left is deep.right
        assert loaded.left is loaded.right
    if isinstance(component, BoundStateMutation):
        assert shallow.method.__self__ is component.child
        assert deep.method.__self__ is deep.child
        assert loaded.method.__self__ is loaded.child
    if isinstance(component, SlotsStateMutation):
        np.testing.assert_array_equal(deep.slot_value, [3, 4])
        np.testing.assert_array_equal(loaded.slot_value, [3, 4])
    if isinstance(component, SlotsAliasMutation):
        assert deep.slot_value is next(iter(deep.values))
        assert loaded.slot_value is next(iter(loaded.values))
    if isinstance(component, ExternalModelStateMutation):
        for rebuilt in (deep, loaded):
            np.testing.assert_array_equal(rebuilt.model.predict([[1.0]]), [5.0])
    if isinstance(component, PostConstructedAttributeMutation):
        assert deep.extra == [13]
        assert loaded.extra == [13]


def test_dataclass_crossover_setting_changes_the_output() -> None:
    crossover = StateCrossover(prob=0.6)
    parents = np.array([[[1.0, 2.0], [3.0, 4.0]]])
    output = crossover.crossover_batch(parents)
    assert crossover.prob == 0.6
    np.testing.assert_array_equal(output, parents * 0.6)
    assert crossover.calls == 1

    shallow, deep, loaded, rebuilt = copy_round_trip(crossover)
    for copied in (shallow, deep, loaded):
        assert copied.prob == 0.6
        assert copied.calls == 1
    assert rebuilt is not None
    assert rebuilt.prob == 0.6
    assert rebuilt.calls == 0


def test_default_container_state_is_copied_for_each_component() -> None:
    first = DefaultStateMutation()
    second = DefaultStateMutation()
    first.values.append(9)
    assert first.values == [9]
    assert second.values == []


@pytest.mark.parametrize(
    ("build", "expected", "documented"),
    [
        pytest.param(StateMutation, 0.0, True, id="ordinary-values"),
        pytest.param(
            lambda: ContainerStateMutation(Child(7)),
            0.25,
            True,
            id="child-in-containers",
        ),
        pytest.param(SharedStateMutation, 0.5, True, id="shared-value"),
        pytest.param(
            lambda: BoundStateMutation(Child(11)),
            0.75,
            True,
            id="bound-methods",
        ),
        pytest.param(SlotsStateMutation, 1.0, True, id="slots"),
        pytest.param(SlotsAliasMutation, 1.125, True, id="slot-and-set-alias"),
        pytest.param(DataclassStateMutation, 1.25, True, id="dataclass"),
        pytest.param(
            lambda: RenamedArgumentMutation(1.75),
            1.75,
            True,
            id="argument-under-another-attribute",
        ),
        pytest.param(
            lambda: PositionalOnlyMutation(3.0),
            3.0,
            True,
            id="positional-only-argument",
        ),
        pytest.param(DefaultStateMutation, 2.25, True, id="enum-default"),
        pytest.param(DefaultChildMutation, 1.375, True, id="default-child"),
        pytest.param(
            CustomCopyStateMutation,
            1.5,
            True,
            id="custom-copy-and-pickle-state",
        ),
        pytest.param(
            post_constructed_mutation,
            2.375,
            True,
            id="post-construction-state",
        ),
    ],
)
def test_spec_rebuild_uses_constructor_values(
    build: Any, expected: float, documented: bool
) -> None:
    component = build()
    component.count = 4
    rebuilt = require(copy_round_trip(component)[3])
    assert rebuilt.shift == expected
    assert rebuilt.count == 0
    if isinstance(component, RenamedArgumentMutation):
        assert rebuilt.stored == expected
    if isinstance(component, DefaultStateMutation):
        assert rebuilt.marker.value == "default"
    if isinstance(component, DefaultChildMutation):
        assert rebuilt.child is not component.child
        assert rebuilt.child.calls == 0
    if isinstance(component, PostConstructedAttributeMutation):
        assert not hasattr(rebuilt, "extra")
    assert draw(rebuilt)[0, 0] == expected + 1, (
        f"unexpected result in documented={documented} cell"
    )


def test_new_only_constructor_argument_survives_spec_rebuild() -> None:
    component = NewArgumentMutation(3)
    rebuilt = require(copy_round_trip(component)[3])
    assert rebuilt.size == 3
    np.testing.assert_array_equal(
        rebuilt.mutate_batch(np.zeros((1, 1)), (-10.0, 10.0)), [[3.0]]
    )


def test_default_object_marker_is_refused_by_spec_build() -> None:
    component = ObjectDefaultMutation()
    with pytest.raises(ValidationError, match="opaque"):
        copy_round_trip(component)


def test_undeclared_change_rebuilds_the_mutation_and_changes_evaluated_rows(
    checked_runtime: Any,
) -> None:
    problem, recorder = recorded_problem(sphere_problem_bounded_by_five())
    optimizer = Optimizer(
        problem,
        strategy=Direct(
            algorithm=GA(
                SBX(prob=0.9, eta=15),
                StateMutation(),
                Tournament(2),
                Truncation(),
            )
        ),
        initializer=Random(4, 2),
        termination=max_gen(3),
    )
    with checked_runtime(optimizer, seed=7) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        old = runtime.optimizer.strategy.algorithm.mutation
        before = len(recorder.objective_calls)
        with pytest.warns(RuntimeWarning, match="rebuilt it and reset"):
            runtime.request(SetParameter("strategy.algorithm.mutation", "shift", 100.0))
        assert runtime.step() is StepStatus.ADVANCED
        current = runtime.optimizer.strategy.algorithm.mutation
        assert current is not old
        assert current.shift == 100.0
        assert current.count == 1
        rows = recorder.objective_calls[before:]
        assert rows
        assert all(np.allclose(call.x, 5.0) for call in rows)


def test_an_aliased_child_argument_refuses_an_undeclared_change(
    checked_runtime: Any,
) -> None:
    problem, _ = recorded_problem(sphere_problem_bounded_by_five())
    optimizer = Optimizer(
        problem,
        strategy=Direct(
            algorithm=GA(
                SBX(prob=0.9, eta=15),
                ChildResetMutation(Child(17)),
                Tournament(2),
                Truncation(),
            )
        ),
        initializer=Random(4, 2),
        termination=max_gen(4),
    )
    with checked_runtime(optimizer, seed=9) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        old = runtime.optimizer.strategy.algorithm.mutation
        assert old.child_state.calls == 1
        with pytest.raises(ConfigurationError, match="no readable public attribute"):
            runtime.request(SetParameter("strategy.algorithm.mutation", "shift", 10.0))
        assert runtime.step() is StepStatus.ADVANCED
        current = runtime.optimizer.strategy.algorithm.mutation
        assert current is old
        assert current.child_state.calls == 2
        assert current.child_state.value == 17


def test_failed_mutation_call_restores_state_for_retry() -> None:
    STATE_CALLS.clear()
    FAIL_NEXT_STATE_CALL[0] = True
    component = FailingStateMutation(shift=0.5)

    class MutationCallingStrategy(OptimizationStrategy):
        def __init__(self, mutation: FailingStateMutation) -> None:
            self.mutation = mutation

        def propose(
            self,
            population: Any,
            archive: Any,
            *,
            limit: int | None,
            comparator: Any = None,
        ) -> Proposal:
            del population, archive, limit, comparator
            self.mutation.mutate_batch(np.zeros((1, 1)), (-1_000.0, 1_000.0))
            return Proposal(candidates=cast(Population, object()))

        def apply_results(
            self,
            results: Any,
            population: Any,
            archive: Any,
            *,
            comparator: Any = None,
        ) -> Any:
            del results, archive, comparator
            return population

    strategy = MutationCallingStrategy(component)
    with standalone(
        strategy,
        problem=SingleObjectiveProblemStub(),
        rng=np.random.default_rng(3),
    ):
        with pytest.raises(RuntimeError, match="the mutation failed once"):
            strategy.propose(None, None, limit=None)
        assert component.count == 0
        strategy.propose(None, None, limit=None)
        assert component.count == 1
    assert STATE_CALLS == [1, 1]


def test_transition_carries_component_state_into_the_replacement(
    checked_runtime: Any,
) -> None:
    problem, _ = recorded_problem(sphere_problem_bounded_by_five())
    optimizer = Optimizer(
        problem,
        strategy=Direct(
            algorithm=GA(
                SBX(prob=0.9, eta=15),
                StateMutation(),
                Tournament(2),
                Truncation(),
            )
        ),
        initializer=Random(4, 2),
        termination=max_gen(4),
    )

    class CarryMutationState(Transition):
        def apply(self, tctx: Any) -> Any:
            tctx.incoming.count = tctx.outgoing.count
            yield from ()

    with checked_runtime(optimizer, seed=8) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        old = runtime.optimizer.strategy.algorithm.mutation
        assert old.count > 0
        replacement = StateMutation(shift=0.25)
        runtime.request(
            ReplaceComponent(
                "strategy.algorithm.mutation",
                replacement,
                transition=CarryMutationState(),
            )
        )
        assert runtime.step() is StepStatus.ADVANCED
        current = runtime.optimizer.strategy.algorithm.mutation
        assert current is not old
        assert current.count == old.count + 1
        assert replacement.count == 0
        assert replacement.shift == 0.25


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda model: Global(model, targets=["f"]), id="global"),
        pytest.param(
            lambda model: Local(model, targets=["f"], n_neighbors=2), id="local"
        ),
        pytest.param(lambda model: Single(model, targets=["f"]), id="single"),
    ],
)
def test_targeted_manager_copies_preserve_the_fitted_model_state(
    build: Any,
) -> None:
    manager = build(StateSurrogate(offset=0.25))
    manager.surrogate.fit(np.array([[0.0], [1.0]]), np.array([[2.0], [4.0]]))
    assert manager.surrogate.fitted_rows == 2

    deep = copy.deepcopy(manager)
    loaded = pickle.loads(pickle.dumps(manager))
    for rebuilt in (deep, loaded):
        assert rebuilt.surrogate.fitted_rows == 2
        prediction = rebuilt.surrogate.predict(np.array([[0.5]]))
        np.testing.assert_array_equal(prediction.value, [[3.25]])
