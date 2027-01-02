"""State copying, serialization, and rebuild behavior of user components."""

from __future__ import annotations

import copy
import pickle
from enum import Enum
from typing import Any, cast

import numpy as np
import pytest
from _support.component_doubles import SingleObjectiveProblemStub
from _support.component_state_cases import (
    CONFORMING_STATE_WAYS,
    FAIL_NEXT_STATE_CALL,
    MUTATION_TRACE,
    STATE_CALLS,
    STATE_WAYS,
    SURROGATE_PREDICTIONS,
    BoundStateMutation,
    Child,
    ChildResetMutation,
    CustomCopyStateMutation,
    DataclassStateMutation,
    DefaultChildMutation,
    DefaultStateMutation,
    ExternalModelStateMutation,
    FailingStateMutation,
    Marker,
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
    constructor_mutation,
    copy_round_trip,
    draw,
)
from _support.narrowing import require
from _support.problems import sphere_problem_bounded_by_five
from _support.strategy_builders import individual_strategy
from _support.values import recorded_problem

from saealib import Optimizer, ReplaceComponent, SetParameter, max_gen, standalone
from saealib.algorithm import GA
from saealib.crossover import SBX
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution.step_status import StepStatus
from saealib.initializer import Random
from saealib.parent_selection import Tournament
from saealib.population import Population
from saealib.registry import build as build_registry_spec
from saealib.registry import to_spec
from saealib.strategy import Direct, OptimizationStrategy, Proposal
from saealib.surrogate import RBF
from saealib.surrogate.fit_scope import PerCandidate, Shared
from saealib.surrogate.manager import Global, Local, Single
from saealib.surrogate.rbf_kernel import Gaussian
from saealib.surrogate.rows import AllRows, Nearest, PopulationRows
from saealib.surrogate.training_set import F, G
from saealib.survivor_selection import Truncation
from saealib.transition import Transition


@pytest.mark.parametrize(
    "way",
    [pytest.param(way, id=way.name) for way in STATE_WAYS],
)
def test_deepcopy_and_pickle_keep_component_state(way: Any) -> None:
    component = way.build()
    MUTATION_TRACE.clear()
    assert draw(component)[0, 0] == component.shift + 1

    shallow, deep, loaded, _ = copy_round_trip(component, include_spec=False)
    for rebuilt in (shallow, deep, loaded):
        assert draw(rebuilt)[0, 0] == component.shift + 2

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
        assert deep.slot_marker is next(iter(deep.values))
        assert loaded.slot_marker is next(iter(loaded.values))
    if isinstance(component, SlotsAliasMutation):
        assert deep.slot_value is next(iter(deep.values))
        assert loaded.slot_value is next(iter(loaded.values))
    if isinstance(component, ExternalModelStateMutation):
        for rebuilt in (deep, loaded):
            np.testing.assert_array_equal(rebuilt.model.predict([[1.0]]), [5.0])
    if isinstance(component, DefaultStateMutation):
        assert deep.child is not component.child
        assert deep.child.calls == component.child.calls
        assert loaded.child.calls == component.child.calls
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
    "way", [pytest.param(way, id=way.name) for way in STATE_WAYS[:-1]]
)
def test_spec_rebuild_uses_constructor_values(way: Any) -> None:
    component = way.build()
    component.count = 4
    rebuilt = require(copy_round_trip(component)[3])
    assert rebuilt.shift == way.initial_shift
    assert rebuilt.count == 0
    if isinstance(component, RenamedArgumentMutation):
        assert rebuilt.stored == way.initial_shift
    if isinstance(component, DefaultStateMutation):
        assert rebuilt.marker.value == "default"
        assert rebuilt.child is not component.child
        assert rebuilt.child.calls == 0
    if isinstance(component, DefaultChildMutation):
        assert rebuilt.child is not component.child
        assert rebuilt.child.calls == 0
    if isinstance(component, PostConstructedAttributeMutation):
        assert not hasattr(rebuilt, "extra")
    assert draw(rebuilt)[0, 0] == way.initial_shift + 1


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


@pytest.mark.parametrize(
    "build_manager",
    [
        pytest.param(lambda model: Global(model, targets=["f"]), id="global"),
        pytest.param(
            lambda model: Local(model, targets=["f"], n_neighbors=4), id="local"
        ),
        pytest.param(lambda model: Single(model, targets=["f"]), id="single"),
    ],
)
@pytest.mark.parametrize("inside_strategy", [False, True], ids=["alone", "individual"])
def test_targeted_manager_registry_spec_builds_before_fit(
    build_manager: Any, inside_strategy: bool
) -> None:
    manager = build_manager(RBF(Gaussian()))
    component = (
        individual_strategy(sphere_problem_bounded_by_five(), manager=manager)
        if inside_strategy
        else manager
    )
    rebuilt = build_registry_spec(to_spec(component))
    rebuilt_manager = rebuilt.surrogate_manager if inside_strategy else rebuilt
    assert type(rebuilt_manager) is type(manager)
    assert rebuilt_manager.targets == ["f"]


def test_real_training_values_and_selector_components_build_from_registry_specs() -> (
    None
):
    components = (
        F(),
        G(),
        AllRows(),
        Nearest(3),
        PopulationRows(),
        PerCandidate(),
        Shared(),
    )
    for component in components:
        rebuilt = build_registry_spec(to_spec(component))
        assert type(rebuilt) is type(component)


class CarrySurrogateState(Transition):
    def apply(self, tctx: Any) -> Any:
        tctx.incoming.mean = np.array(tctx.outgoing.mean, copy=True)
        tctx.incoming.fitted_rows = tctx.outgoing.fitted_rows
        yield from ()


@pytest.mark.parametrize(
    "build_manager",
    [
        pytest.param(lambda model: Global(model, targets=["f"]), id="global"),
        pytest.param(
            lambda model: Local(model, targets=["f"], n_neighbors=4), id="local"
        ),
        pytest.param(lambda model: Single(model, targets=["f"]), id="single"),
    ],
)
def test_targeted_manager_run_copy_parameter_change_and_replacement(
    checked_runtime: Any, build_manager: Any
) -> None:
    SURROGATE_PREDICTIONS.clear()
    problem = sphere_problem_bounded_by_five()
    manager = build_manager(StateSurrogate(offset=0.25))
    optimizer = Optimizer(
        problem,
        strategy=individual_strategy(problem, manager=manager, ratio=0.5),
        initializer=Random(8, 2),
        termination=max_gen(5),
    )
    with checked_runtime(optimizer, seed=3) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        current_manager = runtime.optimizer.strategy.surrogate_manager
        assert current_manager.surrogate.fitted_rows > 0
        assert SURROGATE_PREDICTIONS
        expected = current_manager.surrogate.mean + current_manager.surrogate.offset
        np.testing.assert_array_equal(
            SURROGATE_PREDICTIONS[-1],
            np.broadcast_to(expected, SURROGATE_PREDICTIONS[-1].shape),
        )

        for copied in (
            copy.deepcopy(current_manager),
            pickle.loads(pickle.dumps(current_manager)),
        ):
            assert copied.surrogate.fitted_rows == current_manager.surrogate.fitted_rows
            np.testing.assert_array_equal(
                copied.surrogate.predict(np.array([[0.5, 0.5]])).value,
                current_manager.surrogate.predict(np.array([[0.5, 0.5]])).value,
            )

        runtime.request(
            SetParameter("strategy.surrogate_manager.surrogate", "offset", 0.75)
        )
        assert runtime.step() is StepStatus.ADVANCED
        current_manager = runtime.optimizer.strategy.surrogate_manager
        assert current_manager.surrogate.offset == 0.75
        expected = current_manager.surrogate.mean + current_manager.surrogate.offset
        np.testing.assert_array_equal(
            SURROGATE_PREDICTIONS[-1],
            np.broadcast_to(expected, SURROGATE_PREDICTIONS[-1].shape),
        )

        replacement = StateSurrogate(offset=1.0)
        runtime.request(
            ReplaceComponent(
                "strategy.surrogate_manager.surrogate",
                replacement,
                transition=CarrySurrogateState(),
            )
        )
        assert runtime.step() is StepStatus.ADVANCED
        current_manager = runtime.optimizer.strategy.surrogate_manager
        assert current_manager.surrogate is not replacement
        assert replacement.fitted_rows == 0
        assert current_manager.surrogate.offset == 1.0
        expected = current_manager.surrogate.mean + current_manager.surrogate.offset
        np.testing.assert_array_equal(
            SURROGATE_PREDICTIONS[-1],
            np.broadcast_to(expected, SURROGATE_PREDICTIONS[-1].shape),
        )


def test_position_only_specs_build_with_explicit_and_default_arguments() -> None:
    for component, expected in (
        (PositionalOnlyMutation(3.0), 3.0),
        (PositionalOnlyMutation(), 2.0),
    ):
        rebuilt = require(copy_round_trip(component)[3])
        assert rebuilt.shift == expected
        assert draw(rebuilt)[0, 0] == expected + 1


@pytest.mark.parametrize(
    "component",
    [
        pytest.param(PositionalOnlyMutation(3.0), id="explicit-argument"),
        pytest.param(PositionalOnlyMutation(), id="default-argument"),
    ],
)
def test_registry_spec_build_currently_refuses_position_only_arguments(
    component: Any,
) -> None:
    with pytest.raises(ValidationError, match="positional-only arguments"):
        build_registry_spec(to_spec(component))


def test_importable_and_local_enum_defaults_have_distinct_spec_results() -> None:
    importable = require(copy_round_trip(DefaultStateMutation())[3])
    assert importable.marker is Marker.DEFAULT

    class LocalMarker(Enum):
        DEFAULT = "default"

    with pytest.raises(ValidationError, match="importable"):
        copy_round_trip(DefaultStateMutation(LocalMarker.DEFAULT))

    with pytest.raises(ValidationError, match="no attribute 'args'"):
        to_spec(DefaultStateMutation())


def test_converted_constructor_argument_cells_keep_the_measured_numbers() -> None:
    component = constructor_mutation()
    assert component.amount == 0.7
    shallow, deep, loaded, rebuilt = copy_round_trip(component)
    for copied in (shallow, deep, loaded, require(rebuilt)):
        assert copied.amount == 0.7
        assert copied.shift == 0.7
        assert draw(copied)[0, 0] == 1.7


@pytest.mark.parametrize(
    ("parameter", "value", "expected_shift", "expected_count", "refused"),
    [
        pytest.param("label", "changed", 1.25, 1, False, id="dataclass-field"),
        pytest.param("count", 9, 1.25, 1, True, id="non-field-attribute"),
    ],
)
def test_dataclass_set_parameter_distinguishes_field_and_other_attribute(
    checked_runtime: Any,
    parameter: str,
    value: Any,
    expected_shift: float,
    expected_count: int,
    refused: bool,
) -> None:
    MUTATION_TRACE.clear()
    problem, _ = recorded_problem(sphere_problem_bounded_by_five())
    optimizer = Optimizer(
        problem,
        strategy=Direct(
            algorithm=GA(
                SBX(prob=0.9, eta=15),
                DataclassStateMutation(),
                Tournament(2),
                Truncation(),
            )
        ),
        initializer=Random(4, 2),
        termination=max_gen(4),
    )
    with checked_runtime(optimizer, seed=12) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        before = len(MUTATION_TRACE)
        if refused:
            with pytest.raises(ConfigurationError, match="does not declare"):
                runtime.request(
                    SetParameter("strategy.algorithm.mutation", parameter, value)
                )
        else:
            runtime.request(
                SetParameter("strategy.algorithm.mutation", parameter, value)
            )
        assert runtime.step() is StepStatus.ADVANCED
        current = runtime.optimizer.strategy.algorithm.mutation
        assert current.shift == expected_shift
        assert current.count == expected_count
        assert len(MUTATION_TRACE) > before
        assert MUTATION_TRACE[before][1] == expected_shift


def _state_optimizer(way: Any) -> Optimizer:
    problem, _ = recorded_problem(sphere_problem_bounded_by_five())
    return Optimizer(
        problem,
        strategy=Direct(
            algorithm=GA(
                SBX(prob=0.9, eta=15),
                way.build(),
                Tournament(2),
                Truncation(),
            )
        ),
        initializer=Random(4, 2),
        termination=max_gen(5),
    )


def _run_state_operation(
    way: Any, checked_runtime: Any, operation: str
) -> tuple[list[Any], Any]:
    """Run a state operation through the same short checked optimizer run."""
    MUTATION_TRACE.clear()
    STATE_CALLS.clear()
    FAIL_NEXT_STATE_CALL[0] = False
    with checked_runtime(_state_optimizer(way), seed=17) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        if operation in {"replacement", "failure"}:
            assert runtime.step() is StepStatus.ADVANCED
        if operation == "parameter":
            if way.setting_changes_constructor:
                runtime.request(
                    SetParameter(
                        "strategy.algorithm.mutation",
                        way.setting_name,
                        way.setting_value,
                    )
                )
            else:
                with pytest.raises(ConfigurationError):
                    runtime.request(
                        SetParameter(
                            "strategy.algorithm.mutation",
                            way.setting_name,
                            way.setting_value,
                        )
                    )
            assert runtime.step() is StepStatus.ADVANCED
        elif operation == "replacement":
            old_count = MUTATION_TRACE[-1][0]
            replacement = way.build()
            runtime.request(
                ReplaceComponent(
                    "strategy.algorithm.mutation",
                    replacement,
                    transition=CarryMutationState(),
                )
            )
            assert runtime.step() is StepStatus.ADVANCED
            assert replacement.count == 0
            return MUTATION_TRACE.copy(), old_count
        elif operation == "failure":
            before_failure_count = MUTATION_TRACE[-1][0]
            FAIL_NEXT_STATE_CALL[0] = True
            with pytest.raises(RuntimeError, match="the mutation failed once"):
                runtime.step()
            failed_count = STATE_CALLS[-1]
            assert failed_count == before_failure_count + 1
            assert runtime.step() is StepStatus.ADVANCED
            return MUTATION_TRACE.copy(), (before_failure_count, failed_count)
        else:
            raise AssertionError(f"unknown operation: {operation}")
        return MUTATION_TRACE.copy(), runtime.optimizer.strategy.algorithm.mutation


class CarryMutationState(Transition):
    def apply(self, tctx: Any) -> Any:
        tctx.incoming.count = tctx.outgoing.count
        yield from ()


def _assert_mutation_effect(
    trace: Any, expected_shift: float, expected_count: int
) -> None:
    count, shift, candidates, result = trace
    assert count == expected_count
    assert shift == expected_shift
    np.testing.assert_array_equal(
        result, np.clip(candidates + expected_shift + expected_count, -5.0, 5.0)
    )


@pytest.mark.parametrize(
    "way", [pytest.param(way, id=way.name) for way in CONFORMING_STATE_WAYS]
)
def test_parameter_change_matrix_runs_the_expected_mutation(
    way: Any, checked_runtime: Any
) -> None:
    trace, current = _run_state_operation(way, checked_runtime, "parameter")
    _assert_mutation_effect(trace[-1], way.expected_shift, 1)
    if way.name == "dataclass":
        assert current.label == "changed"
    if way.name == "enum-default":
        assert current.marker is Marker.OTHER
    if way.name == "post-construction-attribute":
        assert not hasattr(current, "extra")


@pytest.mark.parametrize(
    "way", [pytest.param(way, id=way.name) for way in CONFORMING_STATE_WAYS]
)
def test_transition_replacement_matrix_carries_state_and_changes_output(
    way: Any, checked_runtime: Any
) -> None:
    trace, old_count = _run_state_operation(way, checked_runtime, "replacement")
    _assert_mutation_effect(trace[-1], way.initial_shift, old_count + 1)


@pytest.mark.parametrize(
    "way", [pytest.param(way, id=way.name) for way in CONFORMING_STATE_WAYS]
)
def test_failure_retry_matrix_restores_state_and_repeats_output(
    way: Any, checked_runtime: Any
) -> None:
    trace, counts = _run_state_operation(way, checked_runtime, "failure")
    before_failure_count, failed_count = counts
    assert failed_count == before_failure_count + 1
    _assert_mutation_effect(trace[-1], way.initial_shift, failed_count)


@pytest.mark.parametrize(
    "way",
    [
        pytest.param(way, id=way.name)
        for way in STATE_WAYS
        if way.name in {"child-in-containers", "renamed-argument", "converted-argument"}
    ],
)
def test_known_cell_transition_replacement_matrix_still_carries_state(
    way: Any, checked_runtime: Any
) -> None:
    trace, old_count = _run_state_operation(way, checked_runtime, "replacement")
    _assert_mutation_effect(trace[-1], way.initial_shift, old_count + 1)


@pytest.mark.parametrize(
    "way",
    [
        pytest.param(way, id=way.name)
        for way in STATE_WAYS
        if way.name in {"child-in-containers", "renamed-argument", "converted-argument"}
    ],
)
def test_known_cell_failure_retry_matrix_restores_state_and_repeats_output(
    way: Any, checked_runtime: Any
) -> None:
    trace, counts = _run_state_operation(way, checked_runtime, "failure")
    _, failed_count = counts
    _assert_mutation_effect(trace[-1], way.initial_shift, failed_count)


@pytest.mark.parametrize(
    ("way_name", "expected_shift"),
    [
        pytest.param(
            "converted-argument",
            0.006999999999999999,
            id="rebuild-reconverts-other-setting",
        ),
        pytest.param("renamed-argument", 1.75, id="alias-setting-is-refused"),
        pytest.param(
            "child-in-containers", 0.25, id="nested-child-argument-is-refused"
        ),
    ],
)
def test_known_setting_change_results_remain_separate_from_conforming_cells(
    way_name: str, expected_shift: float, checked_runtime: Any
) -> None:
    way = next(item for item in STATE_WAYS if item.name == way_name)
    trace, current = _run_state_operation(way, checked_runtime, "parameter")
    assert trace
    if way_name == "converted-argument":
        assert current.amount == expected_shift
        _assert_mutation_effect(trace[-1], expected_shift, 1)
    else:
        if way_name == "renamed-argument":
            assert current.stored == expected_shift
            assert current.shift == expected_shift
        else:
            assert current.values["child"][0].value == 7
        _assert_mutation_effect(trace[-1], expected_shift, 1)


def test_partial_custom_state_record_refuses_parameter_change(
    checked_runtime: Any,
) -> None:
    way = type(STATE_WAYS[0])(
        "partial-custom-copy-state",
        lambda: CustomCopyStateMutation(shift=1.5),
        "shift",
        9.0,
        1.5,
        1.5,
        False,
    )
    trace, current = _run_state_operation(way, checked_runtime, "parameter")
    assert current.shift == 1.5
    _assert_mutation_effect(trace[-1], 1.5, 1)
