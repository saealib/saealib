"""The run's own copy of a component handed in during a run."""

from __future__ import annotations

import gc
import threading
import weakref
from contextlib import closing
from copy import copy
from functools import cached_property
from typing import Any

import numpy as np
import pytest
from _support.component_fixtures import (
    ChildContainerComponent,
    NamedChildComponent,
    SeededComponent,
    SlotComponent,
)
from _support.driven_runtimes import commit_runtime
from _support.narrowing import root_strategy
from _support.problems import sphere_problem_bounded_by_five
from _support.run_copies import assert_unbound, run_copy
from _support.strategy_builders import (
    baseline_ga,
    generation_strategy,
    individual_strategy,
)
from _support.strategy_nodes import ScaledStrategy

from saealib import (
    DirectStrategy,
    MeanPrediction,
    MutationUniform,
    Optimizer,
    RandomInitializer,
    max_gen,
)
from saealib.callback import ConfigurationCommittedEvent
from saealib.comparator import NSGA2Comparator
from saealib.comparator.dominator import EpsilonDominator
from saealib.component.position import Position
from saealib.exceptions import ConfigurationError, ReplacementRejectedError
from saealib.execution.commit import ReplaceComponent, SetParameter
from saealib.execution.driving import StepStatus
from saealib.surrogate import RBFSurrogate
from saealib.surrogate.rbf_kernel import GaussianKernel


def _optimizer(strategy: Any = None) -> Optimizer:
    return Optimizer(
        sphere_problem_bounded_by_five(),
        strategy=(
            DirectStrategy(3, algorithm=baseline_ga()) if strategy is None else strategy
        ),
        initializer=RandomInitializer(6, 4),
        termination=max_gen(4),
    )


def _strategy(runtime: Any) -> Any:
    return runtime.optimizer.strategy


def _versions(runtime: Any) -> list[int]:
    seen: list[int] = []
    runtime.callbacks.register(
        ConfigurationCommittedEvent, lambda event: seen.append(event.version)
    )
    return seen


class _Repeating:
    """Ask for the same component at every consultation."""

    def __init__(self, position: str, component: Any) -> None:
        self.command = ReplaceComponent(position, component)

    def decide(self, observation: Any) -> list[Any]:
        del observation
        return [self.command]


class _Counter(SlotComponent):
    def __init__(self, limit: Any = 0) -> None:
        self.limit = limit
        self.uses = 0


def test_one_replacement_serves_two_runs_with_equal_results() -> None:
    replacement = individual_strategy(sphere_problem_bounded_by_five(), ratio=0.5)
    outcomes = []
    for _ in range(2):
        with _optimizer().create_runtime(seed=5) as runtime:
            runtime.step()
            runtime.request(ReplaceComponent("strategy", replacement))
            runtime.run()
            run_copy(runtime, replacement, changed=("direction",))
            result = runtime.result()
            outcomes.append(
                (
                    result.fe,
                    np.asarray(result.x).tolist(),
                    np.asarray(result.f).tolist(),
                )
            )
        assert_unbound(replacement)
        assert replacement.surrogate_manager.last_accuracy is None
    assert outcomes[0] == outcomes[1]


def test_one_replacement_serves_two_runs_that_are_open_together() -> None:
    algorithm = baseline_ga()
    with (
        _optimizer().create_runtime(seed=1) as first,
        _optimizer().create_runtime(seed=2) as second,
    ):
        for runtime in (first, second):
            runtime.step()
            runtime.request(ReplaceComponent("strategy.algorithm", algorithm))
            runtime.step()
        placed = [run_copy(runtime, algorithm) for runtime in (first, second)]
        assert placed[0] is not placed[1]
        for runtime in (first, second):
            runtime.run()
            assert runtime.result().gen == 4


def test_asking_for_the_placed_component_at_every_step_changes_nothing() -> None:
    algorithm = baseline_ga()
    with _optimizer().create_runtime(seed=3) as runtime:
        versions = _versions(runtime)
        runtime.add_controller(_Repeating("strategy.algorithm", algorithm))
        runtime.run()
        assert runtime.result().gen == 4
        assert versions == [1]
        assert _strategy(runtime).algorithm is run_copy(runtime, algorithm)


def test_a_component_nobody_can_ask_for_again_is_released() -> None:
    with closing(commit_runtime(first=ChildContainerComponent())) as runtime:
        placed = []
        for limit in range(3):
            runtime.request(ReplaceComponent("strategy.second", _Counter(limit)))
            runtime.step()
            placed.append(weakref.ref(root_strategy(runtime, ScaledStrategy).second))
        gc.collect()
        assert [reference() is None for reference in placed] == [True, True, False]


def test_a_component_put_back_keeps_the_state_of_its_first_use() -> None:
    first, second = _Counter(1), _Counter(2)
    with closing(commit_runtime(first=ChildContainerComponent())) as runtime:
        strategy = root_strategy(runtime, ScaledStrategy)
        runtime.request(ReplaceComponent("strategy.second", first))
        runtime.step()
        placed = strategy.second
        vars(placed)["uses"] = 7
        runtime.request(ReplaceComponent("strategy.second", second))
        runtime.step()
        assert strategy.second.limit == 2
        runtime.request(ReplaceComponent("strategy.second", first))
        runtime.step()
        assert strategy.second is placed
        assert (placed.uses, first.uses) == (7, 0)


def _refuse_edited(runtime: Any, place: str, *commands: Any) -> None:
    """Check that the edited part at ``place`` is named, and that the run goes on."""
    with pytest.raises(ReplacementRejectedError, match="was edited after") as error:
        _requesting(runtime, *commands)
    assert [str(item.path) for item in error.value.diagnostics] == [place]
    assert "SetParameter" in str(error.value) and "new object" in str(error.value)
    assert error.value.recoverable is True
    assert runtime.step() is StepStatus.ADVANCED


def test_an_edited_component_is_refused_until_the_edit_is_undone() -> None:
    component = _Counter(1)
    place = "strategy.second"
    with closing(
        commit_runtime(first=ChildContainerComponent(), on_rejection="stop")
    ) as runtime:
        strategy = root_strategy(runtime, ScaledStrategy)
        _requesting(runtime, ReplaceComponent(place, component))
        placed = strategy.second
        component.limit = 5
        _refuse_edited(runtime, place, ReplaceComponent(place, component))
        assert strategy.second is placed and placed.limit == 1
        component.limit = 1
        _requesting(runtime, ReplaceComponent(place, component))
        assert strategy.second is placed


@pytest.mark.parametrize("released", (False, True))
@pytest.mark.parametrize(
    "case", ("parent", "child alone", "child inside", "child first", "parent first")
)
def test_no_part_of_an_edited_tree_enters_the_run(case: str, released: bool) -> None:
    child = _Counter(2)
    parent = ChildContainerComponent(first=child)
    outer = ReplaceComponent("strategy.first", parent)
    inner = ReplaceComponent("strategy.second", child)
    commands, place = {
        "parent": ([outer], "strategy.first"),
        "child alone": ([inner], "strategy.second"),
        "child inside": ([outer], "strategy.first.first"),
        "child first": ([inner, outer], "strategy.second"),
        "parent first": ([outer, inner], "strategy.first.first"),
    }[case]
    with closing(
        commit_runtime(first=ChildContainerComponent(), on_rejection="stop")
    ) as runtime:
        strategy = root_strategy(runtime, ScaledStrategy)
        _requesting(runtime, outer)
        if released:
            other = ReplaceComponent("strategy.first", ChildContainerComponent())
            _requesting(runtime, other)
        before = (strategy.first, strategy.first.first, strategy.second)
        if case == "parent":
            parent.second = _Counter(7)
        else:
            child.limit = 8
        with pytest.raises(ReplacementRejectedError, match="was edited after") as error:
            _requesting(runtime, *commands)
        assert place in [str(item.path) for item in error.value.diagnostics]
        assert (strategy.first, strategy.first.first, strategy.second) == before
        assert runtime.step() is StepStatus.ADVANCED


@pytest.mark.parametrize("edit", ("add", "swap", "remove"))
def test_a_changed_child_outside_the_constructor_is_an_edit(edit: str) -> None:
    parent = NamedChildComponent("parent")
    if edit == "add":
        parent.child = None
    place = "strategy.second"
    with closing(commit_runtime(on_rejection="stop")) as runtime:
        _requesting(runtime, ReplaceComponent(place, parent))
        parent.child = None if edit == "remove" else NamedChildComponent("leaf-child")
        _refuse_edited(runtime, place, ReplaceComponent(place, parent))


def test_a_child_moves_to_another_parent_and_outlives_its_first_one() -> None:
    child = _Counter(1)
    first = ChildContainerComponent(first=child)
    released = weakref.ref(first)
    with closing(commit_runtime(first=ChildContainerComponent())) as runtime:
        strategy = root_strategy(runtime, ScaledStrategy)
        _requesting(runtime, ReplaceComponent("strategy.first", first))
        placed = strategy.first.first
        _requesting(runtime, ReplaceComponent("strategy.first", SlotComponent()))
        del first
        gc.collect()
        assert released() is None
        _requesting(
            runtime,
            ReplaceComponent("strategy.second", ChildContainerComponent(first=child)),
        )
        assert strategy.second.first is placed is run_copy(runtime, child)


def test_an_edited_child_makes_its_parent_be_refused() -> None:
    algorithm = baseline_ga()
    command = ReplaceComponent("strategy.algorithm", algorithm)
    with _optimizer().create_runtime(seed=3, on_rejection="stop") as runtime:
        versions = _versions(runtime)
        runtime.step()
        _requesting(runtime, command)
        algorithm.mutation.prob_var = 0.75
        _refuse_edited(runtime, "strategy.algorithm.mutation", command)
        assert _strategy(runtime).algorithm.mutation.prob_var == 0.5
        assert versions == [1]


class _Backed(SlotComponent):
    """Hold its argument behind a property, under the name with an underscore."""

    def __init__(self, limit: int = 0) -> None:
        self._limit = limit

    @property
    def limit(self) -> int:
        return self._limit


@pytest.mark.parametrize(
    ("component", "name", "value"),
    (
        (_Backed(1), "_limit", 5),
        (RBFSurrogate(GaussianKernel(), alpha=1e-6), "_alpha", 1e-2),
        (NSGA2Comparator(), "_dominator", EpsilonDominator(eps=0.5)),
    ),
    ids=("custom", "surrogate", "comparator"),
)
def test_an_argument_behind_a_property_is_compared(
    component: Any, name: str, value: Any
) -> None:
    command = ReplaceComponent("strategy.second", component)
    with closing(
        commit_runtime(first=ChildContainerComponent(), on_rejection="stop")
    ) as runtime:
        strategy = root_strategy(runtime, ScaledStrategy)
        _requesting(runtime, command)
        placed = strategy.second
        _requesting(runtime, command)
        assert strategy.second is placed
        setattr(component, name, value)
        with pytest.raises(ReplacementRejectedError, match="was edited after"):
            _requesting(runtime, command)
        assert strategy.second is placed


def test_a_parameter_set_in_the_run_does_not_reach_the_component_handed_in() -> None:
    component = SeededComponent(scale=2)
    with closing(commit_runtime(first=ChildContainerComponent())) as runtime:
        strategy = root_strategy(runtime, ScaledStrategy)
        runtime.request(ReplaceComponent("strategy.second", component))
        runtime.request(SetParameter("strategy.second", "scale", 9))
        runtime.step()
        assert (strategy.second.scale, component.scale) == (9, 2)
        runtime.request(ReplaceComponent("strategy.second", component))
        runtime.step()
        assert strategy.second.scale == 9


def test_a_refused_component_is_copied_from_its_corrected_state() -> None:
    algorithm = baseline_ga()
    mutation, algorithm.mutation = algorithm.mutation, MeanPrediction()
    with _optimizer().create_runtime(seed=3, on_rejection="stop") as runtime:
        runtime.step()
        runtime.request(ReplaceComponent("strategy.algorithm", algorithm))
        with pytest.raises(ReplacementRejectedError):
            runtime.step()
        algorithm.mutation = mutation
        runtime.request(ReplaceComponent("strategy.algorithm", algorithm))
        runtime.step()
        placed = run_copy(runtime, algorithm)
        assert _strategy(runtime).algorithm is placed
        assert isinstance(placed.mutation, MutationUniform)


def test_a_component_that_cannot_be_copied_is_refused_at_its_position() -> None:
    held = _Counter(threading.Lock())
    with closing(
        commit_runtime(first=ChildContainerComponent(), on_rejection="stop")
    ) as runtime:
        strategy = root_strategy(runtime, ScaledStrategy)
        runtime.step()
        before = strategy.second
        runtime.request(ReplaceComponent("strategy.second", held))
        with pytest.raises(ReplacementRejectedError, match="cannot be copied") as error:
            runtime.step()
        assert error.value.recoverable is True
        (diagnostic,) = error.value.diagnostics
        assert diagnostic.path == Position.parse("strategy.second")
        assert strategy.second is before
        assert runtime.step() is StepStatus.ADVANCED


def test_one_component_at_two_places_is_refused() -> None:
    shared = NamedChildComponent("shared")
    with closing(
        commit_runtime(first=ChildContainerComponent(), on_rejection="stop")
    ) as runtime:
        runtime.step()
        runtime.request(ReplaceComponent("strategy.second", shared))
        runtime.request(ReplaceComponent("strategy.first.first", shared))
        with pytest.raises(ReplacementRejectedError) as error:
            runtime.step()
        assert error.value.recoverable is True
        assert len(error.value.commands) == 2


def test_a_component_of_another_open_run_is_refused() -> None:
    with (
        _optimizer().create_runtime(seed=1) as first,
        _optimizer().create_runtime(seed=2, on_rejection="stop") as second,
    ):
        first.step()
        second.step()
        bound = _strategy(first).algorithm
        second.request(ReplaceComponent("strategy.algorithm", bound))
        with pytest.raises(ReplacementRejectedError, match="another run") as error:
            second.step()
        assert error.value.recoverable is True
        first.run()
        second.run()
        assert first.result().gen == second.result().gen == 4


def test_the_problem_of_the_run_is_not_copied_with_a_replacement() -> None:
    problem = sphere_problem_bounded_by_five()
    holder = _Counter(problem)
    with closing(commit_runtime(first=ChildContainerComponent())) as runtime:
        runtime.request(ReplaceComponent("strategy.second", holder))
        runtime.step()
        assert root_strategy(runtime, ScaledStrategy).second.limit is problem


class _Tooled(SlotComponent):
    """Hold a component with a role in an attribute no class declares."""

    def __init__(self, tool: Any) -> None:
        self.tool = tool


class _LooselyTooled(_Tooled):
    _optional_children = ("tool",)


@pytest.mark.parametrize("value", (None, MeanPrediction(), SlotComponent()))
def test_an_undeclared_place_keeps_the_role_it_holds(value: Any) -> None:
    with closing(
        commit_runtime(first=_Tooled(baseline_ga().mutation), on_rejection="stop")
    ) as runtime:
        runtime.step()
        holder = root_strategy(runtime, ScaledStrategy).first
        before = holder.tool
        runtime.request(ReplaceComponent("strategy.first.tool", value))
        with pytest.raises(ReplacementRejectedError) as error:
            runtime.step()
        assert error.value.recoverable is True
        (diagnostic,) = error.value.diagnostics
        assert diagnostic.path == Position.parse("strategy.first.tool")
        assert "_Tooled.tool" in diagnostic.message
        assert holder.tool is before
        runtime.request(
            ReplaceComponent("strategy.first.tool", MutationUniform(prob_var=0.1))
        )
        runtime.step()
        assert holder.tool.prob_var == 0.1


def test_a_declared_optional_place_can_be_emptied() -> None:
    first = _LooselyTooled(baseline_ga().mutation)
    with closing(commit_runtime(first=first, on_rejection="stop")) as runtime:
        runtime.step()
        runtime.request(ReplaceComponent("strategy.first.tool", None))
        runtime.step()
        assert root_strategy(runtime, ScaledStrategy).first.tool is None


def test_the_duplicate_elimination_of_a_ga_can_be_removed() -> None:
    from saealib import DuplicateElimination

    algorithm = baseline_ga()
    algorithm.duplicate_elimination = DuplicateElimination()
    optimizer = _optimizer(DirectStrategy(3, algorithm=algorithm))
    with optimizer.create_runtime(seed=1, on_rejection="stop") as runtime:
        runtime.step()
        runtime.request(
            ReplaceComponent("strategy.algorithm.duplicate_elimination", None)
        )
        runtime.run()
        assert _strategy(runtime).algorithm.duplicate_elimination is None
        assert runtime.result().gen == 4


def test_a_change_gets_the_checks_of_a_creation() -> None:
    wrong = baseline_ga()
    wrong.parent_selection = MeanPrediction()
    with pytest.raises(ConfigurationError) as at_creation:
        _optimizer(DirectStrategy(3, algorithm=wrong)).create_runtime(seed=1)
    with _optimizer().create_runtime(seed=1, on_rejection="stop") as runtime:
        runtime.step()
        runtime.request(ReplaceComponent("strategy.algorithm", wrong))
        with pytest.raises(ReplacementRejectedError) as during:
            runtime.step()
    assert during.value.diagnostics == at_creation.value.diagnostics


def test_scores_a_plan_needs_are_checked_with_the_new_parameters() -> None:
    from saealib import RatioEvaluation

    problem = sphere_problem_bounded_by_five()
    strategy = generation_strategy(
        problem, gen_ctrl=0, evaluation_planner=RatioEvaluation(0.5)
    )
    with _optimizer(strategy).create_runtime(seed=1, on_rejection="stop") as runtime:
        runtime.step()
        runtime.request(ReplaceComponent("strategy.surrogate_manager", None))
        with pytest.raises(ReplacementRejectedError) as error:
            runtime.step()
        assert [item.code for item in error.value.diagnostics] == [
            "missing_surrogate_manager"
        ]
        assert _strategy(runtime).surrogate_manager is not None
        runtime.run()
    plain = generation_strategy(problem, gen_ctrl=2)
    with _optimizer(plain).create_runtime(seed=1, on_rejection="stop") as runtime:
        runtime.step()
        runtime.request(ReplaceComponent("strategy.surrogate_manager", None))
        runtime.request(SetParameter("strategy", "gen_ctrl", 0))
        runtime.step()
        assert _strategy(runtime).surrogate_manager is None
        runtime.run()
        assert runtime.result().gen == 4


def _requesting(runtime: Any, *commands: Any) -> None:
    for command in commands:
        runtime.request(command)
    runtime.step()


def test_a_child_of_a_placed_component_is_kept_when_it_is_asked_for() -> None:
    outcomes = []
    for asks in (True, False):
        algorithm = baseline_ga()
        with _optimizer().create_runtime(seed=4) as runtime:
            versions = _versions(runtime)
            runtime.step()
            _requesting(runtime, ReplaceComponent("strategy.algorithm", algorithm))
            placed = _strategy(runtime).algorithm.mutation
            assert run_copy(runtime, algorithm.mutation) is placed
            if asks:
                runtime.request(
                    ReplaceComponent("strategy.algorithm.mutation", algorithm.mutation)
                )
            runtime.run()
            assert _strategy(runtime).algorithm.mutation is placed
            assert versions == [1]
            archive = runtime.optimizer.observation.archive
            outcomes.append(archive.get_array("x").tolist())
    assert outcomes[0] == outcomes[1]


@pytest.mark.parametrize("order", ("later", "together", "parent put back"))
def test_a_child_and_its_parent_cannot_take_two_places(order: str) -> None:
    child = SeededComponent(scale=2)
    parent = ChildContainerComponent(first=child)
    outer = ReplaceComponent("strategy.first", parent)
    inner = ReplaceComponent("strategy.second", child)
    with closing(
        commit_runtime(first=ChildContainerComponent(), on_rejection="stop")
    ) as runtime:
        if order != "together":
            _requesting(runtime, outer)
        if order == "parent put back":
            other = ReplaceComponent("strategy.first", ChildContainerComponent())
            _requesting(runtime, other)
        with pytest.raises(ReplacementRejectedError, match="already placed") as error:
            _requesting(runtime, *([inner] if order == "later" else [outer, inner]))
        assert error.value.recoverable is True
        assert runtime.step() is StepStatus.ADVANCED


def test_a_child_put_back_keeps_the_state_of_its_first_use() -> None:
    child = _Counter(1)
    parent = ChildContainerComponent(first=child)
    place = "strategy.first.first"
    with closing(commit_runtime(first=ChildContainerComponent())) as runtime:
        strategy = root_strategy(runtime, ScaledStrategy)
        _requesting(runtime, ReplaceComponent("strategy.first", parent))
        placed = strategy.first.first
        vars(placed)["uses"] = 7
        _requesting(runtime, ReplaceComponent(place, SlotComponent()))
        _requesting(runtime, ReplaceComponent(place, child))
        assert strategy.first.first is placed
        _requesting(
            runtime,
            ReplaceComponent("strategy.first", ChildContainerComponent(first=child)),
        )
        assert strategy.first.first is placed
        assert (placed.uses, child.uses) == (7, 0)


def test_a_component_the_run_removed_is_the_one_put_back() -> None:
    with closing(commit_runtime(first=ChildContainerComponent())) as runtime:
        strategy = root_strategy(runtime, ScaledStrategy)
        runtime.step()
        for _ in range(2):
            removed = strategy.first
            _requesting(
                runtime, ReplaceComponent("strategy.first", ChildContainerComponent())
            )
            _requesting(runtime, ReplaceComponent("strategy.first", removed))
            assert strategy.first is removed


def test_a_new_parent_takes_the_running_child_changed_just_before() -> None:
    inner = ChildContainerComponent(first=SeededComponent(scale=2))
    with closing(
        commit_runtime(
            first=ChildContainerComponent(first=ChildContainerComponent()),
            on_rejection="stop",
        )
    ) as runtime:
        strategy = root_strategy(runtime, ScaledStrategy)
        runtime.step()
        running = strategy.first.first
        parents = [ChildContainerComponent(first=running) for _ in range(2)]
        _requesting(
            runtime,
            ReplaceComponent("strategy.first.first.first", inner.first),
            *(ReplaceComponent("strategy.first", parent) for parent in parents),
        )
        assert strategy.first is not parents[1]
        assert strategy.first.first is running
        assert running.first is run_copy(runtime, inner.first)


class _NotCopied(SlotComponent):
    def __deepcopy__(self, memo: Any) -> Any:
        return self


class _EnteredItself(SlotComponent):
    def __deepcopy__(self, memo: Any) -> Any:
        memo[id(self)] = self
        return self


class _TurnedIntoText(SlotComponent):
    def __deepcopy__(self, memo: Any) -> Any:
        return "a text"


@pytest.mark.parametrize("nested", (False, True), ids=("itself", "in a parent"))
@pytest.mark.parametrize("cls", (_NotCopied, _EnteredItself, _TurnedIntoText))
def test_a_copy_that_is_not_an_own_component_is_refused(cls: Any, nested: bool) -> None:
    component = cls()
    value = ChildContainerComponent(first=component) if nested else component
    with closing(
        commit_runtime(first=ChildContainerComponent(), on_rejection="stop")
    ) as runtime:
        strategy = root_strategy(runtime, ScaledStrategy)
        runtime.step()
        before = strategy.second
        with pytest.raises(ReplacementRejectedError, match="cannot be copied") as error:
            _requesting(runtime, ReplaceComponent("strategy.second", value))
        (diagnostic,) = error.value.diagnostics
        place = "strategy.second.first" if nested else "strategy.second"
        assert diagnostic.path == Position.parse(place)
        assert error.value.recoverable is True
        assert strategy.second is before
        assert_unbound(component)
        assert runtime.step() is StepStatus.ADVANCED


class _Shallow(SlotComponent):
    """Return a new component that holds the child of the one copied."""

    def __init__(self, child: Any) -> None:
        self.child = child

    def __deepcopy__(self, memo: Any) -> Any:
        return type(self)(self.child)


def test_a_copy_that_shares_a_part_copied_before_is_refused() -> None:
    child = _Counter(1)
    with closing(commit_runtime(on_rejection="stop")) as runtime:
        for value in (child, SlotComponent()):
            _requesting(runtime, ReplaceComponent("strategy.second", value))
        with pytest.raises(ReplacementRejectedError, match="cannot be copied") as error:
            _requesting(runtime, ReplaceComponent("strategy.first", _Shallow(child)))
        (diagnostic,) = error.value.diagnostics
        assert diagnostic.path == Position.parse("strategy.first.child")
        assert error.value.recoverable is True
        assert_unbound(child)
        assert runtime.step() is StepStatus.ADVANCED


class _CopiesItsChild(SlotComponent):
    """Build the copy without the memo, as a hand-written method may do."""

    def __init__(self, child: Any = None) -> None:
        self.child = _Counter(3) if child is None else child

    def __deepcopy__(self, memo: Any) -> Any:
        return type(self)(_Counter(self.child.limit))


def test_a_copy_made_without_the_memo_is_found_again() -> None:
    component = _CopiesItsChild()
    with closing(commit_runtime(first=ChildContainerComponent())) as runtime:
        strategy = root_strategy(runtime, ScaledStrategy)
        versions = _versions(runtime)
        for _ in range(2):
            _requesting(runtime, ReplaceComponent("strategy.second", component))
        _requesting(runtime, ReplaceComponent("strategy.second.child", component.child))
        assert versions == [1]
        assert strategy.second.child is run_copy(runtime, component.child)


class _Slotted(SlotComponent):
    __slots__ = ("limit",)

    def __init__(self, limit: int = 1) -> None:
        self.limit = limit


class _Marker:
    """A copyable marker whose copies keep their identity."""

    def __deepcopy__(self, memo: Any) -> Any:
        return self


class _Shared(_Counter):
    """Hold an object that every copy shares."""

    def __deepcopy__(self, memo: Any) -> Any:
        return type(self)(self.limit)


@pytest.mark.parametrize("held", ("slot", "object", "object in a list"))
def test_an_edit_outside_the_instance_dictionary_is_noticed(held: str) -> None:
    def value(number: int) -> Any:
        if held == "slot":
            return number
        return [_Marker()] if held == "object in a list" else print

    component = _Slotted(1) if held == "slot" else _Shared(value(1))
    command = ReplaceComponent("strategy.second", component)
    with closing(
        commit_runtime(first=ChildContainerComponent(), on_rejection="stop")
    ) as runtime:
        for _ in range(2):
            _requesting(runtime, command)
        component.limit = 5 if held == "slot" else [_Marker()]
        _refuse_edited(runtime, "strategy.second", command)


class _Cached(SlotComponent):
    """Compute the public form of an argument on first use."""

    def __init__(self, weights: Any = (1.0, 2.0)) -> None:
        self._weights = weights

    @cached_property
    def weights(self) -> Any:
        return np.asarray(self._weights)


def test_reading_a_cached_argument_is_no_edit() -> None:
    component = _Cached()
    command = ReplaceComponent("strategy.second", component)
    with closing(commit_runtime(on_rejection="stop")) as runtime:
        _requesting(runtime, command)
        placed = root_strategy(runtime, ScaledStrategy).second
        assert component.weights.tolist() == [1.0, 2.0]
        _requesting(runtime, command)
        assert root_strategy(runtime, ScaledStrategy).second is placed
        weights, component._weights = component._weights, (3.0, 2.0)
        _refuse_edited(runtime, "strategy.second", command)
        component._weights = weights
        _requesting(runtime, command)
        del component._weights
        _refuse_edited(runtime, "strategy.second", command)


def _object_array(case: str) -> Any:
    if case == "fields":
        array = np.zeros(2, dtype=[("name", object), ("rate", float)])
        array["name"] = ["a", "b"]
        return array
    array = np.empty(2, dtype=object)
    array[:] = ["a", _Marker()]
    if case == "inside itself":
        array[1] = [array]
    return array


@pytest.mark.parametrize("case", ("elements", "fields", "inside itself"))
def test_an_edit_inside_an_object_array_is_noticed(case: str) -> None:
    array = _object_array(case)
    command = ReplaceComponent("strategy.second", _Shared([array]))
    with closing(commit_runtime(on_rejection="stop")) as runtime:
        for _ in range(2):
            _requesting(runtime, command)
        edits: list[tuple[Any, Any]] = [(0, array[1])]
        if case == "fields":
            edits = [("name", ["a", "c"]), ("rate", [0.0, 1.0])]
        for key, value in edits:
            before = copy(array[key])
            array[key] = value
            _refuse_edited(runtime, "strategy.second", command)
            array[key] = before
            _requesting(runtime, command)
        array.shape = (2, 1)
        _refuse_edited(runtime, "strategy.second", command)


class _NeedsTool(_Tooled):
    _required_children = ("tool",)


@pytest.mark.parametrize("holder", (_Tooled, _NeedsTool))
@pytest.mark.parametrize("value", (None, [], {}, [MeanPrediction()]))
def test_an_undeclared_place_is_not_emptied(holder: Any, value: Any) -> None:
    with closing(
        commit_runtime(first=holder(baseline_ga().mutation), on_rejection="stop")
    ) as runtime:
        runtime.step()
        with pytest.raises(ReplacementRejectedError) as error:
            _requesting(runtime, ReplaceComponent("strategy.first.tool", value))
        assert f"{holder.__name__}.tool" in str(error.value)
        assert runtime.step() is StepStatus.ADVANCED


def test_an_undeclared_place_takes_a_container_with_the_role_it_holds() -> None:
    tools = [MutationUniform(prob_var=0.1), MutationUniform(prob_var=0.2)]
    with closing(commit_runtime(first=_Tooled(baseline_ga().mutation))) as runtime:
        runtime.step()
        _requesting(runtime, ReplaceComponent("strategy.first.tool", tools))
        held = root_strategy(runtime, ScaledStrategy).first.tool
        assert held == [run_copy(runtime, tool) for tool in tools]


def test_a_required_list_cannot_be_emptied_and_another_can() -> None:
    tools = [MutationUniform(prob_var=0.1)]
    for holder in (_Tooled, _NeedsTool):
        with closing(
            commit_runtime(first=holder(list(tools)), on_rejection="stop")
        ) as runtime:
            runtime.step()
            command = ReplaceComponent("strategy.first.tool", [])
            if holder is _Tooled:
                _requesting(runtime, command)
                assert root_strategy(runtime, ScaledStrategy).first.tool == []
            else:
                with pytest.raises(ReplacementRejectedError, match="cannot be empty"):
                    _requesting(runtime, command)
