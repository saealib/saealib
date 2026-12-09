"""Behaviour of the commit point that validates and applies parameter changes."""

from __future__ import annotations

import weakref
from dataclasses import FrozenInstanceError
from typing import Any

import numpy as np
import pytest

from saealib.callback import GenerationStartEvent
from saealib.component import Component, ParameterSpec, Role, RoleMethod, register_role
from saealib.component.bindings import MISSING as DELETED
from saealib.component.config import capture_configuration
from saealib.component.parameters import runtime_parameters, updates
from saealib.component.position import Position
from saealib.diagnostics import Diagnostic, Severity
from saealib.exceptions import (
    ConfigurationError,
    EvaluationFatalError,
    EvaluationProtocolError,
    ReplacementRejectedError,
    TrialRollbackError,
    ValidationError,
)
from saealib.execution.commit import (
    MISSING,
    RejectedParameterChange,
    SetParameter,
)
from saealib.execution.driver import _Runtime
from saealib.execution.driving import (
    OptimizationStrategy,
    Optimizer,
    Proposal,
    StepStatus,
)
from saealib.execution.evaluator import EvaluationUpdate, SerialEvaluator
from saealib.execution.ledger import EvaluationPlan
from saealib.population import Population
from saealib.problem import Problem

_UNKNOWN_CANDIDATE = 10_000

# ----------------------------------------------------------------- components


class CandidateSource(Component):
    """A component whose role method fills a population of candidate rows."""

    def fill(self, candidates: Population) -> None:
        raise NotImplementedError


register_role(
    CandidateSource,
    Role(
        name="candidate_source",
        methods=(
            RoleMethod(
                name="fill",
                parameters=(ParameterSpec("candidates"),),
                returns="nothing; the argument holds the new rows",
            ),
        ),
    ),
)


class Drawer(CandidateSource):
    """Fill the rows of a candidate population from the bound stream."""

    def fill(self, candidates: Population) -> None:
        genomes = self.problem.space.sample(len(candidates), self.rng)
        candidates.update_array("x", np.asarray(genomes.array, dtype=float))


@runtime_parameters("scale")
class Tuned(Component):
    """Hold a plain runtime parameter and a value derived from it."""

    def __init__(self, scale: float = 1.0) -> None:
        self.scale = scale
        self.derived = scale * 2.0


@runtime_parameters("gain")
class Handled(Component):
    """Keep a derived value consistent through a runtime parameter handler."""

    def __init__(self, level: int = 1, gain: float = 1.0) -> None:
        self.level = level
        self.gain = gain
        self.doubled = level * 2
        self.runs = 0

    @updates("level")
    def _level(self, level: int) -> None:
        self.runs += 1
        self.level = level
        self.doubled = level * 2


@runtime_parameters("value")
class Counter(Component):
    """Record every value its property setter accepts."""

    def __init__(self, value: int = 0) -> None:
        self._value = value
        self.log: list[int] = []

    @property
    def value(self) -> int:
        return self._value

    @value.setter
    def value(self, value: int) -> None:
        self._value = int(value)
        self.log.append(int(value))


class Breaks(Component):
    """Raise a prepared error from the handler of its runtime parameter."""

    def __init__(self, error: BaseException | None = None) -> None:
        self.level = 1
        self.error = error

    @updates("level")
    def _level(self, level: int) -> None:
        self.level = level
        if self.error is not None:
            raise self.error


@runtime_parameters("amount")
class Refuses(Component):
    """Refuse to be set back to the value it started from."""

    def __init__(self, amount: int = 2) -> None:
        self._amount = amount

    @property
    def amount(self) -> int:
        return self._amount

    @amount.setter
    def amount(self, value: int) -> None:
        if value == 2:
            raise ValueError("the setter refused the old value")
        self._amount = value


@runtime_parameters("amount")
class Resetter(Component):
    """Reset a collaborator when its own amount returns to the reset value."""

    def __init__(self, target: Component, reset: int = 1) -> None:
        self._amount = reset
        self.reset = reset
        self.target = target

    @property
    def amount(self) -> int:
        return self._amount

    @amount.setter
    def amount(self, value: int) -> None:
        self._amount = int(value)
        if value == self.reset:
            self.target.value = self.reset


class Relays(Component):
    """Publish its level to a collaborator from its handler."""

    def __init__(
        self, target: Component | None = None, error: BaseException | None = None
    ) -> None:
        self.level = 1
        self.target = target
        self.error = error

    @updates("level")
    def _level(self, level: int) -> None:
        self.level = level
        if self.target is not None:
            self.target.value = level
        if self.error is not None:
            raise self.error


@runtime_parameters("value")
class Closer(Component):
    """Close the run its holder names from its property setter."""

    def __init__(self, holder: list[Any] | None = None) -> None:
        self._value = 0
        self.holder = [] if holder is None else holder

    @property
    def value(self) -> int:
        return self._value

    @value.setter
    def value(self, value: int) -> None:
        if self.holder:
            self.holder[0].close()
        self._value = int(value)


@runtime_parameters("slot")
class Holds(Component):
    """Hold a component in the attribute its runtime parameter names."""

    def __init__(self, slot: Any = None) -> None:
        self.slot = slot


@runtime_parameters("value")
class Draws(Component):
    """Draw from the bound stream whenever its value is assigned."""

    def __init__(self) -> None:
        self._value = 1
        self.draws = 0

    @property
    def value(self) -> int:
        return self._value

    @value.setter
    def value(self, value: int) -> None:
        self.draws += 1
        self.last_draw = float(self.rng.random())
        self._value = int(value)


class DrawsOnHandler(Component):
    """Draw from the bound stream in its handler, then refuse the change."""

    def __init__(self, error: BaseException | None = None) -> None:
        self.value = 1
        self.error = error
        self.last_draw = 0.0

    @updates("value")
    def _value(self, value: int) -> None:
        self.last_draw = float(self.rng.random())
        self.value = value
        if self.error is not None:
            raise self.error


class Range(Component):
    """Change two names through one handler."""

    def __init__(self) -> None:
        self.lo = 1
        self.hi = 2
        self.applied: list[tuple[int, int]] = []

    @updates("lo", "hi")
    def _range(self, lo: int, hi: int) -> None:
        if lo >= hi:
            raise ConfigurationError("inverted range")
        self.applied.append((lo, hi))
        self.lo, self.hi = lo, hi


@runtime_parameters("value", "other", "weight", "count")
class Traced(Component):
    """Record every ``set_params`` call it receives."""

    def __init__(self) -> None:
        self.value = 1
        self.other = 2
        self.weight = 1.0
        self.count = np.float64(1.0)
        self.received: list[dict[str, Any]] = []

    def set_params(self, **changes: Any) -> None:
        self.received.append(dict(changes))
        super().set_params(**changes)


@runtime_parameters("value", "other")
class Custom(Component):
    """Refuse every ``set_params`` call from its own override."""

    def __init__(self) -> None:
        self.value = 1
        self.other = 2

    def set_params(self, **changes: Any) -> None:
        raise ConfigurationError("the custom set_params refused")


# ---------------------------------------------------------------------- setup


class Node(OptimizationStrategy):
    """Propose a small random population and record what the run did."""

    def __init__(
        self,
        first: Component | None = None,
        second: Component | None = None,
        *,
        size: int = 2,
        fail_on: list[int] | None = None,
    ) -> None:
        self.size = size
        self.generator = Drawer()
        self.first = Tuned() if first is None else first
        self.second = Tuned() if second is None else second
        self.fail_on = list(fail_on or ())
        self.calls = 0
        self.applied = 0
        self.samples: list[np.ndarray] = []

    def _propose(self, population: Population) -> Proposal:
        self.calls += 1
        if self.fail_on and self.calls == self.fail_on[0]:
            self.fail_on.pop(0)
            raise RuntimeError("the node refused")
        offspring = population.empty_like(capacity=self.size)
        for _ in range(self.size):
            offspring.append({})
        self.generator.fill(offspring)
        drawn = np.asarray(offspring.get_array("x")[: self.size], dtype=float)
        scaled = drawn * float(np.asarray(getattr(self.first, "scale", 1.0)))
        offspring.update_array("x", scaled)
        self.samples.append(scaled.copy())
        ids = np.asarray(offspring.get_array("id")[: self.size], dtype=np.int64)
        return Proposal(candidates=offspring, plan=EvaluationPlan.of(ids))

    def initial_proposal(self, population, archive, *, progress, limit):
        return self._propose(population)

    def propose(self, population, archive, *, progress, limit):
        if not progress.step:
            return self.initial_proposal(
                population, archive, progress=progress, limit=limit
            )
        return self._propose(population)

    def apply_results(self, results, population, archive, *, progress):
        self.applied += 1


class Held(SerialEvaluator):
    """Deliver the synchronous result only after one empty poll."""

    def __init__(self) -> None:
        self.held: set[int] = set()

    def submit(self, request: Any, problem: Problem) -> Any:
        handle = super().submit(request, problem)
        self.held.add(int(handle.request_id))
        return handle

    def collect(self, handle: Any, *, wait: bool = True) -> Any:
        request_id = int(handle.request_id)
        if request_id in self.held:
            self.held.discard(request_id)
            return []
        return super().collect(handle, wait=wait)


class Malformed(Held):
    """Hold one poll, then name a candidate the request does not carry."""

    def collect(self, handle: Any, *, wait: bool = True) -> Any:
        updates = super().collect(handle, wait=wait)
        if not updates:
            return updates
        return [
            EvaluationUpdate(
                update.request_id,
                update.status,
                np.array([_UNKNOWN_CANDIDATE], dtype=np.int64),
                update.result,
                update.error,
                update.sequence,
            )
            for update in updates
        ]


def _make_fatal(runtime: _Runtime) -> None:
    """Make the ledger fatal through the public poll of an open trial."""
    runtime.step()
    assert runtime.open_step is not None
    with pytest.raises(EvaluationProtocolError):
        runtime.ledger.poll(wait=False)
    assert runtime.ledger.fatal


class Scripted:
    """A controller that records its decisions and returns prepared commands."""

    def __init__(
        self,
        *commands: Any,
        name: str = "controller",
        order: list[str] | None = None,
        error: BaseException | None = None,
    ) -> None:
        self.commands = list(commands)
        self.name = name
        self.order = order
        self.error = error
        self.observations: list[Any] = []
        self.marks = 0

    def decide(self, observation: Any) -> list[Any]:
        self.marks += 1
        self.observations.append(observation)
        if self.order is not None:
            self.order.append(self.name)
        if self.error is not None:
            raise self.error
        return list(self.commands)


class Writing(Scripted):
    """A controller that writes a bound component instead of returning commands."""

    def __init__(self, component: Component, name: str, value: Any) -> None:
        super().__init__()
        self.component = component
        self.name = name
        self.value = value

    def decide(self, observation: Any) -> list[Any]:
        super().decide(observation)
        setattr(self.component, self.name, self.value)
        return []


class Reading(Scripted):
    """A controller that records the value an attribute shows when it decides."""

    def __init__(self, component: Component, name: str) -> None:
        super().__init__()
        self.component = component
        self.name = name
        self.seen: list[Any] = []

    def decide(self, observation: Any) -> list[Any]:
        super().decide(observation)
        self.seen.append(getattr(self.component, self.name))
        return []


def _problem() -> Problem:
    return Problem(
        func=lambda x: np.array([float(np.sum(np.asarray(x) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )


class ScriptedOptimizer(Optimizer):
    """Run a test node, whose own proposal shapes step 0 as well.

    The runtime asks the optimizer for step 0; the built-in optimizer would ask
    an initializer for the candidates and evaluate all of them in one request,
    while these tests script the rows through the node.
    """

    def initialize(self, population, archive, pareto_archive, *, progress, limit):
        return self.strategy.propose(
            population, archive, progress=progress, limit=limit
        )


def _make(
    first: Component | None = None,
    second: Component | None = None,
    *,
    evaluator: Any = None,
    fail_on: tuple[int, ...] = (),
    seed: int = 11,
    termination: Any = None,
    **options: Any,
) -> _Runtime:
    node = Node(first, second, fail_on=list(fail_on))
    root = (
        node
        if isinstance(node, Optimizer)
        else ScriptedOptimizer(node, termination=termination)
    )
    return _Runtime(
        root,
        _problem(),
        SerialEvaluator() if evaluator is None else evaluator,
        seed=seed,
        **options,
    )


def _position(runtime: _Runtime, component: Component) -> Any:
    return runtime.tree.position_of(component)


def _described(runtime: _Runtime, component: Component) -> dict[str, Any]:
    configuration = capture_configuration(runtime.tree)
    return dict(configuration[_position(runtime, component)].parameters)


def _settle(runtime: _Runtime) -> StepStatus:
    """Drive the run until it publishes the next step."""
    for _ in range(20):
        status = runtime.step()
        if status is not StepStatus.WAITING:
            return status
    raise AssertionError("the trial stayed open")


def _codes(error: ReplacementRejectedError) -> list[str]:
    return [diagnostic.code for diagnostic in error.diagnostics]


def _fingerprint(runtime: _Runtime) -> str:
    return capture_configuration(runtime.tree).fingerprint()


# ------------------------------------------------------------ the commit point


def test_a_commit_point_with_nothing_pending_changes_nothing() -> None:
    runtime = _make()
    node = runtime.root.strategy
    fingerprint = _fingerprint(runtime)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert node.calls == 1
        assert node.first.scale == 1.0
        assert _fingerprint(runtime) == fingerprint
    finally:
        runtime.close()


def test_a_requested_change_lands_before_the_trial_begins() -> None:
    runtime = _make()
    node = runtime.root.strategy
    try:
        runtime.request(SetParameter("strategy.first", "scale", 3.0))
        assert node.first.scale == 1.0
        assert runtime.step() is StepStatus.ADVANCED
        assert node.first.scale == 3.0
        assert node.calls == 1
        assert _described(runtime, node.first)["scale"] == 3.0
    finally:
        runtime.close()


def test_a_request_may_name_the_position_as_a_path_string() -> None:
    runtime = _make()
    node = runtime.root.strategy
    try:
        position = str(_position(runtime, node.second))
        runtime.request(SetParameter(position, "scale", 2.0))
        assert runtime.step() is StepStatus.ADVANCED
        assert node.second.scale == 2.0
    finally:
        runtime.close()


def test_a_request_refuses_a_command_that_is_not_a_set_parameter() -> None:
    runtime = _make()
    try:
        with pytest.raises(ValidationError, match="int"):
            runtime.request(4)
        assert runtime.step() is StepStatus.ADVANCED
    finally:
        runtime.close()


def test_an_idle_write_commits_at_its_statement() -> None:
    runtime = _make(first=Handled())
    handled = runtime.root.strategy.first
    try:
        handled.level = 5
        assert (handled.level, handled.doubled, handled.runs) == (5, 10, 1)
        assert _described(runtime, handled)["level"] == 5
        assert not runtime.held_writes
        assert runtime.step() is StepStatus.ADVANCED
        assert (handled.level, handled.doubled, handled.runs) == (5, 10, 1)
    finally:
        runtime.close()


def test_two_idle_writes_of_one_declared_value_commit_in_turn() -> None:
    runtime = _make(first=Tuned())
    tuned = runtime.root.strategy.first
    try:
        tuned.scale += 0.1
        tuned.scale += 0.1
        assert tuned.scale == pytest.approx(1.2)
        assert _described(runtime, tuned)["scale"] == pytest.approx(1.2)
    finally:
        runtime.close()


def test_an_idle_write_that_names_the_value_in_effect_is_a_no_op() -> None:
    runtime = _make(first=Handled())
    handled = runtime.root.strategy.first
    try:
        handled.level = 1
        assert handled.runs == 0
        assert runtime.step() is StepStatus.ADVANCED
        assert handled.runs == 0
    finally:
        runtime.close()


def test_an_idle_assignment_of_a_property_is_a_change() -> None:
    calls: list[int] = []

    @runtime_parameters("value")
    class Property(Component):
        """Serve its value through a property."""

        def __init__(self) -> None:
            self._value = 1

        @property
        def value(self) -> int:
            return self._value

        @value.setter
        def value(self, value: int) -> None:
            self._value = int(value)
            calls.append(int(value))

    runtime = _make(first=Property())
    try:
        runtime.root.strategy.first.value = 1
        assert calls == [1]
    finally:
        runtime.close()


def test_a_write_from_a_role_event_is_held_until_the_next_commit_point() -> None:
    runtime = _make(first=Handled())
    handled = runtime.root.strategy.first
    written: list[int] = []

    def handler(event: Any) -> None:
        if not written and event.phase == "after" and event.method == "initialize":
            handled.level = 5
            written.append(handled.level)

    runtime.hooks.subscribe(handler, role="optimization")
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert written == [1]
        assert handled.level == 1
        assert len(runtime.held_writes) == 1
        assert runtime.step() is StepStatus.ADVANCED
        assert (handled.level, handled.doubled, handled.runs) == (5, 10, 1)
        assert not runtime.held_writes
    finally:
        runtime.close()


def test_the_last_of_several_writes_to_one_name_wins_at_the_commit() -> None:
    runtime = _make(first=Handled(), evaluator=Held())
    handled = runtime.root.strategy.first
    writes: list[int] = []

    def handler(event: Any) -> None:
        if not writes and event.phase == "after" and event.method == "propose":
            handled.level = 2
            handled.level = 4
            writes.append(1)

    runtime.hooks.subscribe(handler, role="optimization")
    try:
        _settle(runtime)
        assert runtime.step_index == 1
        _settle(runtime)
        assert writes == [1]
        assert len(runtime.held_writes) == 2
        assert handled.level == 1
        _settle(runtime)
        assert (handled.level, handled.doubled, handled.runs) == (4, 8, 1)
    finally:
        runtime.close()


# ---------------------------------------------------------------- validation


@pytest.mark.parametrize("name", ["scale", "derived"])
def test_a_deletion_raises_at_the_statement_and_changes_nothing(name: str) -> None:
    runtime = _make()
    tuned = runtime.root.strategy.first
    fingerprint = _fingerprint(runtime)
    streams = runtime.streams.export_state()
    try:
        with pytest.raises(ReplacementRejectedError) as raised:
            delattr(tuned, name)
        assert hasattr(tuned, name)
        assert _codes(raised.value) == ["parameter_change_deletion"]
        assert raised.value.changes[0].candidate is DELETED
        assert _fingerprint(runtime) == fingerprint
        assert runtime.streams.export_state() == streams
        assert not runtime.held_writes
    finally:
        runtime.close()


def test_an_undeclared_idle_write_raises_at_the_statement() -> None:
    runtime = _make()
    node = runtime.root.strategy
    tuned = node.first
    fingerprint = _fingerprint(runtime)
    streams = runtime.streams.export_state()
    try:
        with pytest.raises(ReplacementRejectedError) as raised:
            tuned.derived = 99.0
        assert tuned.derived == 2.0
        assert _codes(raised.value) == ["parameter_not_settable"]
        assert isinstance(raised.value.changes[0], RejectedParameterChange)
        assert raised.value.changes[0].name == "derived"
        assert raised.value.changes[0].candidate == 99.0
        assert raised.value.changes[0].previous == 2.0
        assert raised.value.source is None
        assert _fingerprint(runtime) == fingerprint
        assert runtime.streams.export_state() == streams
        assert not runtime.held_writes
        assert node.calls == 0
        assert runtime.step() is StepStatus.ADVANCED
        assert node.calls == 1
    finally:
        runtime.close()


def test_a_change_to_a_component_no_run_binds_is_rejected() -> None:
    runtime = _make()
    tuned = runtime.root.strategy.first
    try:
        assert runtime.step() is StepStatus.ADVANCED
        runtime.request(SetParameter("strategy.first", "scale", 2.0))
        runtime.store.unbind(tuned)
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert _codes(raised.value) == ["parameter_target_unbound"]
        assert tuned.scale == 1.0
    finally:
        runtime.close()


def test_an_unplaced_request_is_rejected_with_a_diagnostic() -> None:
    runtime = _make()
    try:
        runtime.request(SetParameter("nowhere", "scale", 2.0))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert [d.code for d in raised.value.diagnostics] == [
            "parameter_target_unplaced"
        ]
        assert raised.value.changes[0].position == Position.parse("nowhere")
    finally:
        runtime.close()


@pytest.mark.parametrize("case", ["candidate", "nested", "stale-tree"])
def test_a_structural_change_is_rejected_and_names_the_replacement(case: str) -> None:
    if case == "stale-tree":
        holds = Holds(Counter())
        runtime = _make(first=holds)
        try:
            held = holds.slot
            with pytest.raises(ReplacementRejectedError) as raised:
                holds.slot = 5
            assert _codes(raised.value) == ["parameter_change_structural"]
            assert holds.slot is held
        finally:
            runtime.close()
        return
    value = Counter() if case == "candidate" else {"nested": [Counter()]}
    runtime = _make(first=Holds(1))
    try:
        runtime.request(SetParameter("strategy.first", "slot", value))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        diagnostics = raised.value.diagnostics
        assert _codes(raised.value) == ["parameter_change_structural"]
        assert any(
            "ReplaceComponent" in text for d in diagnostics for text in d.resolutions
        )
        assert runtime.root.strategy.first.slot == 1
    finally:
        runtime.close()


def test_a_change_to_a_reserved_name_is_rejected() -> None:
    runtime = _make()
    tuned = runtime.root.strategy.first
    try:
        runtime.request(SetParameter("strategy.first", "seed", 4))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert [d.code for d in raised.value.diagnostics] == ["reserved_attribute"]
        assert tuned.seed is None
        with pytest.raises(ReplacementRejectedError) as idle:
            tuned.seed = 4
        assert _codes(idle.value) == ["reserved_attribute"]
        assert tuned.seed is None
    finally:
        runtime.close()


def test_a_configuration_error_from_a_handler_rejects_the_commit_point() -> None:
    error = ConfigurationError("the handler refused")
    runtime = _make(first=Tuned(), second=Breaks(error))
    node = runtime.root.strategy
    try:
        runtime.request(SetParameter("strategy.first", "scale", 4.0))
        runtime.request(SetParameter("strategy.second", "level", 3))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.__cause__ is error
        assert node.first.scale == 1.0
        assert node.second.level == 1
        assert node.calls == 0
        assert len(raised.value.changes) == 2
    finally:
        runtime.close()


def test_an_ordinary_failure_from_a_handler_rolls_back_and_keeps_its_type() -> None:
    error = RuntimeError("the handler refused")
    runtime = _make(first=Tuned(), second=Breaks(error))
    node = runtime.root.strategy
    fingerprint = _fingerprint(runtime)
    try:
        runtime.request(SetParameter("strategy.first", "scale", 4.0))
        runtime.request(SetParameter("strategy.second", "level", 3))
        with pytest.raises(RuntimeError) as raised:
            runtime.step()
        assert raised.value is error
        assert node.first.scale == 1.0
        assert _fingerprint(runtime) == fingerprint
        assert node.calls == 0
        assert runtime.step_index == 0
    finally:
        runtime.close()


def test_a_failure_to_roll_the_commit_point_back_is_fatal() -> None:
    runtime = _make(
        first=Refuses(), second=Breaks(ConfigurationError("the handler refused"))
    )
    try:
        runtime.request(SetParameter("strategy.first", "amount", 9))
        runtime.request(SetParameter("strategy.second", "level", 3))
        with pytest.raises(TrialRollbackError) as raised:
            runtime.step()
        assert isinstance(raised.value.trial_error, ConfigurationError)
        assert runtime.fatal
        with pytest.raises(TrialRollbackError):
            runtime.step()
    finally:
        runtime.close()


def test_closing_from_the_commit_point_stops_the_run() -> None:
    holder: list[Any] = []
    runtime = _make(first=Closer(holder))
    holder.append(runtime)
    try:
        runtime.request(SetParameter("strategy.first", "value", 5))
        with pytest.raises(ConfigurationError) as raised:
            runtime.step()
        assert raised.value.code == "runtime_closed"
        assert runtime.closed
        assert runtime.step_index == 0
        assert runtime.root.strategy.calls == 0
    finally:
        runtime.close()


def test_a_fatal_ledger_is_checked_before_the_pending_change() -> None:
    runtime = _make(first=Tuned(), evaluator=Malformed())
    tuned = runtime.root.strategy.first
    try:
        assert runtime.step() is StepStatus.WAITING
        tuned.scale = 3.0
        assert tuned.scale == 1.0
        assert len(runtime.held_writes) == 1
        with pytest.raises(EvaluationProtocolError):
            runtime.ledger.poll(wait=False)
        with pytest.raises(EvaluationFatalError):
            runtime.step()
        assert runtime.fatal
        assert tuned.scale == 1.0
        assert runtime.step_index == 0
    finally:
        runtime.close()


# -------------------------------------------------------------------- atomic


def test_a_rejected_commit_point_leaves_every_change_unapplied() -> None:
    controller = Scripted()
    runtime = _make(first=Handled(), second=Tuned())
    node = runtime.root.strategy
    runtime.add_controller(controller)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        fingerprint = _fingerprint(runtime)
        attributes = dict(vars(node.first)), dict(vars(node.second))
        runtime.request(SetParameter("strategy.first", "gain", 4.0))
        runtime.request(SetParameter("strategy.first", "level", 7))
        runtime.request(SetParameter("strategy.second", "scale", 3.0))
        runtime.request(SetParameter("strategy.first", "derived", 1.0))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert len(raised.value.changes) == 4
        assert (node.first.gain, node.first.level, node.first.doubled) == (1.0, 1, 2)
        assert node.first.runs == 0
        assert node.second.scale == 1.0
        assert _fingerprint(runtime) == fingerprint
        assert (dict(vars(node.first)), dict(vars(node.second))) == attributes
        assert controller.marks == 0
    finally:
        runtime.close()


def test_a_commit_point_applies_every_valid_change_of_two_components() -> None:
    runtime = _make(first=Handled(), second=Tuned())
    node = runtime.root.strategy
    try:
        runtime.request(SetParameter("strategy.first", "gain", 4.0))
        runtime.request(SetParameter("strategy.first", "level", 7))
        runtime.request(SetParameter("strategy.second", "scale", 3.0))
        assert runtime.step() is StepStatus.ADVANCED
        assert (node.first.gain, node.first.level, node.first.doubled) == (4.0, 7, 14)
        assert node.first.runs == 1
        assert node.second.scale == 3.0
        assert _described(runtime, node.first)["level"] == 7
        assert _described(runtime, node.second)["scale"] == 3.0
    finally:
        runtime.close()


# ------------------------------------------------------- writes during the point


def test_a_write_from_a_handler_is_held_for_the_next_commit_point() -> None:
    counter = Counter()
    runtime = _make(first=Relays(counter))
    relay = runtime.root.strategy.first
    try:
        runtime.request(SetParameter("strategy.first", "level", 4))
        assert runtime.step() is StepStatus.ADVANCED
        assert (relay.level, counter.value) == (4, 0)
        assert len(runtime.held_writes) == 1
        assert runtime.step() is StepStatus.ADVANCED
        assert counter.value == 4
        assert not runtime.held_writes
    finally:
        runtime.close()


def test_a_write_from_a_handler_is_dropped_by_a_rejection() -> None:
    counter = Counter()
    error = ConfigurationError("the handler refused")
    runtime = _make(first=Relays(counter), second=Breaks(error))
    try:
        runtime.request(SetParameter("strategy.first", "level", 4))
        runtime.request(SetParameter("strategy.second", "level", 3))
        with pytest.raises(ReplacementRejectedError):
            runtime.step()
        assert counter.value == 0
        assert not runtime.held_writes
    finally:
        runtime.close()


# ---------------------------------------------------------------- controllers


def test_a_controller_decides_once_per_step_with_the_published_state() -> None:
    controller = Scripted()
    runtime = _make()
    runtime.add_controller(controller)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert controller.observations == []
        published = (
            runtime.published.population,
            runtime.published.archive,
            runtime.published.pareto_archive,
        )
        sizes = [len(collection) for collection in published]
        assert runtime.step() is StepStatus.ADVANCED
        assert len(controller.observations) == 1
        observed = controller.observations[0]
        assert (observed.step, observed.fe, observed.decision_count) == (0, 2, 0)
        views = (observed.population, observed.archive, observed.pareto_archive)
        assert [len(view) for view in views] == sizes
        assert len({id(view) for view in views}) == 3
        assert runtime.step() is StepStatus.ADVANCED
        assert [(o.step, o.fe, o.decision_count) for o in controller.observations] == [
            (0, 2, 0),
            (1, 4, 1),
        ]
    finally:
        runtime.close()


def test_a_write_a_controller_makes_joins_the_same_commit_point() -> None:
    runtime = _make()
    tuned = runtime.root.strategy.first
    reader = Reading(tuned, "scale")
    runtime.add_controller(Writing(tuned, "scale", 4.0))
    runtime.add_controller(reader)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert reader.seen == [1.0]
        assert tuned.scale == 4.0
        assert runtime.configuration_version == 0
    finally:
        runtime.close()


def test_close_releases_the_controllers() -> None:
    runtime = _make()
    controller = Scripted()
    reference = weakref.ref(controller)
    runtime.add_controller(controller)
    del controller
    assert reference() is not None
    runtime.close()
    assert reference() is None


def test_a_controller_is_not_asked_again_when_the_step_is_retried() -> None:
    controller = Scripted()
    runtime = _make(fail_on=(2,))
    runtime.add_controller(controller)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert len(controller.observations) == 1
        assert runtime.step() is StepStatus.ADVANCED
        assert len(controller.observations) == 1
    finally:
        runtime.close()


def test_a_controller_does_not_decide_before_step_zero() -> None:
    controller = Scripted()
    runtime = _make()
    runtime.add_controller(controller)
    try:
        runtime.request(SetParameter("strategy.first", "scale", 2.0))
        assert runtime.step() is StepStatus.ADVANCED
        assert controller.observations == []
        assert runtime.root.strategy.first.scale == 2.0
    finally:
        runtime.close()


def test_a_controller_decides_again_after_a_rejection() -> None:
    controller = Scripted(SetParameter("strategy.first", "derived", 3.0))
    runtime = _make()
    runtime.add_controller(controller)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ReplacementRejectedError):
            runtime.step()
        assert len(controller.observations) == 1
        controller.commands = [SetParameter("strategy.first", "scale", 3.0)]
        assert runtime.step() is StepStatus.ADVANCED
        assert len(controller.observations) == 2
        assert runtime.root.strategy.first.scale == 3.0
    finally:
        runtime.close()


def test_controllers_run_in_registration_order_and_the_last_change_wins() -> None:
    order: list[str] = []
    first = Scripted(
        SetParameter("strategy.first", "scale", 2.0), name="first", order=order
    )
    second = Scripted(
        SetParameter("strategy.first", "scale", 5.0), name="second", order=order
    )
    runtime = _make()
    runtime.add_controller(first)
    runtime.add_controller(second)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert order == ["first", "second"]
        assert runtime.root.strategy.first.scale == 5.0
    finally:
        runtime.close()


def test_a_rejection_names_the_controller_that_asked_for_the_change() -> None:
    controller = Scripted(SetParameter("strategy.first", "derived", 3.0))
    runtime = _make()
    runtime.add_controller(controller)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.source == "controller 0 (Scripted)"
        assert raised.value.changes[0].source == "controller 0 (Scripted)"
    finally:
        runtime.close()


def test_a_raising_controller_rolls_back_the_controllers_before_it() -> None:
    error = RuntimeError("the controller refused")
    first = Scripted(SetParameter("strategy.first", "scale", 2.0))
    second = Scripted(error=error)
    runtime = _make()
    runtime.add_controller(first)
    runtime.add_controller(second)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(RuntimeError) as raised:
            runtime.step()
        assert raised.value is error
        assert first.marks == 0
        assert runtime.root.strategy.first.scale == 1.0
        second.error = None
        assert runtime.step() is StepStatus.ADVANCED
        assert first.marks == 1
        assert runtime.root.strategy.first.scale == 2.0
    finally:
        runtime.close()


def test_a_controller_command_that_is_not_a_set_parameter_is_refused() -> None:
    runtime = _make()
    runtime.add_controller(Scripted("nonsense"))
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ValidationError, match="SetParameter"):
            runtime.step()
        assert runtime.root.strategy.first.scale == 1.0
    finally:
        runtime.close()


def test_a_controller_needs_a_callable_decide() -> None:
    runtime = _make()
    try:
        with pytest.raises(ValidationError, match="decide"):
            runtime.add_controller(object())
    finally:
        runtime.close()


def test_a_controller_can_be_added_only_while_no_trial_is_open() -> None:
    runtime = _make(evaluator=Held())
    try:
        assert runtime.step() is StepStatus.WAITING
        with pytest.raises(ValidationError, match="no trial is open"):
            runtime.add_controller(Scripted())
        for _ in range(20):
            status = runtime.step()
            if status is not StepStatus.WAITING:
                break
        assert status is StepStatus.ADVANCED
        runtime.add_controller(Scripted())
    finally:
        runtime.close()


# --------------------------------------------------------------------- streams


def test_a_parameter_change_draws_no_random_value() -> None:
    plain = _make()
    unused = _make()
    used = _make()
    try:
        unused.request(SetParameter("strategy.second", "scale", 4.0))
        used.request(SetParameter("strategy.first", "scale", 2.0))
        for _ in range(3):
            plain.step()
            unused.step()
            used.step()
        assert unused.streams.export_state() == plain.streams.export_state()
        assert used.streams.export_state() == plain.streams.export_state()
        for expected, actual in zip(
            plain.root.strategy.samples, unused.root.strategy.samples, strict=True
        ):
            np.testing.assert_array_equal(actual, expected)
        assert (
            used.root.strategy.samples[0].tolist()
            != plain.root.strategy.samples[0].tolist()
        )
        assert unused.root.strategy.first.scale == 1.0
        assert unused.root.strategy.second.scale == 4.0
        assert used.root.strategy.first.scale == 2.0
    finally:
        for runtime in (plain, unused, used):
            runtime.close()


# --------------------------------------------------------------- arrival order


def test_an_idle_write_after_a_waiting_request_overrides_it() -> None:
    runtime = _make(evaluator=Held())
    target = runtime.root.strategy.first
    try:
        assert runtime.step() is StepStatus.WAITING
        runtime.request(SetParameter("strategy.first", "scale", 2.0))
        target.scale = 3.0
        assert target.scale == 1.0
        assert _settle(runtime) is StepStatus.ADVANCED
        target.scale = 4.0
        assert target.scale == 4.0
        assert _settle(runtime) is StepStatus.ADVANCED
        assert target.scale == 4.0
    finally:
        runtime.close()


def test_a_later_controllers_assignment_overrides_an_earlier_command() -> None:
    runtime = _make()
    target = runtime.root.strategy.first
    runtime.add_controller(Scripted(SetParameter("strategy.first", "scale", 2.0)))
    runtime.add_controller(Writing(target, "scale", 3.0))
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert target.scale == 3.0
    finally:
        runtime.close()


# ------------------------------------------------------------ idle rollback


def test_a_controller_rejection_leaves_the_committed_idle_write() -> None:
    error = RuntimeError("controller refused")
    controller = Scripted(error=error)
    runtime = _make(first=Handled())
    runtime.add_controller(controller)
    target = runtime.root.strategy.first
    try:
        assert runtime.step() is StepStatus.ADVANCED
        target.level = 5
        assert (target.level, target.doubled, target.runs) == (5, 10, 1)
        runtime.request(SetParameter("strategy.second", "scale", 3.0))
        with pytest.raises(RuntimeError) as raised:
            runtime.step()
        assert raised.value is error
        assert (target.level, target.doubled, target.runs) == (5, 10, 1)
        assert _described(runtime, target)["level"] == 5
        controller.error = None
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.root.strategy.second.scale == 1.0
    finally:
        runtime.close()


def test_a_close_inside_a_change_rolls_the_commit_point_back() -> None:
    holder: list[Any] = []
    closer = Closer(holder)
    runtime = _make(first=closer, second=Tuned())
    holder.append(runtime)
    target = runtime.root.strategy.second
    try:
        target.scale = 3.0
        fingerprint = _fingerprint(runtime)
        runtime.request(SetParameter("strategy.first", "value", 5))
        with pytest.raises(ConfigurationError) as raised:
            runtime.step()
        assert raised.value.code == "runtime_closed"
        assert runtime.closed and runtime.step_index == 0
        assert (closer.value, target.scale) == (0, 3.0)
        assert _fingerprint(runtime) == fingerprint
    finally:
        runtime.close()


# --------------------------------------------------------- setter side effects


def test_a_failing_idle_handler_rolls_its_own_writes_back() -> None:
    error = ConfigurationError("the handler refused")
    runtime = _make(first=DrawsOnHandler(error))
    target = runtime.root.strategy.first
    fingerprint = _fingerprint(runtime)
    streams = runtime.streams.export_state()
    try:
        with pytest.raises(ReplacementRejectedError) as raised:
            target.value = 2
        assert raised.value.__cause__ is error
        assert (target.value, target.last_draw) == (1, 0.0)
        assert _fingerprint(runtime) == fingerprint
        assert runtime.streams.export_state() == streams
        assert not runtime.held_writes
    finally:
        runtime.close()


def test_a_controller_restore_failure_is_fatal_and_restores_the_others() -> None:
    decision_error = RuntimeError("decision failed")
    rollback_error = ValueError("controller no longer exposes its dictionary")

    class Refusing:
        def __init__(self) -> None:
            self.refuse = False

        def __getattribute__(self, name: str) -> Any:
            if name == "__dict__" and object.__getattribute__(self, "refuse"):
                raise rollback_error
            return object.__getattribute__(self, name)

        def decide(self, observation: Any) -> list[Any]:
            self.refuse = True
            raise decision_error

    runtime = _make()
    first = Scripted()
    runtime.add_controller(first)
    runtime.add_controller(Refusing())
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(TrialRollbackError) as raised:
            runtime.step()
        assert raised.value.trial_error is decision_error
        assert raised.value.__cause__ is rollback_error
        assert runtime.fatal
        assert first.marks == 0
    finally:
        runtime.close()


# ----------------------------------------------------------------- close bounds


def test_closing_from_a_controller_stops_before_reading_its_commands() -> None:
    runtime = _make()
    seen: list[str] = []

    class Commands:
        def __iter__(self) -> Any:
            seen.append("iterated after close")
            return iter([SetParameter("strategy.first", "scale", 2.0)])

    class Closing:
        def decide(self, observation: Any) -> Any:
            runtime.close()
            return Commands()

    runtime.add_controller(Closing())
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ConfigurationError) as raised:
            runtime.step()
        assert raised.value.code == "runtime_closed"
        assert seen == []
        assert runtime.closed
    finally:
        runtime.close()


def test_closing_while_reading_commands_stops_before_the_next_pull() -> None:
    runtime = _make()
    seen: list[str] = []

    def commands() -> Any:
        runtime.close()
        yield SetParameter("strategy.first", "scale", 2.0)
        seen.append("pulled again")

    class Closing:
        def decide(self, observation: Any) -> Any:
            return commands()

    runtime.add_controller(Closing())
    target = runtime.root.strategy.first
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ConfigurationError) as raised:
            runtime.step()
        assert raised.value.code == "runtime_closed"
        assert seen == []
        assert target.scale == 1.0
    finally:
        runtime.close()


def test_closing_from_a_getter_stops_before_the_next_read() -> None:
    reads: list[str] = []

    @runtime_parameters("value")
    class ClosesOnRead(Component):
        """Close the run when its value is read after the first read."""

        def __init__(self, name: str, holder: list[Any]) -> None:
            self._value = 1
            self.name = name
            self.holder = holder

        @property
        def value(self) -> int:
            reads.append(self.name)
            if self.holder:
                self.holder[0].close()
            return self._value

        @value.setter
        def value(self, value: int) -> None:
            self._value = int(value)

    holder: list[Any] = []
    runtime = _make(
        first=ClosesOnRead("first", holder), second=ClosesOnRead("second", holder)
    )
    holder.append(runtime)
    try:
        runtime.request(SetParameter("strategy.first", "value", 5))
        runtime.request(SetParameter("strategy.second", "value", 6))
        with pytest.raises(ConfigurationError) as raised:
            runtime.step()
        assert raised.value.code == "runtime_closed"
        assert reads == ["first"]
    finally:
        runtime.close()


def test_closing_from_one_controller_does_not_call_the_next() -> None:
    called: list[bool] = []

    class Closing:
        def decide(self, observation: Any) -> list[Any]:
            runtime.close()
            return []

    class Other:
        def decide(self, observation: Any) -> list[Any]:
            called.append(True)
            return []

    runtime = _make()
    runtime.add_controller(Closing())
    runtime.add_controller(Other())
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ConfigurationError) as raised:
            runtime.step()
        assert raised.value.code == "runtime_closed"
        assert called == []
    finally:
        runtime.close()


def test_a_controller_cannot_be_added_after_close() -> None:
    runtime = _make()
    runtime.close()
    with pytest.raises(ConfigurationError) as raised:
        runtime.add_controller(Scripted())
    assert raised.value.code == "runtime_closed"


def test_a_close_with_a_failing_rollback_releases_and_reports_the_rollback() -> None:
    class ClosesAndRaises(Component):
        """Close the run from its handler, then refuse the change."""

        def __init__(self) -> None:
            self.value = 1
            self.holder: list[Any] = []

        @updates("value")
        def _value(self, value: int) -> None:
            self.holder[0].close()
            raise RuntimeError("the handler refused after requesting close")

    target = ClosesAndRaises()
    runtime = _make(first=Refuses(), second=target)
    target.holder.append(runtime)
    try:
        runtime.request(SetParameter("strategy.first", "amount", 9))
        runtime.request(SetParameter("strategy.second", "value", 5))
        with pytest.raises(TrialRollbackError) as raised:
            runtime.step()
        assert raised.value.trial_error is None
        assert isinstance(raised.value.__cause__, ValueError)
        assert runtime.closed
        with pytest.raises(ConfigurationError) as refused:
            runtime.step()
        assert refused.value.code == "runtime_closed"
    finally:
        runtime.close()


# ------------------------------------------------------------- reentrant step


def test_a_step_called_while_a_step_runs_is_refused() -> None:
    seen: list[str | None] = []

    class Reenter:
        def decide(self, observation: Any) -> list[Any]:
            try:
                runtime.step()
            except ConfigurationError as error:
                seen.append(error.code)
            return [SetParameter("strategy.first", "scale", 4.0)]

    runtime = _make()
    runtime.add_controller(Reenter())
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert seen == ["runtime_reentered"]
        assert runtime.root.strategy.first.scale == 4.0
        assert runtime.step_index == 2
    finally:
        runtime.close()


def test_a_refused_reentrant_step_publishes_nothing() -> None:
    class Reenter:
        def decide(self, observation: Any) -> list[Any]:
            runtime.step()
            return [SetParameter("strategy.first", "derived", 55)]

    runtime = _make()
    runtime.add_controller(Reenter())
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        cause = raised.value.__cause__
        assert isinstance(cause, ConfigurationError)
        assert cause.code == "runtime_reentered"
        assert runtime.step_index == 1
        assert runtime.root.strategy.calls == 1
        assert runtime.root.strategy.first.derived == 2.0
    finally:
        runtime.close()


# ------------------------------------------------------------ provenance


def test_a_grouped_failure_of_mixed_sources_names_no_controller() -> None:
    runtime = _make(first=Custom())
    runtime.add_controller(Scripted(SetParameter("strategy.first", "value", 2)))
    runtime.add_controller(Scripted(SetParameter("strategy.first", "other", 3)))
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.source is None
    finally:
        runtime.close()


def test_a_plain_setter_failure_of_one_controller_names_it() -> None:
    @runtime_parameters("value")
    class RefusingSetter(Component):
        """Refuse the value its plain setter is given."""

        def __init__(self) -> None:
            self._value = 1

        @property
        def value(self) -> int:
            return self._value

        @value.setter
        def value(self, value: int) -> None:
            if value == 9:
                raise ConfigurationError("the setter refused")
            self._value = int(value)

    runtime = _make(first=RefusingSetter())
    runtime.add_controller(Scripted(SetParameter("strategy.first", "value", 9)))
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.source == "controller 0 (Scripted)"
    finally:
        runtime.close()


def test_a_controller_assignment_carries_its_source() -> None:
    runtime = _make()
    runtime.add_controller(Writing(runtime.root.strategy.first, "derived", 3.0))
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.source == "controller 0 (Writing)"
        assert raised.value.changes[0].source == "controller 0 (Writing)"
    finally:
        runtime.close()


# ------------------------------------------------------------ typed no-ops


def test_a_value_of_another_dtype_is_a_change() -> None:
    runtime = _make(first=_vector(np.array([1], dtype=np.int64)))
    target = runtime.root.strategy.first
    try:
        runtime.request(
            SetParameter("strategy.first", "value", np.array([1], dtype=np.float64))
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert target.value.dtype == np.dtype(np.float64)
    finally:
        runtime.close()


@runtime_parameters("value")
class _VectorComponent(Component):
    """Hold one value declared as a runtime parameter."""

    def __init__(self, value: Any) -> None:
        self.value = value


def _vector(value: Any) -> Component:
    return _VectorComponent(value)


def test_a_value_the_encoding_cannot_encode_is_a_change() -> None:
    first = [object()]
    second = [object()]
    runtime = _make(first=_vector(first))
    try:
        runtime.request(SetParameter("strategy.first", "value", second))
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.root.strategy.first.value is second
    finally:
        runtime.close()


# --------------------------------------------------- deletion before dedup


def test_a_deletion_raises_before_a_later_assignment_of_the_same_name() -> None:
    runtime = _make()
    target = runtime.root.strategy.first
    try:
        with pytest.raises(ReplacementRejectedError) as raised:
            del target.scale
        assert _codes(raised.value) == ["parameter_change_deletion"]
        assert target.scale == 1.0
        target.scale = 2.0
        assert target.scale == 2.0
    finally:
        runtime.close()


def test_an_idle_write_is_validated_even_when_it_names_the_value_in_effect() -> None:
    runtime = _make()
    target = runtime.root.strategy.first
    try:
        with pytest.raises(ReplacementRejectedError) as raised:
            target.derived = target.derived
        assert _codes(raised.value) == ["parameter_not_settable"]
        assert target.derived == 2.0
    finally:
        runtime.close()


def test_a_deletion_held_inside_a_step_still_rejects_at_the_commit() -> None:
    runtime = _make()
    target = runtime.root.strategy.first
    deleted: list[bool] = []

    def handler(event: Any) -> None:
        if not deleted and event.phase == "after" and event.method == "initialize":
            del target.scale
            deleted.append(True)

    runtime.hooks.subscribe(handler, role="optimization")
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert target.scale == 1.0
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert _codes(raised.value) == ["parameter_change_deletion"]
        assert target.scale == 1.0
        assert runtime.step_index == 1
    finally:
        runtime.close()


def test_a_structural_change_superseded_by_a_valid_one_still_rejects() -> None:
    runtime = _make(first=Holds(1))
    try:
        runtime.request(SetParameter("strategy.first", "slot", Counter()))
        runtime.request(SetParameter("strategy.first", "slot", 5))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert _codes(raised.value) == ["parameter_change_structural"]
        assert runtime.root.strategy.first.slot == 1
    finally:
        runtime.close()


# ------------------------------------------------------------- command iterables


def test_a_controller_may_return_any_iterable_of_commands() -> None:
    class Iterable:
        def decide(self, observation: Any) -> Any:
            return np.array(
                [
                    SetParameter("strategy.first", "scale", 2.0),
                    SetParameter("strategy.second", "scale", 3.0),
                ],
                dtype=object,
            )

    runtime = _make()
    runtime.add_controller(Iterable())
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert (
            runtime.root.strategy.first.scale,
            runtime.root.strategy.second.scale,
        ) == (2.0, 3.0)
    finally:
        runtime.close()


def test_a_controller_returning_none_has_no_commands() -> None:
    class Quiet:
        def decide(self, observation: Any) -> None:
            return None

    runtime = _make()
    runtime.add_controller(Quiet())
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.root.strategy.first.scale == 1.0
    finally:
        runtime.close()


def test_a_controller_returning_a_non_iterable_is_refused() -> None:
    class Broken:
        def decide(self, observation: Any) -> Any:
            return 4

    runtime = _make()
    runtime.add_controller(Broken())
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ValidationError, match="iterable"):
            runtime.step()
        assert runtime.root.strategy.first.scale == 1.0
    finally:
        runtime.close()


# ------------------------------------------------------------ setter traces


def test_one_set_params_call_per_component_carries_every_changed_name() -> None:
    traced = Traced()
    runtime = _make(first=traced)
    try:
        runtime.request(SetParameter("strategy.first", "value", 2))
        runtime.request(SetParameter("strategy.first", "other", 3))
        runtime.request(SetParameter("strategy.second", "scale", 4.0))
        assert runtime.step() is StepStatus.ADVANCED
        assert traced.received == [{"value": 2, "other": 3}]
        assert (traced.value, traced.other) == (2, 3)
        assert runtime.root.strategy.second.scale == 4.0
    finally:
        runtime.close()


def test_one_handler_receives_two_changed_names_in_one_call() -> None:
    range_node = Range()
    runtime = _make(first=range_node)
    try:
        runtime.request(SetParameter("strategy.first", "lo", 4))
        runtime.request(SetParameter("strategy.first", "hi", 6))
        assert runtime.step() is StepStatus.ADVANCED
        assert range_node.applied == [(4, 6)]
        assert (range_node.lo, range_node.hi) == (4, 6)
    finally:
        runtime.close()


def test_no_change_is_applied_when_another_change_is_invalid() -> None:
    traced = Traced()
    runtime = _make(first=traced)
    try:
        runtime.request(SetParameter("strategy.first", "value", 2))
        runtime.request(SetParameter("strategy.second", "derived", 10.0))
        with pytest.raises(ReplacementRejectedError):
            runtime.step()
        assert traced.received == []
        assert (traced.value, traced.other) == (1, 2)
    finally:
        runtime.close()


# ------------------------------------------------------------- shallow rollback


def test_a_rejection_restores_added_deleted_and_rebound_controller_attributes() -> None:
    class Controller:
        """Add, delete, and rebind its own attributes, then fail."""

        def __init__(self) -> None:
            self.rebound: Any = object()
            self.deleted: Any = object()

        def decide(self, observation: Any) -> list[Any]:
            self.added = 5
            del self.deleted
            self.rebound = 9
            return [SetParameter("strategy.first", "derived", 55)]

    runtime = _make()
    controller = Controller()
    before = dict(vars(controller))
    runtime.add_controller(controller)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ReplacementRejectedError):
            runtime.step()
        assert vars(controller) == before
    finally:
        runtime.close()


def test_a_failing_handler_rolls_back_its_own_new_and_rebound_attributes() -> None:
    error = ConfigurationError("the handler refused")

    class Writer(Component):
        """Rebind and add attributes of itself, then refuse the change."""

        def __init__(self) -> None:
            self.value = 1
            self.bound: Any = object()

        @updates("value")
        def _value(self, value: int) -> None:
            self.bound = value
            self.added = value
            raise error

    runtime = _make(first=Writer())
    target = runtime.root.strategy.first
    before = dict(vars(target))
    try:
        with pytest.raises(ReplacementRejectedError) as raised:
            target.value = 5
        assert raised.value.__cause__ is error
        assert dict(vars(target)) == before
        assert target.bound is before["bound"]
        assert not hasattr(target, "added")
    finally:
        runtime.close()


def test_the_request_and_the_rejected_change_are_frozen() -> None:
    command = SetParameter("strategy.first", "scale", 2.0)
    with pytest.raises(FrozenInstanceError):
        command.name = "derived"  # type: ignore[misc]
    change = RejectedParameterChange(Position.root(), "scale", 1.0, 2.0)
    with pytest.raises(FrozenInstanceError):
        change.name = "derived"  # type: ignore[misc]


# ------------------------------------------------------------ fatal and streams


def test_a_fatal_ledger_stops_an_idle_write_and_the_commit_point() -> None:
    controller = Scripted(SetParameter("strategy.first", "scale", 2.0))
    runtime = _make(first=Handled(), evaluator=Malformed())
    runtime.add_controller(controller)
    target = runtime.root.strategy.first
    try:
        assert runtime.step() is StepStatus.WAITING
        with pytest.raises(EvaluationFatalError):
            runtime.step()
        assert runtime.fatal and runtime.open_step is None
        with pytest.raises(EvaluationFatalError):
            target.level = 5
        assert (target.level, target.doubled, target.runs) == (1, 2, 0)
        with pytest.raises(EvaluationFatalError):
            runtime.step()
        assert controller.marks == 0
        assert target.runs == 0
        assert runtime.step_index == 0
    finally:
        runtime.close()


def test_a_kept_rollback_failure_stops_an_idle_write() -> None:
    runtime = _make(
        first=Refuses(), second=Breaks(ConfigurationError("the handler refused"))
    )
    try:
        runtime.request(SetParameter("strategy.first", "amount", 9))
        runtime.request(SetParameter("strategy.second", "level", 3))
        with pytest.raises(TrialRollbackError) as raised:
            runtime.step()
        kept = raised.value
        with pytest.raises(TrialRollbackError) as again:
            runtime.root.strategy.second.level = 4
        assert again.value is kept
        assert runtime.root.strategy.second.level == 1
    finally:
        runtime.close()


def test_a_rejection_restores_the_streams_a_handler_consumed() -> None:
    error = ConfigurationError("refused after drawing")
    runtime = _make(first=DrawsOnHandler(error))
    target = runtime.root.strategy.first
    try:
        before = runtime.streams.export_state()
        runtime.request(SetParameter("strategy.first", "value", 2))
        with pytest.raises(ReplacementRejectedError):
            runtime.step()
        assert (target.value, target.last_draw) == (1, 0.0)
        assert runtime.streams.export_state() == before
    finally:
        runtime.close()


def test_an_idle_setter_that_draws_matches_a_requested_change() -> None:
    idle = _make(first=Draws())
    requested = _make(first=Draws())
    try:
        for runtime in (idle, requested):
            assert runtime.step() is StepStatus.ADVANCED
        idle.root.strategy.first.value = 5
        requested.request(SetParameter("strategy.first", "value", 5))
        assert idle.step() is StepStatus.ADVANCED
        assert requested.step() is StepStatus.ADVANCED
        assert idle.streams.export_state() == requested.streams.export_state()
        assert (
            idle.root.strategy.first.value == requested.root.strategy.first.value == 5
        )
        assert (
            idle.root.strategy.first.draws == requested.root.strategy.first.draws == 1
        )
    finally:
        for runtime in (idle, requested):
            runtime.close()


def test_the_observation_collections_are_read_only() -> None:
    controller = Scripted()
    runtime = _make()
    runtime.add_controller(controller)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        published = (
            runtime.published.population,
            runtime.published.archive,
            runtime.published.pareto_archive,
        )
        sizes = [len(item) for item in published]
        assert sizes[1] > 0 and sizes[2] > 0
        assert runtime.step() is StepStatus.ADVANCED
        observed = controller.observations[0]
        views = (observed.population, observed.archive, observed.pareto_archive)
        assert len({id(view) for view in views}) == 3
        for view, source, size in zip(views, published, sizes, strict=True):
            assert len(view) == size
            assert (
                view.get_array("id").tolist() == source.get_array("id")[:size].tolist()
            )
            for name in ("clear", "append", "extend", "update_array", "add", "delete"):
                with pytest.raises(AttributeError):
                    getattr(view, name)
            with pytest.raises(AttributeError):
                view.add_columns([])
            with pytest.raises(AttributeError):
                view.drop_columns([])
            with pytest.raises(AttributeError):
                view.atol = 1.0
            array = view.get_array("f")
            assert not array.flags.writeable
            with pytest.raises(ValueError):
                array.setflags(write=True)
            for reachable in (array.view(), np.asarray(array), array.reshape(-1)):
                with pytest.raises(ValueError):
                    reachable.setflags(write=True)
            base: Any = array.base
            while isinstance(base, np.ndarray):
                with pytest.raises(ValueError):
                    base.setflags(write=True)
                base = base.base
            assert not np.asarray(view.candidate_ids).flags.writeable
        archive = views[1].get_array("f")
        with pytest.raises(ValueError):
            archive[0] = 1.0
        assert [len(item) for item in published] == sizes
        assert published[1].get_array("f").tolist() == views[1].get_array("f").tolist()
    finally:
        runtime.close()


# ------------------------------------------------------- idle writes: the rows


class RequestsOnHandler(Component):
    """Hold a write and a request from its handler, then refuse the change."""

    def __init__(self, target: Component, holder: list[Any], error: BaseException):
        self.value = 1
        self.target = target
        self.holder = holder
        self.error = error

    @updates("value")
    def _value(self, value: int) -> None:
        self.target.value = value
        self.holder[0].request(SetParameter("strategy.second", "scale", 4.0))
        raise self.error


class Grouped(Component):
    """Keep a range consistent through one handler."""

    def __init__(self, lo: int = 1, hi: int = 2) -> None:
        self.lo = lo
        self.hi = hi

    @updates("lo", "hi")
    def _range(self, lo: int, hi: int) -> None:
        if lo >= hi:
            raise ConfigurationError(
                "inverted range",
                diagnostics=(
                    Diagnostic(
                        severity=Severity.ERROR,
                        code="inverted_range",
                        message="lo must be below hi",
                        path=Position.root(),
                    ),
                ),
            )
        self.lo = lo
        self.hi = hi


def test_a_grouped_handler_receives_both_names_in_one_call() -> None:
    runtime = _make(first=Grouped())
    target = runtime.root.strategy.first
    try:
        target.set_params(lo=10, hi=20)
        assert (target.lo, target.hi) == (10, 20)
        assert _described(runtime, target)["lo"] == 10
    finally:
        runtime.close()


def test_an_idle_assignment_of_one_name_of_a_group_rejects_with_a_hint() -> None:
    runtime = _make(first=Grouped())
    target = runtime.root.strategy.first
    fingerprint = _fingerprint(runtime)
    try:
        with pytest.raises(ReplacementRejectedError) as raised:
            target.lo = 10
        assert (target.lo, target.hi) == (1, 2)
        assert _fingerprint(runtime) == fingerprint
        diagnostics = raised.value.diagnostics
        incomplete = [d for d in diagnostics if d.code == "parameter_group_incomplete"]
        assert len(incomplete) == 1
        assert "'hi'" in incomplete[0].resolutions[0]
        assert "set_params" in incomplete[0].resolutions[0]
    finally:
        runtime.close()


def test_a_failing_idle_handler_drops_what_it_held_and_requested() -> None:
    counter = Counter()
    holder: list[Any] = []
    error = ConfigurationError("refused")
    runtime = _make(first=RequestsOnHandler(counter, holder, error))
    holder.append(runtime)
    try:
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.root.strategy.first.value = 5
        assert raised.value.__cause__ is error
        assert counter.value == 0
        assert not runtime.held_writes
        assert runtime.step() is StepStatus.ADVANCED
        assert counter.value == 0
        assert runtime.root.strategy.second.scale == 1.0
    finally:
        runtime.close()


def test_a_write_an_idle_handler_makes_is_held_for_the_next_commit_point() -> None:
    counter = Counter()
    runtime = _make(first=Relays(counter))
    relay = runtime.root.strategy.first
    try:
        relay.set_params(level=4)
        assert (relay.level, counter.value) == (4, 0)
        assert len(runtime.held_writes) == 1
        assert runtime.step() is StepStatus.ADVANCED
        assert counter.value == 4
        assert not runtime.held_writes
    finally:
        runtime.close()


def test_closing_from_a_successful_idle_write_reports_the_close() -> None:
    holder: list[Any] = []
    runtime = _make(first=Closer(holder))
    holder.append(runtime)
    target = runtime.root.strategy.first
    try:
        with pytest.raises(ConfigurationError) as raised:
            target.value = 5
        assert raised.value.code == "runtime_closed"
        assert runtime.closed
        assert target.value == 0
    finally:
        runtime.close()


def test_a_close_and_a_failing_rollback_from_an_idle_write() -> None:
    @runtime_parameters("amount")
    class ClosesAndRefuses(Component):
        """Close the run and refuse to be put back."""

        def __init__(self) -> None:
            self._amount = 2
            self.holder: list[Any] = []

        @property
        def amount(self) -> int:
            return self._amount

        @amount.setter
        def amount(self, value: int) -> None:
            if value == 2:
                raise ValueError("the setter refused the old value")
            self._amount = value
            if value == 9:
                self.holder[0].close()

    target = ClosesAndRefuses()
    runtime = _make(first=target)
    target.holder.append(runtime)
    try:
        with pytest.raises(TrialRollbackError) as raised:
            target.amount = 9
        assert raised.value.trial_error is None
        assert isinstance(raised.value.__cause__, ValueError)
        assert runtime.closed
        with pytest.raises(ConfigurationError) as refused:
            runtime.step()
        assert refused.value.code == "runtime_closed"
    finally:
        runtime.close()


def test_a_finished_run_still_commits_an_idle_write() -> None:
    runtime = _make(hard_max_fe=0)
    tuned = runtime.root.strategy.first
    try:
        assert runtime.step() is StepStatus.FINISHED
        tuned.scale = 3.0
        assert tuned.scale == 3.0
        assert _described(runtime, tuned)["scale"] == 3.0
    finally:
        runtime.close()


def test_an_idle_write_drops_the_held_change_of_the_same_name() -> None:
    runtime = _make(first=Handled(), evaluator=Held())
    handled = runtime.root.strategy.first
    try:
        assert _settle(runtime) is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.WAITING
        handled.level = 5
        assert handled.level == 1
        assert len(runtime.held_writes) == 1
        assert _settle(runtime) is StepStatus.ADVANCED
        assert len(runtime.held_writes) == 1
        handled.level = 7
        assert (handled.level, handled.doubled) == (7, 14)
        assert not runtime.held_writes
        assert _settle(runtime) is StepStatus.ADVANCED
        assert handled.level == 7
    finally:
        runtime.close()


def test_an_idle_write_drops_a_superseded_held_deletion() -> None:
    runtime = _make(first=Tuned(), evaluator=Held())
    tuned = runtime.root.strategy.first
    try:
        assert _settle(runtime) is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.WAITING
        del tuned.scale
        assert tuned.scale == 1.0
        assert len(runtime.held_writes) == 1
        assert _settle(runtime) is StepStatus.ADVANCED
        tuned.scale = 4.0
        assert tuned.scale == 4.0
        assert not runtime.held_writes
        assert _settle(runtime) is StepStatus.ADVANCED
        assert tuned.scale == 4.0
    finally:
        runtime.close()


def test_a_closed_run_leaves_a_plain_attribute_write() -> None:
    runtime = _make()
    tuned = runtime.root.strategy.first
    runtime.close()
    tuned.scale = 9.0
    assert tuned.scale == 9.0


def test_an_idle_set_params_with_no_names_does_nothing() -> None:
    runtime = _make(first=Handled())
    handled = runtime.root.strategy.first
    try:
        handled.set_params()
        assert handled.runs == 0
    finally:
        runtime.close()
    fatal = _make(first=Handled(), evaluator=Malformed())
    try:
        assert fatal.step() is StepStatus.WAITING
        with pytest.raises(EvaluationFatalError):
            fatal.step()
        with pytest.raises(EvaluationFatalError):
            fatal.root.strategy.first.set_params()
        assert fatal.root.strategy.first.runs == 0
    finally:
        fatal.close()


def test_a_step_from_an_idle_setter_is_refused() -> None:
    holder: list[Any] = []
    seen: list[str | None] = []

    class Reenters(Component):
        """Call ``step()`` from its handler."""

        def __init__(self) -> None:
            self.value = 1
            self.holder = holder

        @updates("value")
        def _value(self, value: int) -> None:
            try:
                self.holder[0].step()
            except ConfigurationError as error:
                seen.append(error.code)
                raise error

    runtime = _make(first=Reenters())
    holder.append(runtime)
    try:
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.root.strategy.first.value = 5
        assert seen == ["runtime_reentered"]
        cause = raised.value.__cause__
        assert isinstance(cause, ConfigurationError)
        assert cause.code == "runtime_reentered"
        assert runtime.root.strategy.first.value == 1
        assert runtime.step_index == 0
    finally:
        runtime.close()


def test_registering_a_controller_from_an_idle_setter_is_refused() -> None:
    holder: list[Any] = []
    seen: list[str] = []

    class Registers(Component):
        """Register a controller from its handler."""

        def __init__(self) -> None:
            self.value = 1
            self.holder = holder

        @updates("value")
        def _value(self, value: int) -> None:
            try:
                self.holder[0].add_controller(Scripted())
            except ValidationError:
                seen.append("refused")
                raise

    runtime = _make(first=Registers())
    holder.append(runtime)
    try:
        with pytest.raises(ValidationError):
            runtime.root.strategy.first.value = 5
        assert seen == ["refused"]
        assert runtime.root.strategy.first.value == 1
    finally:
        runtime.close()


def test_a_request_an_idle_setter_makes_is_later_than_the_write() -> None:
    holder: list[Any] = []

    @runtime_parameters("value")
    class Requests(Component):
        """Request another value while its own value is assigned."""

        def __init__(self) -> None:
            self._value = 1

        @property
        def value(self) -> int:
            return self._value

        @value.setter
        def value(self, value: int) -> None:
            self._value = int(value)
            if value == 5 and holder:
                holder[0].request(SetParameter("strategy.first", "value", 7))

    runtime = _make(first=Requests())
    holder.append(runtime)
    try:
        runtime.root.strategy.first.value = 5
        assert runtime.root.strategy.first.value == 5
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.root.strategy.first.value == 7
    finally:
        runtime.close()


def test_an_idle_write_keeps_the_requests_its_setter_makes() -> None:
    holder: list[Any] = []

    @runtime_parameters("value")
    class Requests(Component):
        """Request another value while its own value is assigned."""

        def __init__(self) -> None:
            self._value = 1

        @property
        def value(self) -> int:
            return self._value

        @value.setter
        def value(self, value: int) -> None:
            self._value = int(value)
            if value == 5 and holder:
                holder[0].request(SetParameter("strategy.first", "value", 7))

    runtime = _make(first=Requests())
    holder.append(runtime)
    try:
        runtime.request(SetParameter("strategy.first", "value", 9))
        runtime.root.strategy.first.value = 5
        assert runtime.root.strategy.first.value == 5
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.root.strategy.first.value == 7
    finally:
        runtime.close()


def test_a_variable_an_idle_setter_requests_twice_reaches_the_later_value() -> None:
    holder: list[Any] = []

    @runtime_parameters("value")
    class Requests(Component):
        """Request two values while its own value is assigned."""

        def __init__(self) -> None:
            self._value = 1

        @property
        def value(self) -> int:
            return self._value

        @value.setter
        def value(self, value: int) -> None:
            self._value = int(value)
            if value == 5 and holder:
                holder[0].request(SetParameter("strategy.first", "value", 7))
                holder[0].request(SetParameter("strategy.first", "value", 8))

    runtime = _make(first=Requests())
    holder.append(runtime)
    try:
        runtime.root.strategy.first.value = 5
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.root.strategy.first.value == 8
    finally:
        runtime.close()


def test_a_direct_idle_set_params_survives_the_next_step() -> None:
    runtime = _make(first=Handled())
    target = runtime.root.strategy.first
    try:
        target.gain = 3.0
        target.set_params(level=5)
        assert (target.level, target.doubled, target.runs) == (5, 10, 1)
        assert _described(runtime, target)["level"] == 5
        assert runtime.step() is StepStatus.ADVANCED
        assert (target.gain, target.level, target.doubled, target.runs) == (
            3.0,
            5,
            10,
            1,
        )
        assert _described(runtime, target)["level"] == 5
    finally:
        runtime.close()


def test_an_equal_float_is_a_no_op() -> None:
    traced = Traced()
    runtime = _make(first=traced)
    try:
        traced.weight = float(len([0]))
        assert traced.received == []
        assert traced.weight == 1.0
    finally:
        runtime.close()


def test_an_idle_custom_set_params_is_held_by_the_runtime_mark() -> None:
    traced = Traced()
    runtime = _make(first=traced)
    try:
        traced.set_params(value=2)
        assert traced.value == 2
        assert traced.received == [{"value": 2}, {"value": 2}]
        assert not runtime.held_writes
    finally:
        runtime.close()


# ------------------------------------------------------------ close boundaries


def test_a_close_in_one_setter_skips_the_following_handler() -> None:
    holder: list[Any] = []
    later: list[int] = []

    @runtime_parameters("first")
    class Closes(Component):
        """Close the run from a setter, and record the handler that follows."""

        def __init__(self) -> None:
            self._first = 0
            self.second = 0

        @property
        def first(self) -> int:
            return self._first

        @first.setter
        def first(self, value: int) -> None:
            self._first = value
            if value:
                holder[0].close()

        @updates("second")
        def later(self, second: int) -> None:
            later.append(second)
            self.second = second

    target = Closes()
    runtime = _make(first=target)
    holder.append(runtime)
    try:
        runtime.request(SetParameter("strategy.first", "first", 1))
        runtime.request(SetParameter("strategy.first", "second", 2))
        with pytest.raises(ConfigurationError) as raised:
            runtime.step()
        assert raised.value.code == "runtime_closed"
        assert runtime.closed and runtime.step_index == 0
        assert (target.first, target.second, later) == (0, 0, [])
    finally:
        runtime.close()


def test_a_close_from_iter_stops_before_the_first_pull() -> None:
    runtime = _make()
    pulled: list[bool] = []

    class Commands:
        def __iter__(self) -> Any:
            runtime.close()
            return self

        def __next__(self) -> Any:
            pulled.append(True)
            raise StopIteration

    class Controller:
        def decide(self, observation: Any) -> Any:
            return Commands()

    runtime.add_controller(Controller())
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ConfigurationError) as raised:
            runtime.step()
        assert raised.value.code == "runtime_closed"
        assert pulled == []
    finally:
        runtime.close()


def test_a_close_during_iterable_exhaustion_stops_before_the_trial() -> None:
    runtime = _make()

    class Controller:
        def decide(self, observation: Any) -> Any:
            def commands() -> Any:
                runtime.close()
                return
                yield

            return commands()

    runtime.add_controller(Controller())
    try:
        assert runtime.step() is StepStatus.ADVANCED
        before = len(runtime.root.strategy.samples)
        with pytest.raises(ConfigurationError) as raised:
            runtime.step()
        assert raised.value.code == "runtime_closed"
        assert len(runtime.root.strategy.samples) == before
    finally:
        runtime.close()


def test_a_close_from_a_second_iter_never_reaches_it() -> None:
    runtime = _make()
    pulled: list[bool] = []

    class Commands:
        calls = 0

        def __iter__(self) -> Any:
            self.calls += 1
            if self.calls == 2:
                runtime.close()
            return self

        def __next__(self) -> Any:
            assert not pulled
            pulled.append(True)
            raise StopIteration

    class Controller:
        def decide(self, observation: Any) -> Any:
            return Commands()

    runtime.add_controller(Controller())
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert not runtime.closed
        assert pulled == [True]
    finally:
        runtime.close()


def test_a_typeerror_from_a_user_iter_is_the_original_exception() -> None:
    error = TypeError("iterator implementation refused")
    runtime = _make()

    class BrokenIterable:
        def __iter__(self) -> Any:
            raise error

    class Controller:
        def decide(self, observation: Any) -> Any:
            return BrokenIterable()

    runtime.add_controller(Controller())
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(TypeError) as raised:
            runtime.step()
        assert raised.value is error
    finally:
        runtime.close()


def test_a_step_from_a_logged_rollback_setter_is_refused() -> None:
    class Writing(Drawer):
        """Write its own property from its role, and call step() when restored."""

        def __init__(self) -> None:
            self._value = 0
            self.holder: list[Any] = []

        @property
        def value(self) -> int:
            return self._value

        @value.setter
        def value(self, value: int) -> None:
            self._value = int(value)
            if self.holder:
                self.holder[0].step()

        def fill(self, candidates: Population) -> None:
            self.value = 7
            super().fill(candidates)

    writer = Writing()
    node = Node()
    node.generator = writer
    runtime = _Runtime(ScriptedOptimizer(node), _problem(), Malformed(), seed=11)
    try:
        assert runtime.step() is StepStatus.WAITING
        writer.holder.append(runtime)
        with pytest.raises(EvaluationProtocolError):
            runtime.ledger.poll(wait=False)
        with pytest.raises(TrialRollbackError) as raised:
            runtime.step()
        cause = raised.value.__cause__
        assert isinstance(cause, ConfigurationError)
        assert cause.code == "runtime_reentered"
    finally:
        runtime.close()


# ------------------------------------------------------------- no getters


def test_a_commit_point_reads_no_getter_for_its_own_decisions() -> None:
    reads: list[str] = []

    @runtime_parameters("value")
    class Property(Component):
        """Serve its value through a property, and count the reads."""

        def __init__(self) -> None:
            self._value = 1

        @property
        def value(self) -> int:
            reads.append("value")
            return self._value

        @value.setter
        def value(self, value: int) -> None:
            self._value = int(value)

    runtime = _make(first=Property(), second=Tuned())
    target = runtime.root.strategy.first
    try:
        target.value = 2
        assert reads == ["value"]
        reads.clear()
        runtime.request(SetParameter("strategy.first", "value", 3))
        runtime.request(SetParameter("strategy.second", "derived", 8.0))
        with pytest.raises(ReplacementRejectedError):
            runtime.step()
        assert reads == []
        runtime.request(SetParameter("strategy.first", "value", 4))
        assert runtime.step() is StepStatus.ADVANCED
        assert reads == ["value"]
        assert target.value == 4
    finally:
        runtime.close()


def test_a_rejected_property_change_reports_no_previous_value() -> None:
    @runtime_parameters("value")
    class Property(Component):
        """Serve its value through a property."""

        def __init__(self) -> None:
            self._value = 1

        @property
        def value(self) -> int:
            return self._value

        @value.setter
        def value(self, value: int) -> None:
            self._value = int(value)

    runtime = _make(first=Property())
    try:
        runtime.request(SetParameter("strategy.first", "value", 9))
        runtime.request(SetParameter("strategy.second", "derived", 8))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        change = next(c for c in raised.value.changes if c.name == "value")
        assert change.previous is MISSING
    finally:
        runtime.close()


# ------------------------------------------------------ published observations


def test_the_observation_arrays_are_backed_by_immutable_bytes() -> None:
    controller = Scripted()
    runtime = _make()
    runtime.add_controller(controller)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        published = runtime.published.archive.get_array("f").copy()
        assert runtime.step() is StepStatus.ADVANCED
        array = controller.observations[0].archive.get_array("f")
        owner: Any = array
        while isinstance(owner, np.ndarray):
            with pytest.raises(ValueError):
                owner.setflags(write=True)
            owner = owner.base
        assert isinstance(owner, bytes)
        with pytest.raises(ValueError):
            array.setflags(write=True)
        with pytest.raises(ValueError):
            array[0] = 999.0
        np.testing.assert_array_equal(array, published)
        np.testing.assert_array_equal(
            runtime.published.archive.get_array("f")[: len(published)], published
        )
    finally:
        runtime.close()


# ------------------------------------------------------------- structural


def test_a_cyclic_candidate_holding_a_component_is_structural() -> None:
    runtime = _make(first=Handled())
    try:
        cyclic: list[Any] = []
        cyclic.extend((cyclic, Tuned()))
        runtime.request(SetParameter("strategy.first", "level", cyclic))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert _codes(raised.value) == ["parameter_change_structural"]
    finally:
        runtime.close()


def test_a_structured_object_array_cannot_hide_a_component() -> None:
    runtime = _make()
    try:
        value = np.empty(1, dtype=[("hidden", object)])
        value["hidden"][0] = Tuned()
        runtime.request(SetParameter("strategy.second", "scale", value))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert _codes(raised.value) == ["parameter_change_structural"]
    finally:
        runtime.close()


# ------------------------------------------------------- controllers and sets


def test_a_new_registration_does_not_make_controllers_decide_twice() -> None:
    runtime = _make(fail_on=(2,))
    first = Scripted()
    runtime.add_controller(first)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(RuntimeError, match="refused"):
            runtime.step()
        assert first.marks == 1
        runtime.add_controller(Scripted())
        assert runtime.step() is StepStatus.ADVANCED
        assert first.marks == 1
    finally:
        runtime.close()


def test_a_set_params_from_a_controller_joins_its_commit_point() -> None:
    class Controller:
        def decide(self, observation: Any) -> list[Any]:
            runtime.root.strategy.first.set_params(level=4)
            return []

    runtime = _make(first=Handled())
    runtime.add_controller(Controller())
    target = runtime.root.strategy.first
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert (target.level, target.doubled, target.runs) == (4, 8, 1)
        assert _described(runtime, target)["level"] == 4
    finally:
        runtime.close()


def test_a_controller_set_params_that_names_the_value_in_effect_is_a_no_op() -> None:
    class Controller:
        def decide(self, observation: Any) -> list[Any]:
            runtime.root.strategy.first.set_params(level=1)
            return []

    runtime = _make(first=Handled())
    runtime.add_controller(Controller())
    target = runtime.root.strategy.first
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert target.runs == 0
    finally:
        runtime.close()


def test_a_set_params_from_a_role_event_is_held() -> None:
    runtime = _make(first=Handled())
    handled = runtime.root.strategy.first
    written: list[int] = []

    def handler(event: Any) -> None:
        if not written and event.phase == "after" and event.method == "initialize":
            handled.set_params(level=5)
            written.append(handled.level)

    runtime.hooks.subscribe(handler, role="optimization")
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert written == [1]
        assert (handled.level, handled.doubled, handled.runs) == (1, 2, 0)
        assert runtime.step() is StepStatus.ADVANCED
        assert (handled.level, handled.doubled, handled.runs) == (5, 10, 1)
    finally:
        runtime.close()


def test_group_provenance_excludes_an_elided_change() -> None:
    runtime = _make(first=Custom())
    runtime.add_controller(Scripted(SetParameter("strategy.first", "value", 1)))
    runtime.add_controller(Scripted(SetParameter("strategy.first", "other", 3)))
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.source == "controller 1 (Scripted)"
    finally:
        runtime.close()


def test_a_close_in_the_first_of_two_setters_skips_the_second() -> None:
    holder: list[Any] = []

    @runtime_parameters("first", "second")
    class Closes(Component):
        """Close the run from its first setter."""

        def __init__(self) -> None:
            self._first = 0
            self._second = 0

        @property
        def first(self) -> int:
            return self._first

        @first.setter
        def first(self, value: int) -> None:
            self._first = int(value)
            holder[0].close()

        @property
        def second(self) -> int:
            return self._second

        @second.setter
        def second(self, value: int) -> None:
            calls.append("second")
            self._second = int(value)

    calls: list[str] = []
    target = Closes()
    runtime = _make(first=target)
    holder.append(runtime)
    try:
        with pytest.raises(ConfigurationError) as raised:
            target.set_params(first=1, second=2)
        assert raised.value.code == "runtime_closed"
        assert runtime.closed
        assert (target.second, calls) == (0, [])
    finally:
        runtime.close()


def test_a_close_and_a_failing_trial_rollback_keeps_the_rollback_error() -> None:
    class Writer(Drawer):
        """Close the run and refuse to be put back from its own role."""

        def __init__(self) -> None:
            self._amount = 2
            self.holder: list[Any] = []

        @property
        def amount(self) -> int:
            return self._amount

        @amount.setter
        def amount(self, value: int) -> None:
            if value == 2:
                raise ValueError("the setter refused the old value")
            self._amount = value
            if self.holder:
                self.holder[0].close()

        def fill(self, candidates: Population) -> None:
            self.amount = 9
            raise RuntimeError("the child refused")

    writer = Writer()
    node = Node()
    node.generator = writer
    runtime = _Runtime(ScriptedOptimizer(node), _problem(), SerialEvaluator(), seed=11)
    writer.holder.append(runtime)
    try:
        with pytest.raises(TrialRollbackError) as raised:
            runtime.step()
        assert raised.value.trial_error is None
        assert runtime.closed
    finally:
        runtime.close()


def test_a_value_of_another_simple_type_is_a_change() -> None:
    runtime = _make(first=Tuned(scale=1))
    tuned = runtime.root.strategy.first
    try:
        tuned.scale = True
        assert tuned.scale is True
        assert _described(runtime, tuned)["scale"] is True
    finally:
        runtime.close()


def test_an_idle_failure_keeps_a_request_that_existed_before_it() -> None:
    error = ConfigurationError("refused")
    runtime = _make(first=Breaks(error))
    try:
        runtime.request(SetParameter("strategy.second", "scale", 3.0))
        with pytest.raises(ReplacementRejectedError):
            runtime.root.strategy.first.level = 5
        assert runtime.root.strategy.second.scale == 1.0
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.root.strategy.second.scale == 3.0
    finally:
        runtime.close()


def test_a_grouped_handler_failure_with_every_name_gets_no_group_hint() -> None:
    runtime = _make(first=Grouped())
    target = runtime.root.strategy.first
    try:
        with pytest.raises(ReplacementRejectedError) as raised:
            target.set_params(lo=10, hi=2)
        codes = [d.code for d in raised.value.diagnostics]
        assert "parameter_group_incomplete" not in codes
        assert (target.lo, target.hi) == (1, 2)
    finally:
        runtime.close()


def test_a_failing_idle_rollback_is_fatal() -> None:
    error = ConfigurationError("the handler refused")

    @runtime_parameters("amount")
    class Refusing(Component):
        """Refuse to be put back to the value it starts from."""

        def __init__(self) -> None:
            self._amount = 2
            self.value = 1

        @property
        def amount(self) -> int:
            return self._amount

        @amount.setter
        def amount(self, value: int) -> None:
            if value == 2:
                raise ValueError("the setter refused the old value")
            self._amount = value

        @updates("value")
        def _value(self, value: int) -> None:
            self.value = value
            raise error

    runtime = _make(first=Refusing())
    target = runtime.root.strategy.first
    try:
        with pytest.raises(TrialRollbackError) as raised:
            target.set_params(amount=9, value=2)
        assert raised.value.trial_error is error
        assert runtime.fatal
        with pytest.raises(TrialRollbackError):
            target.set_params(amount=9, value=2)
    finally:
        runtime.close()


# ------------------------------------ requests, controller failures, readiness


def test_a_request_from_a_controller_joins_the_running_commit_point() -> None:
    class Controller:
        def decide(self, observation: Any) -> list[Any]:
            runtime.request(SetParameter("strategy.first", "scale", 5.0))
            return []

    runtime = _make()
    runtime.add_controller(Controller())
    target = runtime.root.strategy.first
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert target.scale == 5.0
        assert runtime.step_index == 2
    finally:
        runtime.close()


def test_a_configuration_error_from_a_controller_is_wrapped_with_its_changes() -> None:
    error = ConfigurationError("the controller refused")

    class Controller:
        def decide(self, observation: Any) -> list[Any]:
            runtime.request(SetParameter("strategy.first", "scale", 5.0))
            raise error

    runtime = _make()
    runtime.add_controller(Controller())
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.__cause__ is error
        assert [change.name for change in raised.value.changes] == ["scale"]
        assert raised.value.changes[0].source == "controller 0 (Controller)"
        assert raised.value.source == "controller 0 (Controller)"
        assert runtime.root.strategy.first.scale == 1.0
        assert runtime.step_index == 1
    finally:
        runtime.close()


def test_a_write_while_a_fatal_trial_waits_is_held_and_the_step_raises() -> None:
    runtime = _make(first=Handled(), evaluator=Malformed())
    target = runtime.root.strategy.first
    try:
        assert runtime.step() is StepStatus.WAITING
        with pytest.raises(EvaluationProtocolError):
            runtime.ledger.poll(wait=False)
        target.level = 5
        assert (target.level, target.runs) == (1, 0)
        assert len(runtime.held_writes) == 1
        with pytest.raises(EvaluationFatalError):
            runtime.step()
        assert runtime.fatal
        assert target.runs == 0
    finally:
        runtime.close()


def test_a_request_after_close_and_on_a_fatal_run_is_refused() -> None:
    runtime = _make()
    try:
        runtime.close()
        with pytest.raises(ConfigurationError) as raised:
            runtime.request(SetParameter("strategy.first", "scale", 2.0))
        assert raised.value.code == "runtime_closed"
        assert not runtime._pending
    finally:
        runtime.close()
    fatal = _make(first=Tuned(), evaluator=Malformed())
    try:
        assert fatal.step() is StepStatus.WAITING
        with pytest.raises(EvaluationFatalError):
            fatal.step()
        with pytest.raises(EvaluationFatalError):
            fatal.request(SetParameter("strategy.first", "scale", 2.0))
        assert fatal.root.strategy.first.scale == 1.0
    finally:
        fatal.close()


def test_a_request_on_a_finished_run_is_kept_and_never_applied() -> None:
    runtime = _make(hard_max_fe=0)
    tuned = runtime.root.strategy.first
    try:
        assert runtime.step() is StepStatus.FINISHED
        runtime.request(SetParameter("strategy.first", "scale", 4.0))
        assert len(runtime._pending) == 1
        assert runtime.step() is StepStatus.FINISHED
        assert tuned.scale == 1.0
    finally:
        runtime.close()


# ------------------------------------------------- further commit point cases


def test_a_numpy_scalar_of_the_same_dtype_is_a_no_op() -> None:
    traced = Traced()
    runtime = _make(first=traced)
    try:
        traced.count = np.float64(1.0)
        assert traced.received == []
        traced.count = np.float32(1.0)
        assert traced.received == [{"count": np.float32(1.0)}]
    finally:
        runtime.close()


def test_a_dict_key_holding_a_component_is_structural() -> None:
    runtime = _make(first=Tuned())
    try:
        value = {Tuned(): 1}
        runtime.request(SetParameter("strategy.first", "scale", value))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert _codes(raised.value) == ["parameter_change_structural"]
    finally:
        runtime.close()


def test_the_observation_get_and_columns_are_read_only() -> None:
    controller = Scripted()
    runtime = _make()
    runtime.add_controller(controller)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        published = runtime.published.archive.get_array("f").copy()
        assert runtime.step() is StepStatus.ADVANCED
        archive = controller.observations[0].archive
        for array in (archive.get("f"), archive.columns["f"]):
            assert isinstance(array, np.ndarray)
            assert not array.flags.writeable
            with pytest.raises(ValueError):
                array.setflags(write=True)
            with pytest.raises(ValueError):
                array[0] = 999.0
        np.testing.assert_array_equal(
            runtime.published.archive.get_array("f")[: len(published)], published
        )
    finally:
        runtime.close()


def test_an_own_role_set_params_is_not_held() -> None:
    @runtime_parameters("amount")
    class Writer(Drawer):
        """Change itself through set_params from its own role."""

        def __init__(self) -> None:
            self._amount = 2

        @property
        def amount(self) -> int:
            return self._amount

        @amount.setter
        def amount(self, value: int) -> None:
            self._amount = int(value)

        def fill(self, candidates: Population) -> None:
            self.set_params(amount=9)
            super().fill(candidates)

    writer = Writer()
    node = Node()
    node.generator = writer
    runtime = _Runtime(ScriptedOptimizer(node), _problem(), SerialEvaluator(), seed=11)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert writer.amount == 9
        assert not runtime.held_writes
    finally:
        runtime.close()


class Sometimes(Component):
    """Refuse one value from its handler, and record the calls."""

    def __init__(self, refuse: int) -> None:
        self.level = 1
        self.refuse = refuse
        self.runs = 0

    @updates("level")
    def _level(self, level: int) -> None:
        self.runs += 1
        if level == self.refuse:
            raise ConfigurationError("refused")
        self.level = level


def test_a_failing_idle_write_keeps_the_held_change_of_the_same_name() -> None:
    runtime = _make(first=Sometimes(refuse=7), evaluator=Held())
    target = runtime.root.strategy.first
    try:
        assert _settle(runtime) is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.WAITING
        target.level = 5
        assert len(runtime.held_writes) == 1
        assert _settle(runtime) is StepStatus.ADVANCED
        with pytest.raises(ReplacementRejectedError):
            target.level = 7
        assert target.level == 1
        assert len(runtime.held_writes) == 1
        assert _settle(runtime) is StepStatus.ADVANCED
        assert target.level == 5
    finally:
        runtime.close()


def test_a_no_op_idle_write_still_drops_the_held_change_of_the_same_name() -> None:
    runtime = _make(first=Sometimes(refuse=7), evaluator=Held())
    target = runtime.root.strategy.first
    try:
        assert _settle(runtime) is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.WAITING
        target.level = 5
        assert len(runtime.held_writes) == 1
        assert _settle(runtime) is StepStatus.ADVANCED
        target.level = 1
        assert target.level == 1
        assert not runtime.held_writes
        assert _settle(runtime) is StepStatus.ADVANCED
        assert target.level == 1
    finally:
        runtime.close()


def test_a_controller_set_params_that_is_invalid_names_the_controller() -> None:
    class Controller:
        def decide(self, observation: Any) -> list[Any]:
            runtime.root.strategy.first.set_params(derived=2.0)
            return []

    runtime = _make()
    runtime.add_controller(Controller())
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.changes[0].source == "controller 0 (Controller)"
        assert raised.value.source == "controller 0 (Controller)"
    finally:
        runtime.close()


def test_a_handler_failure_keeps_its_own_diagnostics_first() -> None:
    runtime = _make(first=Grouped())
    target = runtime.root.strategy.first
    try:
        with pytest.raises(ReplacementRejectedError) as raised:
            target.lo = 10
        assert [d.code for d in raised.value.diagnostics] == [
            "inverted_range",
            "parameter_group_incomplete",
        ]
    finally:
        runtime.close()


def test_a_failing_idle_rollback_still_restores_the_streams() -> None:
    error = ConfigurationError("the handler refused")

    @runtime_parameters("amount")
    class Drawing(Component):
        """Draw, refuse the value, and refuse to be put back."""

        def __init__(self) -> None:
            self._amount = 2
            self.value = 1

        @property
        def amount(self) -> int:
            return self._amount

        @amount.setter
        def amount(self, value: int) -> None:
            if value == 2:
                raise ValueError("the setter refused the old value")
            self._amount = value

        @updates("value")
        def _value(self, value: int) -> None:
            self.value = value
            self.last_draw = float(self.rng.random())
            raise error

    runtime = _make(first=Drawing())
    target = runtime.root.strategy.first
    try:
        before = runtime.streams.export_state()
        with pytest.raises(TrialRollbackError) as raised:
            target.set_params(amount=9, value=2)
        assert raised.value.trial_error is error
        assert runtime.fatal
        assert runtime.streams.export_state() == before
    finally:
        runtime.close()


def test_a_failing_trial_rollback_still_restores_the_streams() -> None:
    runtime = _make(
        first=Refuses(),
        second=DrawsOnHandler(ConfigurationError("the handler refused")),
    )
    try:
        runtime.request(SetParameter("strategy.first", "amount", 9))
        runtime.request(SetParameter("strategy.second", "value", 3))
        before = runtime.streams.export_state()
        with pytest.raises(TrialRollbackError):
            runtime.step()
        assert runtime.fatal
        assert runtime.streams.export_state() == before
    finally:
        runtime.close()


def test_a_slot_backed_name_reports_its_stored_value() -> None:
    @runtime_parameters("value")
    class Slotted(Component):
        """Keep its value in a slot."""

        __slots__ = ("value",)

        def __init__(self) -> None:
            self.value = 3

    runtime = _make(first=Slotted())
    try:
        runtime.request(SetParameter("strategy.first", "value", 8))
        runtime.request(SetParameter("strategy.second", "derived", 8))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        change = next(c for c in raised.value.changes if c.name == "value")
        assert change.previous == 3
    finally:
        runtime.close()


def test_the_arrival_order_of_a_waiting_request_and_a_held_write() -> None:
    for held_first in (False, True):
        runtime = _make(first=Tuned(), evaluator=Held())
        target = runtime.root.strategy.first
        try:
            assert _settle(runtime) is StepStatus.ADVANCED
            assert runtime.step() is StepStatus.WAITING
            if held_first:
                target.scale = 3.0
                runtime.request(SetParameter("strategy.first", "scale", 2.0))
                expected = 2.0
            else:
                runtime.request(SetParameter("strategy.first", "scale", 2.0))
                target.scale = 3.0
                expected = 3.0
            assert len(runtime.held_writes) == 1
            assert _settle(runtime) is StepStatus.ADVANCED
            assert _settle(runtime) is StepStatus.ADVANCED
            assert target.scale == expected
        finally:
            runtime.close()


@pytest.mark.parametrize(
    ("position", "name"),
    [("first", ""), ("", "scale")],
)
def test_a_request_with_an_empty_name_or_position_is_refused(
    position: str, name: str
) -> None:
    with pytest.raises(ValidationError):
        SetParameter(position, name, 1.0)


def test_an_idle_write_on_a_fatal_run_is_checked_before_validation() -> None:
    runtime = _make(first=Tuned(), evaluator=Malformed())
    target = runtime.root.strategy.first
    try:
        assert runtime.step() is StepStatus.WAITING
        with pytest.raises(EvaluationFatalError):
            runtime.step()
        with pytest.raises(EvaluationFatalError):
            target.derived = 99.0
        assert target.derived == 2.0
    finally:
        runtime.close()


# -------------------------------------- handlers, overrides, and containers


def test_a_handler_set_params_on_another_component_is_held() -> None:
    class Relay(Component):
        """Pass its level to another bound component through set_params."""

        def __init__(self, target: Component) -> None:
            self.level = 1
            self.target = target

        @updates("level")
        def _level(self, level: int) -> None:
            self.level = level
            self.target.set_params(level=level)

    idle_target = Handled()
    idle = _make(first=Relay(idle_target))
    try:
        idle.root.strategy.first.level = 4
        assert (idle_target.level, idle_target.runs) == (1, 0)
        assert idle.step() is StepStatus.ADVANCED
        assert (idle_target.level, idle_target.runs) == (4, 1)
    finally:
        idle.close()
    trial_target = Handled()
    trial = _make(first=Relay(trial_target))
    try:
        trial.request(SetParameter("strategy.first", "level", 5))
        assert trial.step() is StepStatus.ADVANCED
        assert (trial_target.level, trial_target.runs) == (1, 0)
        assert trial.step() is StepStatus.ADVANCED
        assert (trial_target.level, trial_target.runs) == (5, 1)
    finally:
        trial.close()


def test_a_handler_set_params_of_a_structural_value_is_rejected() -> None:
    class Relay(Component):
        """Pass a component to an attribute of another bound component."""

        def __init__(self, target: Component) -> None:
            self.level = 1
            self.target = target

        @updates("level")
        def _level(self, level: int) -> None:
            self.level = level
            self.target.set_params(slot=Tuned())

    runtime = _make(first=Relay(Holds(1)))
    holds = runtime.root.strategy.first.target
    try:
        runtime.root.strategy.first.level = 4
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert _codes(raised.value) == ["parameter_change_structural"]
        assert holds.slot == 1
    finally:
        runtime.close()


def test_a_close_in_a_setter_stops_before_an_omitted_handler_getter() -> None:
    log: list[str] = []

    @runtime_parameters("a")
    class Comp(Component):
        """Close from its setter, and log the getter a handler would read."""

        def __init__(self, holder: list[Any]) -> None:
            self._a = 0
            self.b = 0
            self._c = 10
            self.holder = holder

        @property
        def a(self) -> int:
            return self._a

        @a.setter
        def a(self, value: int) -> None:
            log.append("a.set")
            self._a = value
            if value:
                self.holder[0].close()

        @property
        def c(self) -> int:
            log.append("c.get")
            return self._c

        @updates("b", "c")
        def _bc(self, b: int, c: int) -> None:
            log.append("bc.handler")
            self.b = b

    holder: list[Any] = []
    runtime = _make(first=Comp(holder))
    holder.append(runtime)
    try:
        with pytest.raises(ConfigurationError) as raised:
            runtime.root.strategy.first.set_params(a=1, b=2)
        assert raised.value.code == "runtime_closed"
        assert "c.get" not in log
        assert "bc.handler" not in log
    finally:
        runtime.close()


def test_a_close_in_the_first_omitted_name_stops_before_the_second_getter() -> None:
    log: list[str] = []

    class Comp(Component):
        """Close from its first getter, and log the second one."""

        def __init__(self, holder: list[Any]) -> None:
            self.a = 0
            self._b = 1
            self._c = 2
            self.holder = holder

        @property
        def b(self) -> int:
            log.append("b.get")
            self.holder[0].close()
            return self._b

        @property
        def c(self) -> int:
            log.append("c.get")
            return self._c

        @updates("a", "b", "c")
        def _abc(self, a: int, b: int, c: int) -> None:
            log.append("abc.handler")
            self.a = a

    holder: list[Any] = []
    runtime = _make(first=Comp(holder))
    holder.append(runtime)
    try:
        with pytest.raises(ConfigurationError) as raised:
            runtime.root.strategy.first.set_params(a=5)
        assert raised.value.code == "runtime_closed"
        assert log == ["b.get"]
    finally:
        runtime.close()


def test_a_restore_setter_calling_set_params_during_a_close_keeps_the_close() -> None:
    @runtime_parameters("a", "k")
    class Comp(Component):
        """Close from its setter and call set_params while it is restored."""

        def __init__(self, holder: list[Any]) -> None:
            self._a = 0
            self.k = 0
            self.holder = holder

        @property
        def a(self) -> int:
            return self._a

        @a.setter
        def a(self, value: int) -> None:
            self._a = value
            if value == 1:
                self.holder[0].close()
            elif value == 0:
                self.set_params(k=0)

    holder: list[Any] = []
    runtime = _make(first=Comp(holder))
    holder.append(runtime)
    try:
        with pytest.raises(ConfigurationError) as raised:
            runtime.root.strategy.first.a = 1
        assert raised.value.code == "runtime_closed"
        assert runtime.closed
    finally:
        runtime.close()


def test_a_data_descriptor_that_shadows_a_stored_value_is_missing() -> None:
    calls: list[int] = []

    @runtime_parameters("x")
    class Shadowed(Component):
        """Serve x through a property while its dictionary holds another entry."""

        def __init__(self) -> None:
            self.__dict__["x"] = 1

        @property
        def x(self) -> int:
            return 2

        @x.setter
        def x(self, value: int) -> None:
            calls.append(int(value))
            self.__dict__["x"] = 2

    runtime = _make(first=Shadowed())
    try:
        runtime.root.strategy.first.x = 1
        assert calls == [1]
    finally:
        runtime.close()


def test_a_structured_object_scalar_is_a_change_and_does_not_crash() -> None:
    dtype = np.dtype([("o", object)])
    first = np.empty(1, dtype=dtype)
    first["o"][0] = np.array([1, 2])
    second = np.empty(1, dtype=dtype)
    second["o"][0] = np.array([1, 2])
    value = second[0]
    runtime = _make(first=Holds(first[0]))
    try:
        runtime.root.strategy.first.slot = value
        assert runtime.root.strategy.first.slot is value
    finally:
        runtime.close()


def test_a_structured_object_scalar_holding_a_component_is_structural() -> None:
    dtype = np.dtype([("c", object)])
    array = np.empty(1, dtype=dtype)
    array["c"][0] = Tuned()
    runtime = _make(first=Holds(1))
    try:
        runtime.request(SetParameter("strategy.first", "slot", array[0]))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert _codes(raised.value) == ["parameter_change_structural"]
        assert runtime.root.strategy.first.slot == 1
    finally:
        runtime.close()


def test_a_controller_returning_a_disabled_iterable_is_a_validation_error() -> None:
    class Blocked(list):
        """Disable the iteration protocol its base class provides."""

        __iter__ = None
        __getitem__ = None

    class Controller:
        def decide(self, observation: Any) -> Any:
            return Blocked()

    runtime = _make()
    runtime.add_controller(Controller())
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ValidationError):
            runtime.step()
    finally:
        runtime.close()


def test_a_controller_returning_a_list_without_iteration_is_refused() -> None:
    class BlockedList(list):
        """Disable only ``__iter__``, keeping the ``__getitem__`` of list."""

        __iter__ = None

    class Controller:
        def decide(self, observation: Any) -> Any:
            return BlockedList()

    runtime = _make()
    runtime.add_controller(Controller())
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ValidationError):
            runtime.step()
    finally:
        runtime.close()


def test_a_container_of_another_type_holding_a_component_is_structural() -> None:
    import collections

    class Row(tuple):
        """A named tuple that holds a component."""

    for value in (
        collections.deque([Tuned()]),
        collections.OrderedDict([("k", Tuned())]),
        collections.defaultdict(list, k=Tuned()),
        Row((Tuned(),)),
    ):
        runtime = _make(first=Holds(1))
        try:
            runtime.request(SetParameter("strategy.first", "slot", value))
            with pytest.raises(ReplacementRejectedError) as raised:
                runtime.step()
            assert _codes(raised.value) == ["parameter_change_structural"]
        finally:
            runtime.close()


def test_a_close_from_an_override_before_super_stops_the_first_setter() -> None:
    written: list[int] = []
    holder: list[Any] = []

    @runtime_parameters("a")
    class Closes(Component):
        """Close before the base call, and log the setter that follows."""

        def __init__(self, holder: list[Any]) -> None:
            self._a = 0
            self.holder = holder

        @property
        def a(self) -> int:
            return self._a

        @a.setter
        def a(self, value: int) -> None:
            written.append(int(value))
            self._a = int(value)

        def set_params(self, **changes: Any) -> None:
            self.holder[0].close()
            super().set_params(**changes)

    runtime = _make(first=Closes(holder))
    holder.append(runtime)
    try:
        runtime.request(SetParameter("strategy.first", "a", 1))
        with pytest.raises(ConfigurationError) as raised:
            runtime.step()
        assert raised.value.code == "runtime_closed"
        assert written == []
    finally:
        runtime.close()


def test_a_close_from_an_override_before_super_stops_the_first_handler() -> None:
    runs: list[int] = []
    holder: list[Any] = []

    class Closes(Component):
        """Close before the base call of a handler-only change."""

        def __init__(self, holder: list[Any]) -> None:
            self.level = 1
            self.holder = holder

        @updates("level")
        def _level(self, level: int) -> None:
            runs.append(level)
            self.level = level

        def set_params(self, **changes: Any) -> None:
            self.holder[0].close()
            super().set_params(**changes)

    runtime = _make(first=Closes(holder))
    holder.append(runtime)
    try:
        runtime.request(SetParameter("strategy.first", "level", 4))
        with pytest.raises(ConfigurationError) as raised:
            runtime.step()
        assert raised.value.code == "runtime_closed"
        assert runs == []
    finally:
        runtime.close()


def test_a_close_in_a_handler_stops_the_override_after_super() -> None:
    after: list[str] = []
    holder: list[Any] = []

    class Closes(Component):
        """Close from its handler, with an override that logs after super."""

        def __init__(self, holder: list[Any]) -> None:
            self.level = 1
            self.holder = holder

        @updates("level")
        def _level(self, level: int) -> None:
            self.level = level
            self.holder[0].close()

        def set_params(self, **changes: Any) -> None:
            super().set_params(**changes)
            after.append("after_super")

    runtime = _make(first=Closes(holder))
    holder.append(runtime)
    try:
        with pytest.raises(ConfigurationError) as raised:
            runtime.root.strategy.first.set_params(level=4)
        assert raised.value.code == "runtime_closed"
        assert after == []
    finally:
        runtime.close()


def test_a_close_in_the_post_super_code_of_an_override_stops_before_the_trial() -> None:
    holder: list[Any] = []

    @runtime_parameters("value")
    class Closes(Component):
        """Close after the base call of its override."""

        def __init__(self, holder: list[Any]) -> None:
            self.value = 0
            self.holder = holder

        def set_params(self, **changes: Any) -> None:
            super().set_params(**changes)
            self.holder[0].close()

    runtime = _make(first=Closes(holder))
    holder.append(runtime)
    try:
        runtime.request(SetParameter("strategy.first", "value", 1))
        with pytest.raises(ConfigurationError) as raised:
            runtime.step()
        assert raised.value.code == "runtime_closed"
        assert runtime.root.strategy.samples == []
    finally:
        runtime.close()


def test_a_structured_scalar_without_objects_is_a_change() -> None:
    dtype = np.dtype([("a", float)])
    first = np.empty(1, dtype=dtype)
    first["a"][0] = 1.0
    second = np.empty(1, dtype=dtype)
    second["a"][0] = 1.0

    @runtime_parameters("value")
    class Holder(Component):
        """Record every set_params call it receives."""

        def __init__(self, value: Any) -> None:
            self.value = value
            self.received: list[dict[str, Any]] = []

        def set_params(self, **changes: Any) -> None:
            self.received.append(dict(changes))
            super().set_params(**changes)

    value = second[0]
    runtime = _make(first=Holder(first[0]))
    try:
        runtime.root.strategy.first.value = value
        assert runtime.root.strategy.first.value is value
        assert runtime.root.strategy.first.received == [{"value": value}]
    finally:
        runtime.close()


def test_a_handler_set_params_of_an_undeclared_name_is_rejected_later() -> None:
    class Relay(Component):
        """Pass an undeclared name to another bound component."""

        def __init__(self, target: Component) -> None:
            self.level = 1
            self.target = target

        @updates("level")
        def _level(self, level: int) -> None:
            self.level = level
            self.target.set_params(undeclared=99)

    target = Tuned()
    runtime = _make(first=Relay(target))
    try:
        runtime.root.strategy.first.level = 4
        assert runtime.root.strategy.first.level == 4
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert _codes(raised.value) == ["parameter_not_settable"]
        assert target.scale == 1.0
    finally:
        runtime.close()


def test_the_first_controller_registered_after_step_zero_decides_step_one() -> None:
    runtime = _make()
    controller = Scripted()
    try:
        assert runtime.step() is StepStatus.ADVANCED
        runtime.add_controller(controller)
        assert runtime.step() is StepStatus.ADVANCED
        assert controller.marks == 1
        assert runtime.root.strategy.first.scale == 1.0
    finally:
        runtime.close()


def test_a_controller_registered_after_a_rejection_decides_the_step() -> None:
    runtime = _make()
    try:
        assert runtime.step() is StepStatus.ADVANCED
        runtime.request(SetParameter("strategy.first", "derived", 5.0))
        with pytest.raises(ReplacementRejectedError):
            runtime.step()
        controller = Scripted()
        runtime.add_controller(controller)
        assert runtime.step() is StepStatus.ADVANCED
        assert controller.marks == 1
        assert runtime.step_index == 2
    finally:
        runtime.close()


def test_a_close_that_returns_normally_and_a_failing_rollback_reports_none() -> None:
    class Writer(Drawer):
        """Close the run from its own role and return normally."""

        def __init__(self) -> None:
            self._amount = 2
            self.holder: list[Any] = []

        @property
        def amount(self) -> int:
            return self._amount

        @amount.setter
        def amount(self, value: int) -> None:
            if value == 2:
                raise ValueError("the setter refused the old value")
            self._amount = value

        def fill(self, candidates: Population) -> None:
            self.amount = 9
            self.holder[0].close()
            super().fill(candidates)

    writer = Writer()
    node = Node()
    node.generator = writer
    runtime = _Runtime(ScriptedOptimizer(node), _problem(), SerialEvaluator(), seed=11)
    writer.holder.append(runtime)
    try:
        with pytest.raises(TrialRollbackError) as raised:
            runtime.step()
        assert raised.value.trial_error is None
        assert runtime.closed
    finally:
        runtime.close()


def test_a_request_on_a_fatal_waiting_run_rolls_nothing_back() -> None:
    events: list[str] = []

    class Writer(Drawer):
        """Write its own property from its role, and log every setter call."""

        def __init__(self) -> None:
            self._amount = 2

        @property
        def amount(self) -> int:
            return self._amount

        @amount.setter
        def amount(self, value: int) -> None:
            events.append("set")
            self._amount = int(value)

        def fill(self, candidates: Population) -> None:
            self.amount = 9
            super().fill(candidates)

    writer = Writer()
    node = Node()
    node.generator = writer
    runtime = _Runtime(ScriptedOptimizer(node), _problem(), Malformed(), seed=11)
    try:
        assert runtime.step() is StepStatus.WAITING
        assert events == ["set"]
        with pytest.raises(EvaluationProtocolError):
            runtime.ledger.poll(wait=False)
        with pytest.raises(EvaluationFatalError):
            runtime.request(SetParameter("strategy.first", "scale", 2.0))
        assert events == ["set"]
        assert runtime.open_step == 0
        with pytest.raises(EvaluationFatalError):
            runtime.step()
        assert events == ["set", "set"]
        assert runtime.open_step is None
    finally:
        runtime.close()


@pytest.mark.parametrize("name", ["__iter__", "__getitem__"])
def test_a_controller_returning_a_non_callable_protocol_is_refused(name: str) -> None:
    class Blocked:
        """Declare an iteration protocol entry that cannot be called."""

    setattr(Blocked, name, 42)

    class Controller:
        def decide(self, observation: Any) -> Any:
            return Blocked()

    runtime = _make()
    runtime.add_controller(Controller())
    try:
        assert runtime.step() is StepStatus.ADVANCED
        with pytest.raises(ValidationError):
            runtime.step()
    finally:
        runtime.close()


def test_a_controller_configuration_error_reports_previous_and_deduplicates() -> None:
    error = ConfigurationError("the controller refused")

    class First:
        def decide(self, observation: Any) -> list[Any]:
            return [SetParameter("strategy.first", "scale", 7.0)]

    class Second:
        def decide(self, observation: Any) -> list[Any]:
            raise error

    runtime = _make()
    runtime.add_controller(First())
    runtime.add_controller(Second())
    try:
        assert runtime.step() is StepStatus.ADVANCED
        runtime.request(SetParameter("strategy.first", "scale", 2.0))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.__cause__ is error
        assert len(raised.value.changes) == 1
        change = raised.value.changes[0]
        assert (change.name, change.previous, change.candidate) == ("scale", 1.0, 7.0)
        assert change.source == "controller 0 (First)"
        assert raised.value.source == "controller 1 (Second)"
    finally:
        runtime.close()


def test_an_override_that_closes_before_super_runs_no_omitted_getter() -> None:
    log: list[str] = []
    holder: list[Any] = []

    class Closes(Component):
        """Close before the base call, with a handler whose omitted name reads."""

        def __init__(self, holder: list[Any]) -> None:
            self.a = 0
            self._b = 1
            self.holder = holder

        @property
        def b(self) -> int:
            log.append("b.get")
            return self._b

        @updates("a", "b")
        def _ab(self, a: int, b: int) -> None:
            log.append("handler")
            self.a = a

        def set_params(self, **changes: Any) -> None:
            log.append("override_before")
            self.holder[0].close()
            super().set_params(**changes)

    runtime = _make(first=Closes(holder))
    holder.append(runtime)
    try:
        runtime.request(SetParameter("strategy.first", "a", 5))
        with pytest.raises(ConfigurationError) as raised:
            runtime.step()
        assert raised.value.code == "runtime_closed"
        assert log == ["override_before"]
    finally:
        runtime.close()


@pytest.mark.parametrize(
    "stored",
    [
        np.str_("abc"),
        np.bytes_(b"abc"),
        np.datetime64("2020-01-01"),
        np.timedelta64(5, "s"),
    ],
)
def test_a_non_numeric_numpy_scalar_is_a_change(stored: Any) -> None:
    @runtime_parameters("value")
    class Holder(Component):
        """Record every set_params call it receives."""

        def __init__(self, value: Any) -> None:
            self.value = value
            self.received: list[dict[str, Any]] = []

        def set_params(self, **changes: Any) -> None:
            self.received.append(dict(changes))
            super().set_params(**changes)

    same = type(stored)(stored)
    runtime = _make(first=Holder(stored))
    try:
        runtime.root.strategy.first.value = same
        assert runtime.root.strategy.first.received == [{"value": same}]
    finally:
        runtime.close()


def test_a_data_descriptor_with_only_delete_makes_the_name_missing() -> None:
    class DeleteOnly:
        """A data descriptor without a setter."""

        def __get__(self, instance: Any, owner: Any = None) -> int:
            return 1

        def __delete__(self, instance: Any) -> None:
            del instance.__dict__["x"]

    @runtime_parameters("x")
    class Shadowed(Component):
        """Hold a stored entry a delete-only descriptor shadows."""

        x = DeleteOnly()

        def __init__(self) -> None:
            self.__dict__["x"] = 1

    runtime = _make(first=Shadowed())
    try:
        runtime.request(SetParameter("strategy.first", "x", 9))
        runtime.request(SetParameter("strategy.second", "derived", 8))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        change = next(c for c in raised.value.changes if c.name == "x")
        assert change.previous is MISSING
    finally:
        runtime.close()


def test_a_failed_rollback_during_close_reports_a_fixed_message_and_stays_fatal() -> (
    None
):
    class UnprintableError(Exception):
        def __str__(self) -> str:
            raise RuntimeError("unprintable")

    failure = UnprintableError()

    class Refusing:
        def __init__(self, runtime: _Runtime) -> None:
            self.refuse = False
            self.runtime = runtime

        def __getattribute__(self, name: str) -> Any:
            if name == "__dict__" and object.__getattribute__(self, "refuse"):
                raise failure
            return object.__getattribute__(self, name)

        def decide(self, observation: Any) -> list[Any]:
            self.refuse = True
            object.__getattribute__(self, "runtime").close()
            return []

    runtime = _make()
    runtime.add_controller(Refusing(runtime))
    assert runtime.step() is StepStatus.ADVANCED

    with pytest.raises(TrialRollbackError) as raised:
        runtime.step()

    assert raised.value.__cause__ is failure
    assert runtime.closed
    assert runtime.fatal


def test_a_rejection_the_controllers_did_not_cause_does_not_call_them_again() -> None:
    steps: list[int] = []

    class Counting:
        def decide(self, observation: Any) -> list[Any]:
            steps.append(observation.step)
            return []

    runtime = _make()
    runtime.add_controller(Counting())
    starts: list[int] = []

    def start(event: Any) -> None:
        starts.append(event.ctx.step)
        if len(starts) == 1:
            runtime.request(SetParameter(runtime.position, "undeclared", 1))
            raise RuntimeError("start handler failed")

    runtime.callbacks.register(GenerationStartEvent, start)
    assert runtime.step() is StepStatus.ADVANCED
    with pytest.raises(RuntimeError, match="start handler failed"):
        runtime.step()
    assert steps == [0]

    with pytest.raises(ReplacementRejectedError):
        runtime.step()
    assert runtime.step() is StepStatus.ADVANCED

    assert steps == [0]


def test_a_close_with_a_controller_failure_keeps_the_failure_as_the_cause() -> None:
    failure = ValueError("controller failed")

    class CloseAndFail:
        def __init__(self, runtime: _Runtime) -> None:
            self.runtime = runtime

        def decide(self, observation: Any) -> list[Any]:
            self.runtime.close()
            raise failure

    runtime = _make()
    runtime.add_controller(CloseAndFail(runtime))
    assert runtime.step() is StepStatus.ADVANCED

    with pytest.raises(ConfigurationError) as raised:
        runtime.step()

    assert raised.value.code == "runtime_closed"
    assert raised.value.__cause__ is failure


def test_a_rollback_error_a_controller_raises_during_close_reports_the_close() -> None:
    failure = TrialRollbackError("raised by the controller", trial_error=None)

    class CloseAndRaise:
        def __init__(self, runtime: _Runtime) -> None:
            self.runtime = runtime

        def decide(self, observation: Any) -> list[Any]:
            self.runtime.close()
            raise failure

    runtime = _make()
    runtime.add_controller(CloseAndRaise(runtime))
    assert runtime.step() is StepStatus.ADVANCED

    with pytest.raises(ConfigurationError) as raised:
        runtime.step()

    assert raised.value.code == "runtime_closed"
    assert raised.value.__cause__ is failure
    assert not runtime.fatal
