"""What a refused change reports, and how a run goes on after it."""

from __future__ import annotations

import inspect
import warnings
from collections import UserList
from contextlib import closing
from typing import Any

import numpy as np
import pytest
from _support.component_fixtures import Drawer, SlotComponent
from _support.driven_runtimes import commit_runtime, polling_runtime
from _support.narrowing import root_strategy
from _support.polling_evaluators import PollEvaluator
from _support.problems import sphere_problem_bounded_by_five
from _support.run_copies import run_copy
from _support.strategy_builders import baseline_ga, individual_strategy
from _support.strategy_nodes import RefillingStrategy, ScaledStrategy

from saealib import (
    DirectStrategy,
    IndividualBasedStrategy,
    LHSInitializer,
    MeanPrediction,
    MutationUniform,
    Optimizer,
    RandomInitializer,
    max_gen,
)
from saealib.callback import (
    ConfigurationCommittedEvent,
    GenerationEndEvent,
    RunEndEvent,
    RunStartEvent,
)
from saealib.component.parameters import runtime_parameters, updates
from saealib.component.position import Position
from saealib.diagnostics import Diagnostic, Severity
from saealib.exceptions import (
    ConfigurationError,
    ReplacementRejectedError,
    ValidationError,
)
from saealib.execution.commit import ReplaceComponent, SetParameter
from saealib.execution.driving import StepStatus


def _optimizer(strategy: Any = None, generations: int = 4) -> Optimizer:
    return Optimizer(
        sphere_problem_bounded_by_five(),
        strategy=(
            DirectStrategy(3, algorithm=baseline_ga()) if strategy is None else strategy
        ),
        initializer=RandomInitializer(6, 4),
        termination=max_gen(generations),
    )


def _strategy(runtime: Any) -> Any:
    return runtime.optimizer.strategy


def _wrong_ga() -> Any:
    """Return a GA whose two operators carry other roles."""
    algorithm = baseline_ga()
    algorithm.crossover = MeanPrediction()
    algorithm.mutation = MeanPrediction()
    return algorithm


def _paths(error: ReplacementRejectedError) -> list[str]:
    return [str(item.path) for item in error.diagnostics]


def _committed(runtime: Any) -> list[str]:
    seen: list[str] = []
    runtime.callbacks.register(
        ConfigurationCommittedEvent,
        lambda event: seen.extend(str(change.position) for change in event.changes),
    )
    return seen


def test_a_refused_request_leaves_the_queue_and_the_run_goes_on() -> None:
    with _optimizer().create_runtime(seed=1, on_rejection="stop") as runtime:
        runtime.step()
        before = _strategy(runtime).algorithm
        command = ReplaceComponent("strategy.algorithm", _wrong_ga())
        runtime.request(command)
        with pytest.raises(ReplacementRejectedError) as refused:
            runtime.step()
        assert refused.value.recoverable is True
        assert refused.value.commands == (command,)
        assert refused.value.commands[0] is command
        assert _paths(refused.value) == [
            "strategy.algorithm.crossover",
            "strategy.algorithm.mutation",
        ]
        assert _strategy(runtime).algorithm is before
        runtime.run()
        assert runtime.result().gen == 4
        assert _strategy(runtime).algorithm is before


def test_a_refused_run_ends_like_one_that_was_never_asked() -> None:
    outcomes = []
    for ask in (False, True):
        with _optimizer().create_runtime(seed=1, on_rejection="stop") as runtime:
            runtime.step()
            if ask:
                runtime.request(ReplaceComponent("strategy.algorithm", _wrong_ga()))
                with pytest.raises(ReplacementRejectedError):
                    runtime.step()
            runtime.run()
            result = runtime.result()
            outcomes.append(
                (
                    result.fe,
                    np.asarray(result.x).tolist(),
                    np.asarray(result.f).tolist(),
                )
            )
    assert outcomes[0] == outcomes[1]


def test_reasons_of_several_requests_are_reported_together() -> None:
    strategy = individual_strategy(sphere_problem_bounded_by_five())
    with _optimizer(strategy).create_runtime(seed=1, on_rejection="stop") as runtime:
        runtime.step()
        commands = (
            ReplaceComponent("strategy.algorithm", _wrong_ga()),
            ReplaceComponent("strategy.surrogate_manager", MeanPrediction()),
            SetParameter("strategy", "evaluation_ratio", 0.5),
        )
        for command in commands:
            runtime.request(command)
        with pytest.raises(ReplacementRejectedError) as refused:
            runtime.step()
        assert set(_paths(refused.value)) == {
            "strategy.algorithm.crossover",
            "strategy.algorithm.mutation",
            "strategy.surrogate_manager",
        }
        assert set(map(id, refused.value.commands)) == set(map(id, commands))
        assert _strategy(runtime).evaluation_ratio == 0.4


def test_the_commands_are_corrected_and_asked_for_again() -> None:
    strategy = individual_strategy(sphere_problem_bounded_by_five())
    with _optimizer(strategy).create_runtime(seed=1, on_rejection="stop") as runtime:
        committed = _committed(runtime)
        runtime.step()
        runtime.request(ReplaceComponent("strategy.algorithm", _wrong_ga()))
        runtime.request(ReplaceComponent("strategy.acquisition", MeanPrediction()))
        runtime.request(SetParameter("strategy", "evaluation_ratio", 0.5))
        with pytest.raises(ReplacementRejectedError) as refused:
            runtime.step()
        wrong = {Position.parse("strategy.algorithm")}
        asked = 0
        for command in refused.value.commands:
            position = Position.parse(str(command.position))
            if position in wrong and isinstance(command, ReplaceComponent):
                command = ReplaceComponent(position, baseline_ga())
            runtime.request(command)
            asked += 1
        assert asked == 3
        assert runtime.step() is StepStatus.ADVANCED
        assert set(committed) >= {"strategy.algorithm", "strategy.acquisition"}
        placed = _strategy(runtime)
        assert placed.evaluation_ratio == 0.5
        assert isinstance(placed.algorithm.mutation, MutationUniform)


def test_a_parameter_that_rebuilds_its_component_is_asked_for_again() -> None:
    with _optimizer().create_runtime(seed=1, on_rejection="stop") as runtime:
        runtime.step()
        runtime.request(SetParameter("strategy", "n_offspring", 2))
        runtime.request(
            ReplaceComponent("strategy.algorithm.mutation", MeanPrediction())
        )
        with pytest.raises(ReplacementRejectedError) as refused:
            runtime.step()
        parameter, replacement = refused.value.commands
        assert parameter == SetParameter("strategy", "n_offspring", 2)
        runtime.request(parameter)
        runtime.request(
            ReplaceComponent(replacement.position, MutationUniform(prob_var=0.1))
        )
        runtime.step()
        assert _strategy(runtime).n_offspring == 2
        assert _strategy(runtime).algorithm.mutation.prob_var == 0.1


def test_two_wrong_commands_are_both_corrected_before_the_next_step() -> None:
    strategy = individual_strategy(sphere_problem_bounded_by_five())
    corrections = {
        "strategy.algorithm": baseline_ga(),
        "strategy.surrogate_manager": individual_strategy(
            sphere_problem_bounded_by_five()
        ).surrogate_manager,
    }
    with _optimizer(strategy).create_runtime(seed=1, on_rejection="stop") as runtime:
        committed = _committed(runtime)
        runtime.step()
        runtime.request(ReplaceComponent("strategy.algorithm", _wrong_ga()))
        runtime.request(
            ReplaceComponent("strategy.surrogate_manager", MeanPrediction())
        )
        with pytest.raises(ReplacementRejectedError) as refused:
            runtime.step()
        for command in refused.value.commands:
            place = str(command.position)
            runtime.request(ReplaceComponent(place, corrections[place]))
        assert runtime.step() is StepStatus.ADVANCED
        assert sorted(committed) == sorted(corrections)


def test_a_reason_below_the_requested_place_leads_to_its_command() -> None:
    problem = sphere_problem_bounded_by_five()
    incomplete = IndividualBasedStrategy(
        0.5, algorithm=baseline_ga(), acquisition=MeanPrediction()
    )
    with _optimizer().create_runtime(seed=1, on_rejection="stop") as runtime:
        runtime.step()
        runtime.request(ReplaceComponent("strategy", incomplete))
        runtime.request(ReplaceComponent("termination", max_gen(3)))
        with pytest.raises(ReplacementRejectedError) as refused:
            runtime.step()
        (reason,) = refused.value.diagnostics
        assert str(reason.path) == "strategy.surrogate_manager"
        concerned = [
            command
            for command in refused.value.commands
            if str(reason.path).startswith(f"{command.position}.")
        ]
        assert [command.component for command in concerned] == [incomplete]
        for command in refused.value.commands:
            if command in concerned:
                command = ReplaceComponent("strategy", individual_strategy(problem))
            runtime.request(command)
        assert runtime.step() is StepStatus.ADVANCED
        assert isinstance(_strategy(runtime), IndividualBasedStrategy)
        runtime.run()
        assert runtime.result().gen == 3


def test_a_refused_pending_write_is_given_as_a_command() -> None:
    strategy = individual_strategy(sphere_problem_bounded_by_five())
    wrong = _wrong_ga()
    with _optimizer(strategy).create_runtime(seed=1, on_rejection="stop") as runtime:
        runtime.step()
        _strategy(runtime).pending.algorithm = wrong
        _strategy(runtime).pending.evaluation_ratio = 0.5
        with pytest.raises(ReplacementRejectedError) as refused:
            runtime.step()
        place, value = sorted(
            refused.value.commands, key=lambda command: type(command).__name__
        )
        assert isinstance(place, ReplaceComponent) and isinstance(value, SetParameter)
        assert (str(place.position), place.component) == ("strategy.algorithm", wrong)
        assert (str(value.position), value.name, value.value) == (
            "strategy",
            "evaluation_ratio",
            0.5,
        )
        assert _strategy(runtime).pending.evaluation_ratio == 0.4
        runtime.request(value)
        runtime.step()
        assert _strategy(runtime).evaluation_ratio == 0.5


class _Yielding:
    """Yield commands from a generator and keep it for inspection."""

    def __init__(self, *commands: Any) -> None:
        self.commands = commands
        self.closed = 0
        self.opened: list[Any] = []

    def decide(self, observation: Any) -> Any:
        generator = self._decide(observation)
        self.opened.append(generator)
        return generator

    def _decide(self, observation: Any) -> Any:
        if observation.gen != 1:
            return
        try:
            yield from self.commands
        finally:
            self.closed += 1


@pytest.mark.parametrize("policy", ("stop", "continue"))
@pytest.mark.parametrize(
    "refused",
    (
        SetParameter("strategy", "no_such_name", 1),
        ReplaceComponent("strategy.algorithm", _wrong_ga()),
    ),
    ids=("at acceptance", "at the commit point"),
)
def test_a_refused_controller_is_closed_and_the_run_goes_on(
    refused: Any, policy: str
) -> None:
    controller = _Yielding(refused)
    with _optimizer().create_runtime(seed=1, on_rejection=policy) as runtime:
        runtime.add_controller(controller)
        runtime.step()
        runtime.step()
        if policy == "stop":
            with pytest.raises(ReplacementRejectedError) as raised:
                runtime.step()
            assert raised.value.commands == (refused,)
            assert raised.value.source == "controller 0 (_Yielding)"
        else:
            with pytest.warns(RuntimeWarning, match="controller 0"):
                runtime.step()
        assert controller.closed == 1
        assert all(
            inspect.getgeneratorstate(opened) == inspect.GEN_CLOSED
            for opened in controller.opened
        )
        runtime.run()
        assert runtime.result().gen == 4


def test_a_controller_list_reports_every_refused_command() -> None:
    commands = [
        SetParameter("strategy", "no_such_name", 1),
        SetParameter("strategy", "n_offspring", 2),
        SetParameter("strategy", "no_other_name", 1),
    ]

    class _Listing:
        def decide(self, observation: Any) -> list[Any]:
            return list(commands) if observation.gen == 1 else []

    with _optimizer().create_runtime(seed=1, on_rejection="stop") as runtime:
        runtime.add_controller(_Listing())
        runtime.step()
        runtime.step()
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        message = str(raised.value)
        assert "no_such_name" in message and "no_other_name" in message
        assert list(raised.value.commands) == commands
        assert _strategy(runtime).n_offspring == 3


def test_the_warning_of_a_continued_run_states_every_reason() -> None:
    with _optimizer().create_runtime(seed=1) as runtime:
        runtime.step()
        runtime.request(ReplaceComponent("strategy.algorithm", _wrong_ga()))
        with pytest.warns(RuntimeWarning, match="refused a change") as caught:
            runtime.step()
        (message,) = [str(item.message) for item in caught]
        assert "strategy.algorithm.crossover" in message
        assert "strategy.algorithm.mutation" in message
        assert message.count("MeanPrediction") == 2
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            runtime.run()


def test_a_change_of_a_finished_run_is_refused_and_the_result_stays() -> None:
    with _optimizer().create_runtime(seed=1) as runtime:
        runtime.run()
        fe = runtime.result().fe
        for change in (
            lambda: runtime.request(SetParameter("strategy", "n_offspring", 2)),
            lambda: runtime.request(ReplaceComponent("termination", max_gen(9))),
            lambda: setattr(_strategy(runtime).pending, "n_offspring", 2),
        ):
            with pytest.raises(ConfigurationError, match="termination") as refused:
                change()
            assert refused.value.code == "runtime_finished"
        assert runtime.result().fe == fe
        assert _strategy(runtime).n_offspring == 3


def test_a_request_in_the_last_generation_handler_is_not_refused() -> None:
    with _optimizer(generations=2).create_runtime(seed=1) as runtime:
        runtime.callbacks.register(
            GenerationEndEvent,
            lambda event: runtime.request(SetParameter("strategy", "n_offspring", 2)),
        )
        runtime.run()
        assert runtime.result().gen == 2


def test_a_request_in_the_run_end_handler_fails_and_the_result_is_read() -> None:
    expected = []
    with _optimizer().create_runtime(seed=1) as runtime:
        runtime.run()
        expected.append(runtime.result())
    with _optimizer().create_runtime(seed=1) as runtime:
        runtime.callbacks.register(
            RunEndEvent,
            lambda event: runtime.request(SetParameter("strategy", "n_offspring", 2)),
        )
        with pytest.raises(ConfigurationError) as refused:
            runtime.run()
        assert refused.value.code == "runtime_finished"
        result = runtime.result()
        assert (result.fe, np.asarray(result.x).tolist()) == (
            expected[0].fe,
            np.asarray(expected[0].x).tolist(),
        )
        runtime.run()
        assert runtime.result().fe == result.fe


@pytest.mark.parametrize("path", ("request", "parameter", "pending"))
def test_an_initializer_change_after_the_first_step_is_refused(path: str) -> None:
    with _optimizer().create_runtime(seed=1) as runtime:
        runtime.step()
        with pytest.raises(ConfigurationError) as refused:
            if path == "request":
                runtime.request(ReplaceComponent("initializer", LHSInitializer(6, 4)))
            elif path == "parameter":
                runtime.request(SetParameter("initializer", "n_init_archive", 9))
            else:
                optimizer: Any = runtime.optimizer
                optimizer.initializer.pending.n_init_archive = 9
        assert refused.value.code == "initializer_already_used"
        assert str(refused.value.diagnostics[0].path) == "initializer"
        runtime.run()


def test_an_initializer_change_before_the_first_step_takes_effect() -> None:
    with _optimizer().create_runtime(seed=1) as runtime:
        runtime.request(SetParameter("initializer", "n_init_archive", 9))
        runtime.step()
        assert runtime.result().fe == 9


def test_an_initializer_change_during_the_first_step_is_refused() -> None:
    with _optimizer().create_runtime(seed=1, on_rejection="stop") as runtime:
        command = ReplaceComponent("initializer", LHSInitializer(6, 4))
        runtime.callbacks.register(
            RunStartEvent, lambda event: runtime.request(command)
        )
        with pytest.raises((ConfigurationError, ReplacementRejectedError)) as refused:
            runtime.step()
            runtime.step()
        assert refused.value.diagnostics[0].code == "initializer_already_used"
        runtime.run()
        assert runtime.result().gen == 4


@pytest.mark.parametrize("policy", ("stop", "continue"))
def test_a_change_that_waits_for_an_evaluation_survives_a_refusal(policy: str) -> None:
    node = RefillingStrategy()
    wanted, unwanted = Drawer(), Drawer()
    refused = [
        ReplaceComponent("strategy.generator", unwanted),
        SetParameter("strategy", "missing", 5),
    ]

    class _Once:
        def __init__(self) -> None:
            self.commands = refused

        def decide(self, observation: Any) -> Any:
            commands, self.commands = self.commands, []
            return commands

    with closing(
        polling_runtime(
            node, PollEvaluator(delay=2), max_pending=4, on_rejection=policy
        )
    ) as runtime:
        optimization = runtime.optimization
        while not (optimization._outstanding(None) and optimization.step_index >= 1):
            runtime.step()
        before = node.generator

        def advance() -> None:
            for _ in range(20):
                if node.generator is not before:
                    return
                runtime.step()

        runtime.request(ReplaceComponent("strategy.generator", wanted))
        runtime.add_controller(_Once())
        if policy == "stop":
            with pytest.raises(ReplacementRejectedError) as raised:
                advance()
            assert list(raised.value.commands) == refused
        else:
            with pytest.warns(RuntimeWarning, match="refused a command"):
                advance()
        advance()
        assert node.generator is run_copy(runtime, wanted)


class _DrawsAndRefuses(SlotComponent):
    """Draw from its own stream, a child's stream, and a generator it was given."""

    def __init__(self, given: Any, error: type[Exception]) -> None:
        self.given = given
        self.child = SlotComponent()
        self.error = error
        self.level = 1

    @updates("level")
    def _change_level(self, level: int) -> None:
        self.level = level
        self.drawn = [
            source.random() for source in (self.rng, self.child.rng, self.given)
        ]
        if level > 1:
            raise self.error("no such level")

    def states(self) -> list[Any]:
        return [
            source.bit_generator.state
            for source in (self.rng, self.child.rng, self.given)
        ]


@pytest.mark.parametrize("policy", ("stop", "continue"))
@pytest.mark.parametrize("error", (ConfigurationError, ValidationError))
def test_a_refused_value_draws_nothing(error: type[Exception], policy: str) -> None:
    component = _DrawsAndRefuses(np.random.default_rng(3), error)
    with closing(commit_runtime(first=component, on_rejection=policy)) as runtime:
        runtime.step()
        placed = root_strategy(runtime, ScaledStrategy).first
        before = placed.states()
        runtime.request(SetParameter("strategy.first", "level", 2))
        if policy == "stop":
            with pytest.raises(ReplacementRejectedError) as raised:
                runtime.step()
            assert raised.value.recoverable is True
        else:
            with pytest.warns(RuntimeWarning, match="no such level"):
                runtime.step()
        assert placed.states() == before
        assert placed.level == 1 and not hasattr(placed, "drawn")
        runtime.request(SetParameter("strategy.first", "level", 0))
        runtime.step()
        assert placed.level == 0 and placed.states() != before


class _OwnGenerator(np.random.Generator):
    """A generator class of the user."""


def test_a_refused_value_draws_nothing_from_a_generator_of_another_class() -> None:
    given = _OwnGenerator(np.random.PCG64(7))
    component = _DrawsAndRefuses(given, ValidationError)
    with closing(commit_runtime(first=component, on_rejection="stop")) as runtime:
        runtime.step()
        placed = root_strategy(runtime, ScaledStrategy).first
        before = placed.states()
        runtime.request(SetParameter("strategy.first", "level", 2))
        with pytest.raises(ReplacementRejectedError):
            runtime.step()
        assert placed.states() == before


class _DrawsWhenCopied(SlotComponent):
    def __init__(self, *generators: Any) -> None:
        self.generators = generators
        self.own = np.random.default_rng(5)

    def __deepcopy__(self, memo: Any) -> Any:
        for generator in (*self.generators, self.own):
            generator.random()
        raise TypeError("no copy")


def test_a_refused_copy_draws_nothing() -> None:
    with closing(commit_runtime(on_rejection="stop")) as runtime:
        runtime.step()
        running = root_strategy(runtime, ScaledStrategy).first.rng
        component = _DrawsWhenCopied(running)
        states = [g.bit_generator.state for g in (running, component.own)]
        runtime.request(ReplaceComponent("strategy.second", component))
        with pytest.raises(ReplacementRejectedError, match="no copy"):
            runtime.step()
        assert states == [g.bit_generator.state for g in (running, component.own)]


class _NeedsItsTool(SlotComponent):
    """Report a missing tool from the check of the problem."""

    _optional_children = ("tools",)

    def __init__(self, tools: Any) -> None:
        self.tools = tools
        self.seen: list[int] = []

    def check_problem(self, problem: Any, population_size: Any) -> Any:
        self.seen.append(len(self.tools or ()))
        if not self.tools:
            raise ConfigurationError("a tool is needed")
        return ()


@pytest.mark.parametrize("writes", (False, True))
@pytest.mark.parametrize("value", (None, []))
def test_removing_a_child_runs_the_checks_of_its_parent(
    value: Any, writes: bool
) -> None:
    algorithm = baseline_ga()
    algorithm.guard = _NeedsItsTool([SlotComponent()])
    optimizer = _optimizer(DirectStrategy(3, algorithm=algorithm))
    with optimizer.create_runtime(seed=1, on_rejection="stop") as runtime:
        runtime.step()
        guard = _strategy(runtime).algorithm.guard
        guard.seen.clear()
        runtime.request(ReplaceComponent("strategy.algorithm.guard.tools", value))
        if writes:
            runtime.request(
                SetParameter("strategy.algorithm.mutation", "prob_var", 0.75)
            )
        with pytest.raises(ReplacementRejectedError, match="a tool is needed"):
            runtime.step()
        assert guard.seen == [0] and len(guard.tools) == 1
        runtime.run()


@runtime_parameters("limit")
class _LimitedMutation(MutationUniform):
    """Refuse the problem for one value of its parameter, and count the checks."""

    def __init__(self, limit: int = 1) -> None:
        super().__init__(prob_var=0.3)
        self.limit = limit
        self.checked: list[int] = []

    def check_problem(self, problem: Any, population_size: Any) -> Any:
        self.checked.append(self.limit)
        if self.limit == 2:
            raise ConfigurationError("this limit does not fit the problem")
        return ()


def test_a_problem_check_reads_the_values_in_effect_and_runs_once() -> None:
    place = "strategy.algorithm.mutation"
    algorithm = baseline_ga()
    algorithm.mutation = _LimitedMutation()
    optimizer = _optimizer(DirectStrategy(3, algorithm=algorithm))
    with optimizer.create_runtime(seed=1, on_rejection="stop") as runtime:
        runtime.step()
        placed = _strategy(runtime).algorithm.mutation
        before = len(placed.checked)
        runtime.request(SetParameter(place, "limit", 2))
        with pytest.raises(ReplacementRejectedError, match="does not fit") as raised:
            runtime.step()
        assert raised.value.recoverable is True
        assert [str(item.path) for item in raised.value.diagnostics] == [place]
        assert placed.limit == 1
        assert placed.checked[before:] == [2]
        runtime.request(ReplaceComponent(place, _LimitedMutation(2)))
        runtime.request(SetParameter(place, "limit", 3))
        runtime.step()
        entered = _strategy(runtime).algorithm.mutation
        assert (entered.limit, entered.checked) == (3, [3])
        runtime.request(ReplaceComponent(place, _LimitedMutation(4)))
        runtime.step()
        assert _strategy(runtime).algorithm.mutation.checked == [4]


class _TwoReasons(SlotComponent):
    def __init__(self) -> None:
        self.level = 1

    @updates("level")
    def _change_level(self, level: int) -> None:
        raise ConfigurationError(
            "two reasons",
            diagnostics=tuple(
                Diagnostic(
                    severity=Severity.ERROR,
                    code="component_protocol_mismatch",
                    path=Position.parse("strategy.first"),
                    message=message,
                )
                for message in ("one reason", "another reason")
            ),
        )


def test_every_reason_of_one_error_is_reported() -> None:
    with closing(commit_runtime(first=_TwoReasons(), on_rejection="stop")) as runtime:
        runtime.step()
        runtime.request(SetParameter("strategy.first", "level", 2))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert [item.message for item in raised.value.diagnostics] == [
            "another reason",
            "one reason",
        ]


def _decide_once(decide: Any) -> Any:
    class _Once:
        def decide(self, observation: Any) -> Any:
            return decide() if observation.gen == 1 else None

    return _Once()


def test_any_sequence_of_commands_reports_every_refused_one() -> None:
    commands = UserList(
        SetParameter("strategy", name, 1) for name in ("no_such_name", "no_other_name")
    )
    with _optimizer().create_runtime(seed=1, on_rejection="stop") as runtime:
        runtime.add_controller(_decide_once(lambda: commands))
        runtime.step()
        runtime.step()
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert len(raised.value.diagnostics) == 2
        assert raised.value.commands == tuple(commands)


@pytest.mark.parametrize("change", ("withdrawn", "replaced"))
@pytest.mark.parametrize("asked_before", (False, True))
def test_the_commands_of_a_refusal_hold_the_writes_in_effect(
    change: str, asked_before: bool
) -> None:
    wrong = SetParameter("strategy", "no_such_name", 1)
    with _optimizer().create_runtime(seed=1, on_rejection="stop") as runtime:

        def decide() -> list[Any]:
            pending = _strategy(runtime).algorithm.crossover.pending
            if not asked_before:
                pending.prob = 0.25
            if change == "withdrawn":
                del pending.prob
            else:
                pending.prob = 0.75
            return [wrong]

        before = _strategy(runtime).algorithm.crossover.prob
        assert before not in (0.25, 0.75)
        runtime.add_controller(_decide_once(decide))
        runtime.step()
        runtime.step()
        if asked_before:
            runtime.request(SetParameter("strategy.algorithm.crossover", "prob", 0.25))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        *kept, last = raised.value.commands
        assert last is wrong
        assert [command.value for command in kept] == (
            [] if change == "withdrawn" else [0.75]
        )
        for command in kept:
            runtime.request(command)
        runtime.step()
        rate = _strategy(runtime).algorithm.crossover.prob
        assert rate == (before if change == "withdrawn" else 0.75)


@pytest.mark.parametrize("case", ("request in decide", "not a command"))
@pytest.mark.parametrize("policy", ("stop", "continue"))
def test_a_generator_the_run_stops_reading_is_closed(case: str, policy: str) -> None:
    opened: list[Any] = []

    def generate() -> Any:
        yield None
        yield "not a command"

    with _optimizer().create_runtime(seed=1, on_rejection=policy) as runtime:

        def decide() -> Any:
            opened.append(generate())
            next(opened[0])
            if case == "request in decide":
                runtime.request(SetParameter("strategy", "no_such_name", 1))
            return opened[0]

        runtime.add_controller(_decide_once(decide))
        runtime.step()
        runtime.step()
        if case == "not a command":
            with pytest.raises(ValidationError, match="returned str"):
                runtime.step()
        elif policy == "stop":
            with pytest.raises(ReplacementRejectedError):
                runtime.step()
        else:
            with pytest.warns(RuntimeWarning, match="no_such_name"):
                runtime.step()
        assert inspect.getgeneratorstate(opened[0]) == inspect.GEN_CLOSED


def test_a_warning_turned_into_an_error_does_not_repeat_the_refusal() -> None:
    with _optimizer().create_runtime(seed=1) as runtime:
        runtime.step()
        runtime.request(ReplaceComponent("strategy.algorithm", _wrong_ga()))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(RuntimeWarning, match="refused a change"):
                runtime.step()
            assert runtime.step() is StepStatus.ADVANCED


def test_a_warning_turned_into_an_error_keeps_the_other_controllers_changes() -> None:
    with _optimizer().create_runtime(seed=1) as runtime:
        for name in ("n_offspring", "no_such_name"):
            command = SetParameter("strategy", name, 2)
            runtime.add_controller(_decide_once(lambda command=command: [command]))
        runtime.step()
        runtime.step()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            warnings.filterwarnings(
                "ignore",
                message="strategy: changing undeclared configuration",
                category=RuntimeWarning,
            )
            with pytest.raises(RuntimeWarning, match="refused a command"):
                runtime.step()
            runtime.step()
        assert _strategy(runtime).n_offspring == 2


@pytest.mark.parametrize("policy", ("stop", "continue"))
def test_a_refused_pending_write_in_a_controller_raises_and_keeps_the_queue(
    policy: str,
) -> None:
    with _optimizer().create_runtime(seed=1, on_rejection=policy) as runtime:

        def decide() -> None:
            _strategy(runtime).pending.no_such_name = 1

        runtime.add_controller(_decide_once(decide))
        runtime.step()
        runtime.step()
        runtime.request(SetParameter("strategy", "n_offspring", 2))
        with pytest.raises(ConfigurationError):
            runtime.step()
        runtime.step()
        assert _strategy(runtime).n_offspring == 2
