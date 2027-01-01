"""Behavior of the controller helpers on driven observations."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from saealib import (
    Controller,
    DirectStrategy,
    FixedSchedule,
    LHSInitializer,
    Optimizer,
    ParameterSchedule,
    ParetoArchive,
    Population,
    PopulationAttribute,
    Problem,
    ReplaceComponent,
    SetParameter,
    ThresholdController,
    max_gen,
)
from saealib.component.position import Position
from saealib.controller import (
    SmoothedController,
    StagnationController,
)
from saealib.exceptions import ValidationError
from saealib.execution.observation import OptimizationState
from saealib.registry import build, to_spec
from saealib.surrogate.accuracy_evaluator import SurrogateAccuracy


def _measured(state: Any) -> float:
    """Module-level measure, so a controller spec can name it."""
    del state
    return 1.0


def _problem() -> Problem:
    return Problem(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[],
    )


def _state(
    *,
    step: int = 0,
    gen: int = 0,
    accuracy: dict[str, Any] | None = None,
) -> OptimizationState:
    problem = _problem()
    attributes = [
        PopulationAttribute("x", np.float64, (2,), np.nan),
        PopulationAttribute("f", np.float64, (1,), np.nan),
        PopulationAttribute("id", np.int64, (), -1),
    ]
    rows = {
        "x": np.zeros((1, 2)),
        "f": np.zeros((1, 1)),
        "id": np.full(1, -1, dtype=np.int64),
    }
    population = Population(attributes, 4)
    archive = Population(attributes, 4)
    population.extend(rows)
    archive.extend(rows)
    return OptimizationState(
        step=step,
        gen=gen,
        fe=0,
        remaining_fe=None,
        decision_count=0,
        population=population,
        archive=archive,
        pareto_archive=ParetoArchive(
            attributes, 4, direction=problem.direction, constraints=[]
        ),
        problem=problem,
        direction=problem.direction,
        n_obj=problem.n_obj,
        entropy=0,
        seed=0,
        derivation_version=1,
        explicit_seeds=(),
        data={},
        position=Position.root(),
        comparator=None,
        surrogate_accuracy={} if accuracy is None else accuracy,
    )


def test_fixed_schedule_emits_the_commands_of_the_keyed_counter() -> None:
    command = SetParameter("strategy", "evaluation_ratio", 0.5)
    schedule = FixedSchedule({1: [command]})

    assert schedule.decide(_state(step=0)) == ()
    assert schedule.decide(_state(step=1)) == (command,)
    assert FixedSchedule({0: [command]}, key="gen").decide(_state(step=1, gen=0)) == (
        command,
    )
    assert FixedSchedule({0: [command]}).decide(_state(step=1, gen=0)) == ()


def test_fixed_schedule_rejects_an_unknown_counter() -> None:
    with pytest.raises(ValidationError):
        FixedSchedule({}, key="fe")


def test_fixed_schedule_keeps_its_time_axis_and_has_no_state_key() -> None:
    controller = FixedSchedule({}, key="gen")

    assert controller.key == "gen"
    assert not hasattr(controller, "state_keys")


def test_threshold_controller_selects_the_level_the_metric_reaches() -> None:
    low, mid, high = object(), object(), object()
    controller = ThresholdController(
        position="strategy", levels=[(0.0, low), (0.5, mid), (0.9, high)]
    )

    def command(value: float) -> Any:
        state = _state(
            accuracy={
                "strategy.surrogate_manager": SurrogateAccuracy(
                    metrics={"spearman": value}, n_samples=8
                )
            }
        )
        return controller.decide(state)[0]

    assert command(0.1).component is low
    assert command(0.6).component is mid
    assert command(0.95).component is high
    assert command(float("nan")).component is low
    missing = controller.decide(_state())[0]
    assert cast(Any, missing).component is low
    assert cast(Any, missing).position == "strategy"


def test_threshold_controller_reads_the_named_source() -> None:
    low, high = object(), object()
    controller = ThresholdController(
        position="strategy",
        levels=[(0.0, low), (0.5, high)],
        source="islands[0].strategy.surrogate_manager",
    )
    state = _state(
        accuracy={
            "strategy.surrogate_manager": SurrogateAccuracy(metrics={"spearman": 0.0}),
            "islands[0].strategy.surrogate_manager": SurrogateAccuracy(
                metrics={"spearman": 0.9}
            ),
        }
    )

    assert cast(Any, controller.decide(state)[0]).component is high


def test_threshold_controller_reads_the_named_metric() -> None:
    low, high = object(), object()
    controller = ThresholdController(
        position="strategy",
        levels=[(0.0, low), (0.5, high)],
        metric="r2",
    )
    state = _state(
        accuracy={
            "strategy.surrogate_manager": SurrogateAccuracy(
                metrics={"spearman": 0.0, "r2": 0.9}
            )
        }
    )

    assert cast(Any, controller.decide(state)[0]).component is high


def test_threshold_controller_requires_ascending_levels() -> None:
    with pytest.raises(ValidationError):
        ThresholdController(
            position="strategy", levels=[(0.5, object()), (0.1, object())]
        )
    with pytest.raises(ValidationError):
        ThresholdController(position="strategy", levels=[])


def test_smoothed_controller_writes_the_mapped_parameter_and_keeps_its_state() -> None:
    controller = SmoothedController(gm_max=5, gm_min=0, update_rate=0.5)

    first = cast(Any, controller.decide(_state())[0])
    assert isinstance(first, SetParameter)
    assert first.position == "strategy"
    assert first.name == "gen_ctrl"
    assert first.value == round((1.0 - 0.5) * 5)
    assert controller.smoothed_error == pytest.approx(0.5)

    state = _state(
        accuracy={
            "strategy.surrogate_manager": SurrogateAccuracy(metrics={"spearman": 1.0})
        }
    )
    second = cast(Any, controller.decide(state)[0])
    assert second.value == round((1.0 - 0.25) * 5)
    assert controller.smoothed_error == pytest.approx(0.25)


def test_smoothed_controllers_do_not_share_their_state() -> None:
    first = SmoothedController()
    second = SmoothedController(initial_error=0.25)
    state = _state(
        accuracy={
            "strategy.surrogate_manager": SurrogateAccuracy(metrics={"spearman": 1.0})
        }
    )

    first.decide(state)
    second.decide(state)

    assert first.smoothed_error == pytest.approx(0.25)
    assert second.smoothed_error == pytest.approx(0.125)
    assert not hasattr(first, "state_keys")


def test_smoothed_controller_rejects_a_rate_outside_the_unit_interval() -> None:
    with pytest.raises(ValidationError):
        SmoothedController(update_rate=0.0)


def test_stagnation_controller_fires_once_per_patience_window() -> None:
    command = SetParameter("comparator.constraint_rule", "eps_cv", 0.2)
    controller = StagnationController(
        patience=2, commands=[command], measure=lambda current: 1.0
    )

    fired: list[int] = []
    for step in range(5):
        if controller.decide(_state(step=step)):
            fired.append(step)

    assert fired == [2, 4]
    assert controller.best == pytest.approx(1.0)
    assert controller.last_improvement_step == 4
    assert not hasattr(controller, "state_keys")


def test_stagnation_controller_restarts_its_window_on_improvement() -> None:
    measures = {0: 1.0, 1: 2.0, 2: 2.0, 3: 3.0, 4: 3.0}
    controller = StagnationController(
        patience=2,
        commands=[SetParameter("comparator.constraint_rule", "eps_cv", 0.2)],
        measure=lambda current: measures[current.step],
    )

    fired: list[int] = []
    for step in range(5):
        if controller.decide(_state(step=step)):
            fired.append(step)

    assert fired == []
    assert controller.best == pytest.approx(3.0)
    assert controller.last_improvement_step == 3


def test_stagnation_controller_requires_a_measure() -> None:
    with pytest.raises(TypeError):
        cast(Any, StagnationController)(patience=2, commands=[])


def test_every_helper_round_trips_through_to_spec() -> None:
    helpers: list[Controller] = [
        FixedSchedule({1: [SetParameter("comparator.constraint_rule", "eps_cv", 0.5)]}),
        FixedSchedule({}, key="gen"),
        ThresholdController(
            position="strategy", levels=[(0.0, "fallback"), (1.0, "primary")]
        ),
        SmoothedController(),
        StagnationController(patience=2, commands=[], measure=_measured),
    ]

    for helper in helpers:
        spec = to_spec(helper)
        assert to_spec(build(spec)) == spec


def test_add_controller_requires_a_callable_decide() -> None:
    optimizer = Optimizer(
        _problem(),
        strategy=DirectStrategy(),
        initializer=LHSInitializer(3, 2),
        termination=max_gen(2),
    )
    runtime = optimizer.create_runtime(seed=1)
    try:
        with pytest.raises(ValidationError):
            runtime.add_controller(object())
    finally:
        runtime.close()


def test_a_registered_controller_keeps_its_constructor_arguments() -> None:
    controller = ThresholdController(
        position="surrogate_manager", levels=[(0.0, "fallback"), (0.5, "primary")]
    )

    assert vars(controller)["position"] == "surrogate_manager"
    assert controller.source == "strategy.surrogate_manager"
    assert not hasattr(controller, "contract")
    assert not hasattr(controller, "slot")
    assert isinstance(FixedSchedule({}).decide(_state()), tuple)


def test_a_replacement_command_names_the_position_and_component() -> None:
    command = ReplaceComponent("strategy", "strategy")

    assert command.position == "strategy"
    assert command.component == "strategy"
    with pytest.raises(ValidationError):
        ReplaceComponent("", "strategy")
    with pytest.raises(ValidationError):
        SetParameter("strategy", "", 1)


@pytest.mark.parametrize(
    "options",
    [
        {"update_rate": float("nan")},
        {"update_rate": float("inf")},
        {"update_rate": True},
        {"gm_max": float("nan")},
        {"gm_min": float("nan")},
        {"gm_min": -1},
        {"gm_max": 1.5},
        {"gm_min": 3, "gm_max": 2},
        {"initial_error": float("nan")},
        {"initial_error": -0.1},
        {"initial_error": 1.1},
    ],
)
def test_smoothed_controller_refuses_invalid_thresholds(options) -> None:
    with pytest.raises(ValidationError):
        SmoothedController(**options)


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.1, float("nan"), float("inf"), True])
def test_smoothed_controller_update_rate_message_names_its_range(bad) -> None:
    with pytest.raises(ValidationError) as raised:
        SmoothedController(update_rate=bad)
    message = str(raised.value)
    assert "update_rate" in message
    assert "(0, 1]" in message
    assert repr(bad) in message


def test_parameter_schedule_writes_ratio_and_state_values() -> None:
    ratios: list[float] = []

    def by_ratio(ratio: float) -> int:
        ratios.append(ratio)
        return max(1, round(4 * (1.0 - ratio)))

    controller = ParameterSchedule(
        "strategy.algorithm", "population_size", by_ratio, max_fe=10
    )
    first = controller.decide(cast(Any, SimpleNamespace(fe=2)))
    second = controller.decide(cast(Any, SimpleNamespace(fe=20)))
    assert [cast(SetParameter, command).value for command in first] == [3]
    assert [cast(SetParameter, command).value for command in second] == [1]
    assert ratios == [0.2, 1.0]

    by_state = ParameterSchedule(
        "strategy.algorithm", "population_size", lambda state: state.fe + 1
    )
    command = cast(Any, by_state.decide(cast(Any, SimpleNamespace(fe=7))))[0]
    assert isinstance(command, SetParameter)
    assert (command.position, command.name, command.value) == (
        "strategy.algorithm",
        "population_size",
        8,
    )

    alias = ParameterSchedule(
        "strategy.algorithm", "population_size", value=lambda ratio: ratio, max_fe=4
    )
    assert cast(Any, alias.decide(cast(Any, SimpleNamespace(fe=1))))[
        0
    ].value == pytest.approx(0.25)


@pytest.mark.parametrize(
    ("kwargs"),
    [
        {"schedule": None},
        {"schedule": 3},
        {"schedule": lambda value: value, "max_fe": 0},
        {"schedule": lambda value: value, "max_fe": -2},
        {"schedule": lambda value: value, "max_fe": float("nan")},
        {"schedule": lambda value: value, "max_fe": True},
    ],
)
def test_parameter_schedule_rejects_invalid_arguments(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="ParameterSchedule"):
        ParameterSchedule("strategy.algorithm", "population_size", **kwargs)
