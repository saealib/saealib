"""Property checks on bundled controllers driven by observation sequences."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from saealib import (
    SetParameter,
    linear_epsilon_schedule,
)
from saealib.controller import (
    EpsilonSchedule,
    FixedSchedule,
    Smoothed,
    Stagnation,
    Threshold,
)
from saealib.surrogate.accuracy_evaluator import AccuracyEvaluator, SurrogateAccuracy

_METRICS = ("spearman", "r2", "rmse")
_VALUES = (-1.5, -0.2, 0.0, 0.25, 0.5, 0.9, 1.0, 2.0)
_SEQ = st.lists(
    st.tuples(st.integers(0, 9), st.integers(0, 5), st.integers(0, 7)),
    min_size=1,
    max_size=5,
)


def _accuracy(kind: int, code: int) -> dict[str, Any]:
    value = _VALUES[code]
    if kind == 0:
        return {}
    if kind == 1:
        return {"strategy.surrogate_manager": None}
    if kind == 2:
        metrics: dict[str, Any] = {}
    elif kind == 3:
        metrics = {metric: value for metric in _METRICS}
    elif kind == 4:
        metrics = {metric: float("nan") for metric in _METRICS}
    else:
        metrics = {metric: float("inf") for metric in _METRICS}
    return {"strategy.surrogate_manager": SurrogateAccuracy(metrics=metrics)}


def _metric(kind: int, code: int) -> float:
    if kind == 3:
        return _VALUES[code]
    return math.inf if kind == 5 else math.nan


def _state(step, gen, kind, code):
    return SimpleNamespace(step=step, gen=gen, surrogate_accuracy=_accuracy(kind, code))


def _commands(commands: Sequence[Any]) -> tuple[Any, ...]:
    return tuple(
        (
            type(command).__name__,
            command.position,
            getattr(command, "name", None),
            getattr(command, "value", getattr(command, "component", None)),
        )
        for command in commands
    )


def _run(
    controller: Any,
    sequence: Sequence[tuple[int, int, int]],
    measures: Sequence[float] | None = None,
) -> list[tuple[Any, ...]]:
    if measures is not None:
        controller.measure = lambda state, m=measures: m[state.step]
    return [
        _commands(controller.decide(_state(step, gen, kind, code)))
        for step, (gen, kind, code) in enumerate(sequence)
    ]


def _same(factory: Any, sequence: Any, measures: Any = None) -> Any:
    first, second = (
        _run(factory(), sequence, measures),
        _run(factory(), sequence, measures),
    )
    assert first == second
    return first


@given(sequence=_SEQ, key=st.sampled_from(("step", "gen")))
def test_fixed_schedule_emits_the_keyed_commands(
    sequence: list[tuple[int, int, int]], key: str
) -> None:
    schedule = {
        index: (SetParameter("strategy", "ratio", float(index)),) for index in range(6)
    }
    controller = FixedSchedule(schedule, key=key)
    assert controller.key == key
    observed = _run(controller, sequence)
    for step, ((gen, _, _), output) in enumerate(zip(sequence, observed)):
        index = step if key == "step" else gen
        assert output == _commands(schedule.get(index, ()))
    assert _same(lambda: FixedSchedule(schedule, key=key), sequence) == observed


@given(sequence=_SEQ)
def test_threshold_controller_selects_the_highest_reached_level(
    sequence: list[tuple[int, int, int]],
) -> None:
    bounds, markers = (0.0, 0.5, 0.9), ("low", "mid", "high")
    levels = list(zip(bounds, markers))
    factory = lambda: Threshold(position="strategy", levels=levels)  # noqa: E731
    observed = _run(factory(), sequence)
    for (_, kind, code), output in zip(sequence, observed):
        value = _metric(kind, code)
        expected = markers[0]
        if math.isfinite(value):
            for bound, marker in zip(bounds, markers):
                if value >= bound:
                    expected = marker
        assert output == (("ReplaceComponent", "strategy", None, expected),)
    assert _same(factory, sequence) == observed


@pytest.mark.parametrize("metric", _METRICS)
@given(
    sequence=_SEQ,
    gm_min=st.integers(0, 2),
    gm_max=st.integers(3, 7),
    rate=st.floats(0.05, 1.0, allow_nan=False, allow_infinity=False),
    initial_error=st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False),
)
def test_smoothed_controller_updates_its_error_within_bounds(
    metric: str,
    sequence: list[tuple[int, int, int]],
    gm_min: int,
    gm_max: int,
    rate: float,
    initial_error: float,
) -> None:
    factory = lambda: Smoothed(  # noqa: E731
        gm_max=gm_max,
        gm_min=gm_min,
        update_rate=rate,
        metric=metric,
        initial_error=initial_error,
    )
    controller, smoothed = factory(), initial_error
    observed = _run(controller, sequence)
    expected_commands = []
    for _, kind, code in sequence:
        value = _metric(kind, code)
        if math.isfinite(value):
            error = (
                0.5 * (1.0 - value)
                if metric in {"spearman", "r2"}
                else max(0.0, min(1.0, value))
            )
            smoothed = (1.0 - rate) * smoothed + rate * error
        expected = max(gm_min, min(gm_max, round((1.0 - smoothed) * gm_max)))
        expected_commands.append((("SetParameter", "strategy", "gen_ctrl", expected),))
    assert observed == expected_commands
    assert controller.smoothed_error == pytest.approx(smoothed)
    assert all(gm_min <= output[0][3] <= gm_max for output in observed)
    assert all(type(output[0][3]) is int for output in observed)
    assert _same(factory, sequence) == observed


@given(
    sequence=_SEQ,
    measure_codes=st.lists(st.integers(-2, 2), min_size=8, max_size=8),
    patience=st.integers(1, 4),
)
def test_stagnation_controller_respects_its_patience(
    sequence: list[tuple[int, int, int]],
    measure_codes: list[int],
    patience: int,
) -> None:
    measures = [float(value) for value in measure_codes[: len(sequence)]]
    commands = (SetParameter("comparator.constraint_rule", "eps_cv", 0.25),)
    factory = lambda: Stagnation(  # noqa: E731
        patience=patience,
        commands=commands,
        measure=lambda state, m=measures: m[state.step],
    )
    best = last = None
    expected: list[tuple[Any, ...]] = []
    fired: list[int] = []
    observed = _run(factory(), sequence, measures)
    for step, measure in enumerate(measures):
        if best is None or last is None or measure > best:
            best, last = measure, step
            expected.append(())
        elif step - last >= patience:
            last = step
            fired.append(step)
            expected.append(_commands(commands))
        else:
            expected.append(())
    assert observed == expected
    assert all(
        current - previous >= patience
        for previous, current in itertools.pairwise(fired)
    )
    assert _same(factory, sequence, measures) == observed


@given(sequence=_SEQ)
def test_epsilon_schedule_writes_the_schedule_value(
    sequence: list[tuple[int, int, int]],
) -> None:
    schedule = linear_epsilon_schedule(eps0=0.4, n_gen=5)
    factory = lambda: EpsilonSchedule(schedule)  # noqa: E731
    observed = _run(factory(), sequence)
    for (gen, _, _), output in zip(sequence, observed):
        assert output == (
            (
                "SetParameter",
                "comparator.constraint_rule",
                "eps_cv",
                float(schedule(gen)),
            ),
        )
        assert math.isfinite(output[0][3])
    assert _same(factory, sequence) == observed


class _ScriptedAccuracy(AccuracyEvaluator):
    def __init__(self, values):
        super().__init__()
        self.values = tuple(float(value) for value in values)
        self.calls = 0

    def evaluate(self, surrogate, train_x, train_y):
        del surrogate, train_y
        value = self.values[min(self.calls, len(self.values) - 1)]
        self.calls += 1
        return SurrogateAccuracy(
            metrics={"spearman": 0.5, "rmse": value, "r2": 0.5},
            n_samples=len(train_x),
        )


def _surrogate_parts(accuracy):
    from saealib import Problem
    from saealib.algorithm import GA
    from saealib.crossover import BLXAlpha
    from saealib.mutation import Uniform
    from saealib.parent_selection import Sequential
    from saealib.surrogate import RBF
    from saealib.surrogate.manager import Local
    from saealib.surrogate.rbf_kernel import Gaussian
    from saealib.survivor_selection import Truncation

    problem = Problem(
        func=lambda x: 100.0 * float(np.sum((np.asarray(x) - 0.3) ** 2)),
        dim=3,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0] * 3,
        ub=[2.0] * 3,
    )

    def ga():
        return GA(
            crossover=BLXAlpha(0.7, 0.4),
            mutation=Uniform(prob=0.3),
            parent_selection=Sequential(),
            survivor_selection=Truncation(),
        )

    def manager():
        return Local(
            RBF(kernel=Gaussian()),
            accuracy_evaluator=accuracy,
        )

    return problem, ga, manager


def test_smoothed_controller_does_not_lock_at_zero_on_generation_based():
    from saealib import (
        Optimizer,
        max_fe,
    )
    from saealib.acquisition import MeanPrediction
    from saealib.controller import Smoothed
    from saealib.initializer import LHS
    from saealib.strategy import GenerationBased
    from saealib.surrogate import RBF
    from saealib.surrogate.manager import Global
    from saealib.surrogate.rbf_kernel import Gaussian

    accuracy = _ScriptedAccuracy((20.0, 20.0, 20.0, 20.0, 0.0))
    problem, ga, _ = _surrogate_parts(accuracy)
    optimizer = Optimizer(
        problem,
        strategy=GenerationBased(
            gen_ctrl=3,
            algorithm=ga(),
            surrogate_manager=Global(
                RBF(kernel=Gaussian()), accuracy_evaluator=accuracy
            ),
            acquisition=MeanPrediction(),
        ),
        initializer=LHS(15, 10),
        termination=max_fe(150),
    )
    with optimizer.create_runtime(seed=0) as runtime:
        runtime.add_controller(Smoothed(metric="rmse"))
        values = [int(runtime.optimizer.strategy.gen_ctrl) for _ in runtime.iterate()]
    if 0 not in values:
        pytest.fail(f"the poor accuracy did not lower the parameter to 0: {values}")
    assert any(values[values.index(0) :])


def test_smoothed_controller_recovers_when_it_sets_ib_evaluation_ratio_to_zero():
    from saealib import (
        Optimizer,
        max_fe,
    )
    from saealib.acquisition import MeanPrediction
    from saealib.controller import Smoothed
    from saealib.initializer import LHS
    from saealib.strategy import IndividualBased

    problem, ga, manager = _surrogate_parts(_ScriptedAccuracy((0.1,)))
    optimizer = Optimizer(
        problem,
        strategy=IndividualBased(
            evaluation_ratio=0.1,
            algorithm=ga(),
            surrogate_manager=manager(),
            acquisition=MeanPrediction(),
        ),
        initializer=LHS(15, 10),
        termination=max_fe(200),
    )
    runtime = optimizer.create_runtime(seed=0)
    runtime.add_controller(
        Smoothed(
            position="strategy",
            name="evaluation_ratio",
            gm_max=1,
            gm_min=0,
            metric="spearman",
        )
    )
    values: list[float] = []
    try:
        for _state in itertools.islice(runtime.iterate(), 12):
            values.append(float(runtime.optimizer.strategy.evaluation_ratio))
    finally:
        runtime.close()
    assert 0.0 in values
    zeros = [index for index, value in enumerate(values) if value == 0.0]
    assert any(value > 0.0 for value in values[zeros[0] + 1 :])


def test_smoothed_controller_refuses_a_metric_the_accuracy_does_not_report():
    from saealib.controller import Smoothed
    from saealib.exceptions import ValidationError

    controller = Smoothed(metric="spearmann")

    def decide(accuracy):
        state: Any = SimpleNamespace(
            surrogate_accuracy={"strategy.surrogate_manager": accuracy}
        )
        return controller.decide(state)

    before = decide(None)[0].value
    assert decide(SurrogateAccuracy(n_samples=0))[0].value == before
    with pytest.raises(ValidationError, match=r"'spearmann'.*'spearman', 'rmse'"):
        decide(SurrogateAccuracy(metrics={"spearman": 1.0, "rmse": 0.0}, n_samples=3))
