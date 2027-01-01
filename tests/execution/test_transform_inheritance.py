"""Which setting of ``with_transform`` counts for a component of a run."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.branch_templates import Caller
from _support.strategy_builders import baseline_ga
from _support.transform_probes import (
    ProbeSurrogate,
    probe_optimizer,
    probe_problem,
)

from saealib import (
    ConfigurationError,
    Optimizer,
    RandomInitializer,
    ReplaceComponent,
    SetParameter,
    max_gen,
    runtime_parameters,
)
from saealib.execution.driving import StepStatus
from saealib.surrogate.accuracy_evaluator import KFoldAccuracyEvaluator
from saealib.surrogate.manager import GlobalSurrogateManager
from saealib.surrogate.training_set import ArchiveObjectiveSet
from saealib.transform import BoundsScaling


def _is_unit(rows: np.ndarray) -> bool:
    return bool(rows.min() >= 0.0 and rows.max() <= 1.0)


PLACES = ("optimizer", "strategy", "manager", "surrogate")


@pytest.mark.parametrize(
    "scaled_at, off_at",
    [(a, b) for a in PLACES for b in (None, *PLACES) if a != b],
)
def test_the_nearest_setting_counts(
    scaled_at: str, off_at: str | None, checked_runtime: Any
) -> None:
    optimizer = probe_optimizer()
    places = {
        "optimizer": optimizer,
        "strategy": optimizer.strategy,
        "manager": optimizer.strategy.surrogate_manager,
        "surrogate": optimizer.strategy.surrogate_manager.surrogate,
    }
    places[scaled_at].with_transform(x=BoundsScaling())
    if off_at is not None:
        places[off_at].with_transform(x=None)
    with checked_runtime(optimizer, seed=0) as run:
        run.run()
        fitted = run.optimizer.strategy.surrogate_manager.surrogate.fitted
    nearer_off = off_at is not None and PLACES.index(off_at) > PLACES.index(scaled_at)
    assert _is_unit(fitted[0][0]) is not nearer_off


@runtime_parameters("level")
class _Tunable(ProbeSurrogate):
    def __init__(self, level: float = 0.0) -> None:
        super().__init__()
        self.level = level


@pytest.mark.parametrize(
    "command, unit",
    [
        (SetParameter("strategy.surrogate_manager.surrogate", "level", 1.0), True),
        (ReplaceComponent("strategy.surrogate_manager.surrogate", _Tunable()), False),
        (
            ReplaceComponent(
                "strategy.surrogate_manager.surrogate",
                _Tunable().with_transform(x=BoundsScaling()),
            ),
            True,
        ),
    ],
    ids=["parameter", "component", "component with a setting"],
)
def test_a_change_during_a_run_keeps_the_setting_of_the_held_component(
    command: Any, unit: bool, checked_runtime: Any
) -> None:
    optimizer = probe_optimizer(_Tunable(), steps=4).with_transform(x=None)
    optimizer.strategy.surrogate_manager.surrogate.with_transform(x=BoundsScaling())
    with checked_runtime(optimizer, seed=0) as run:
        run.step()
        run.step()
        run.request(command)
        run.run()
        fitted = run.optimizer.strategy.surrogate_manager.surrogate.fitted
    assert _is_unit(fitted[-1][0]) is unit


def test_a_component_of_a_run_refuses_a_new_setting() -> None:
    with probe_optimizer().create_runtime(seed=0) as run:
        run.step()
        surrogate = run.optimizer.strategy.surrogate_manager.surrogate
        with pytest.raises(ConfigurationError, match="ReplaceComponent") as refusal:
            surrogate.with_transform(x=None)
    assert refusal.value.code == "transform_during_run"


@pytest.mark.parametrize("at", ["outer", "template", "nowhere"])
@pytest.mark.parametrize("solving", [False, True])
def test_a_copied_inner_optimization_inherits_from_the_place_of_its_template(
    at: str, solving: bool, checked_runtime: Any
) -> None:
    fitted: list[np.ndarray] = []

    class _Told(ProbeSurrogate):
        def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
            fitted.append(np.array(train_x))
            super().fit(train_x, train_y)

    problem = probe_problem()
    template = probe_optimizer(_Told(), algorithm=baseline_ga(problem))

    def action(caller: Any, progress: Any) -> None:
        if solving:
            caller.solve(caller.template, key="inner", problem=problem)
            return
        copied = caller.branch(caller.template, key="inner", problem=problem)
        while copied.step_once() is not StepStatus.FINISHED:
            pass

    caller = Caller(action)
    caller.template = template
    outer = Optimizer(
        problem,
        strategy=caller,
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
    ).with_transform(x=None)
    if at != "nowhere":
        {"outer": outer, "template": template}[at].with_transform(x=BoundsScaling())
    with (
        pytest.warns(RuntimeWarning, match="transform_without_effect"),
        checked_runtime(outer, seed=1) as run,
    ):
        run.run()
    assert fitted
    assert all(_is_unit(rows) is (at != "nowhere") for rows in fitted)


class _Sized(ProbeSurrogate):
    def __init__(self, size: int = 1) -> None:
        super().__init__()
        self.size = size


def test_a_component_rebuilt_for_a_new_argument_keeps_its_setting(
    checked_runtime: Any,
) -> None:
    optimizer = probe_optimizer(_Sized(), steps=4).with_transform(x=None)
    optimizer.strategy.surrogate_manager.surrogate.with_transform(x=BoundsScaling())
    with checked_runtime(optimizer, seed=0) as run:
        run.step()
        run.step()
        before = run.optimizer.strategy.surrogate_manager.surrogate
        before.pending.size = 2
        run.run()
        after = run.optimizer.strategy.surrogate_manager.surrogate
    assert after is not before and after.size == 2
    assert _is_unit(after.fitted[-1][0])


def test_accuracy_copies_read_the_same_units(checked_runtime: Any) -> None:
    rows: list[np.ndarray] = []

    class _Logged(ProbeSurrogate):
        def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
            rows.append(np.array(train_x))
            super().fit(train_x, train_y)

    manager = GlobalSurrogateManager(
        _Logged(), ArchiveObjectiveSet(), KFoldAccuracyEvaluator(n_splits=2)
    )
    optimizer = probe_optimizer(manager=manager).with_transform(x=BoundsScaling())
    with checked_runtime(optimizer, seed=0) as run:
        run.run()
    assert {len(x) for x in rows} >= {6, 12}
    assert all(_is_unit(x) for x in rows)
