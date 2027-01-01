"""Orphaned parameter writes, restoration, and publication warnings."""

from __future__ import annotations

import warnings
from typing import Any

import pytest
from _support.problems import sphere_problem_bounded_by_five

from saealib import (
    ConfigurationCommittedEvent,
    Optimizer,
    ReplaceComponent,
    SetParameter,
    max_gen,
)
from saealib.algorithm import (
    GA,
    PSO,
)
from saealib.controller import ParameterSchedule
from saealib.crossover import BLXAlpha
from saealib.exceptions import ConfigurationError, ReplacementRejectedError
from saealib.initializer import LHS
from saealib.mutation import Polynomial
from saealib.parent_selection import Tournament
from saealib.strategy import Direct
from saealib.survivor_selection import Truncation


def _ga(population_size: int = 4) -> GA:
    return GA(
        BLXAlpha(prob=0.9, alpha=0.4),
        Polynomial(eta=20),
        Tournament(2),
        Truncation(),
        population_size=population_size,
    )


def _optimizer() -> Optimizer:
    return Optimizer(
        sphere_problem_bounded_by_five(),
        strategy=Direct(algorithm=_ga()),
        initializer=LHS(4, 4),
        termination=max_gen(8),
    )


def test_replacement_with_orphaned_schedule_write_warns_and_keeps_replacement(
    checked_runtime,
) -> None:
    optimizer = _optimizer()
    with checked_runtime(optimizer, seed=29) as runtime:
        runtime.add_controller(
            ParameterSchedule(
                "strategy.algorithm", "population_size", lambda ratio: 2, max_fe=20
            )
        )
        runtime.step()
        runtime.step()
        runtime.request(ReplaceComponent("strategy.algorithm", PSO()))
        with pytest.warns(RuntimeWarning, match=r"skipped write.*population_size"):
            runtime.step()
        assert isinstance(runtime.optimizer.strategy.algorithm, PSO)
        with pytest.warns(RuntimeWarning, match=r"skipped write.*population_size"):
            runtime.step()
        assert isinstance(runtime.optimizer.strategy.algorithm, PSO)


def test_orphaned_direct_write_after_replacement_is_skipped(checked_runtime) -> None:
    optimizer = _optimizer()
    with checked_runtime(optimizer, seed=37) as runtime:
        runtime.step()
        runtime.step()
        runtime.request(ReplaceComponent("strategy.algorithm", PSO()))
        runtime.step()
        assert isinstance(runtime.optimizer.strategy.algorithm, PSO)
        runtime.request(SetParameter("strategy.algorithm", "population_size", 2))
        with pytest.warns(RuntimeWarning, match=r"skipped write.*population_size"):
            runtime.step()
        with pytest.raises(ConfigurationError):
            runtime.request(SetParameter("strategy.algorithm", "no_such_parameter", 2))
        assert isinstance(runtime.optimizer.strategy.algorithm, PSO)


def test_other_invalid_controller_writes_are_still_refused(checked_runtime) -> None:
    optimizer = _optimizer()

    class InvalidWrite:
        def decide(self, state: Any) -> list[Any]:
            if state.step < 1:
                return []
            return [SetParameter("strategy.algorithm", "no_such_parameter", 1)]

    with checked_runtime(optimizer, seed=31, on_rejection="stop") as runtime:
        runtime.step()
        runtime.step()
        runtime.add_controller(InvalidWrite())
        with pytest.raises(ReplacementRejectedError):
            runtime.step()


def test_restored_parameter_is_not_treated_as_orphaned(checked_runtime) -> None:
    optimizer = _optimizer()
    with checked_runtime(optimizer, seed=41, on_rejection="stop") as runtime:
        runtime.step()
        runtime.step()
        runtime.request(ReplaceComponent("strategy.algorithm", PSO()))
        runtime.step()
        runtime.request(ReplaceComponent("strategy.algorithm", _ga()))
        runtime.step()
        assert isinstance(runtime.optimizer.strategy.algorithm, GA)
        runtime.request(SetParameter("strategy.algorithm", "population_size", 2))
        runtime.step()
        assert runtime.optimizer.strategy.algorithm.population_size == 2
        with pytest.raises(ConfigurationError):
            runtime.request(
                SetParameter(
                    "strategy.algorithm",
                    "population_size",
                    LHS(2, 2),
                )
            )


def test_restoring_replacement_applies_the_pending_scheduled_write(
    checked_runtime,
) -> None:
    optimizer = _optimizer()
    with checked_runtime(optimizer, seed=61) as runtime:
        runtime.add_controller(
            ParameterSchedule(
                "strategy.algorithm", "population_size", lambda ratio: 2, max_fe=20
            )
        )
        runtime.step()
        runtime.step()
        runtime.request(ReplaceComponent("strategy.algorithm", PSO()))
        with pytest.warns(RuntimeWarning, match=r"skipped write.*population_size"):
            runtime.step()
        runtime.request(ReplaceComponent("strategy.algorithm", _ga(5)))
        runtime.step()
        assert isinstance(runtime.optimizer.strategy.algorithm, GA)
        assert runtime.optimizer.strategy.algorithm.population_size == 2
        assert len(runtime.optimizer.observation.population) == 2


def test_restoration_with_invalid_controller_write_is_refused_before_publication(
    checked_runtime,
) -> None:
    optimizer = _optimizer()

    fired: list[str] = []

    class RestoreAndWrite:
        def decide(self, state: Any) -> list[Any]:
            if state.step < 1 or fired:
                return []
            fired.append("called")
            return [
                ReplaceComponent("strategy.algorithm", _ga(5)),
                SetParameter("strategy.algorithm", "population_size", 2),
                SetParameter("strategy.algorithm", "no_such_parameter", 2),
            ]

    with checked_runtime(optimizer, seed=63, on_rejection="stop") as runtime:
        runtime.step()
        runtime.step()
        runtime.request(ReplaceComponent("strategy.algorithm", PSO()))
        runtime.step()
        runtime.add_controller(RestoreAndWrite())
        with pytest.raises(ReplacementRejectedError):
            runtime.step()
        assert isinstance(runtime.optimizer.strategy.algorithm, PSO)


def test_component_valued_orphan_write_rolls_back_restoration_transaction(
    checked_runtime,
) -> None:
    optimizer = _optimizer()
    fired: list[str] = []

    class RestoreWithComponentValue:
        def decide(self, state: Any) -> list[Any]:
            if state.step < 1 or fired:
                return []
            fired.append("called")
            return [
                ReplaceComponent("strategy.algorithm", _ga(5)),
                SetParameter(
                    "strategy.algorithm",
                    "population_size",
                    LHS(2, 2),
                ),
            ]

    with checked_runtime(optimizer, seed=67, on_rejection="stop") as runtime:
        runtime.step()
        runtime.step()
        runtime.request(ReplaceComponent("strategy.algorithm", PSO()))
        runtime.step()
        runtime.add_controller(RestoreWithComponentValue())
        with pytest.raises(ReplacementRejectedError, match="holds a component"):
            runtime.step()
        assert isinstance(runtime.optimizer.strategy.algorithm, PSO)
        runtime.request(SetParameter("strategy.algorithm", "population_size", 2))
        with pytest.warns(RuntimeWarning, match=r"skipped write.*population_size"):
            runtime.step()
        assert isinstance(runtime.optimizer.strategy.algorithm, PSO)


def test_warning_as_error_still_delivers_configuration_event(checked_runtime) -> None:
    events: list[ConfigurationCommittedEvent] = []
    optimizer = _optimizer()
    with checked_runtime(optimizer, seed=71) as runtime:
        runtime.callbacks.register(ConfigurationCommittedEvent, events.append)
        runtime.add_controller(
            ParameterSchedule(
                "strategy.algorithm", "population_size", lambda ratio: 2, max_fe=20
            )
        )
        runtime.step()
        runtime.step()
        runtime.request(ReplaceComponent("strategy.algorithm", PSO()))
        before = len(events)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with pytest.raises(RuntimeWarning, match=r"skipped write.*population_size"):
                runtime.step()
        assert len(events) == before + 1
        assert any(
            str(change.position) == "strategy.algorithm"
            for change in events[-1].changes
        )
        assert isinstance(runtime.optimizer.strategy.algorithm, PSO)


def test_cancelled_restoration_keeps_orphan_records_of_published_tree(
    checked_runtime,
) -> None:
    optimizer = _optimizer()
    fired: list[str] = []

    class RestoreWithComponentValue:
        def decide(self, state: Any) -> list[Any]:
            if state.step < 1 or fired:
                return []
            fired.append("called")
            return [
                ReplaceComponent("strategy.algorithm", _ga(5)),
                SetParameter(
                    "strategy.algorithm",
                    "population_size",
                    LHS(2, 2),
                ),
            ]

    with checked_runtime(optimizer, seed=73, on_rejection="stop") as runtime:
        runtime.step()
        runtime.step()
        runtime.request(ReplaceComponent("strategy.algorithm", PSO()))
        runtime.step()
        assert isinstance(runtime.optimizer.strategy.algorithm, PSO)
        runtime.add_controller(RestoreWithComponentValue())
        with pytest.raises(ReplacementRejectedError, match="holds a component"):
            runtime.step()
        assert isinstance(runtime.optimizer.strategy.algorithm, PSO)
        with pytest.raises(ConfigurationError, match="holds a component"):
            runtime.request(
                SetParameter(
                    "strategy.algorithm",
                    "w",
                    LHS(2, 2),
                )
            )
        runtime.request(SetParameter("strategy.algorithm", "population_size", 2))
        with pytest.warns(RuntimeWarning, match=r"skipped write.*population_size"):
            runtime.step()
        assert isinstance(runtime.optimizer.strategy.algorithm, PSO)
