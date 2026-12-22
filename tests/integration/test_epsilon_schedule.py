"""The constraint relaxation written by a generation schedule."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from saealib import (
    AsyncEvaluator,
    DirectStrategy,
    EpsilonConstraintHandler,
    EpsilonSchedule,
    GenerationBasedStrategy,
    InequalityConstraint,
    LHSInitializer,
    Optimizer,
    Problem,
    ReplaceComponent,
    SerialEvaluator,
    SingleObjectiveComparator,
    linear_epsilon_schedule,
    max_gen,
)
from saealib.callback import (
    ConfigurationCommittedEvent,
    GenerationEndEvent,
    GenerationStartEvent,
)
from saealib.comparators import ConstraintRule, FeasibilityFirst
from saealib.exceptions import ConfigurationError, ReplacementRejectedError
from saealib.registry import build, to_spec


def halving(index: int) -> float:
    """Module-level schedule, so a controller spec can name it."""
    return 0.4 / (index + 1)


_SCHEDULE = linear_epsilon_schedule(eps0=0.4, n_gen=5)


class _RecordingComparator(SingleObjectiveComparator):
    def __init__(self) -> None:
        super().__init__(direction=-1.0)
        self.selections: list[float] = []

    def sort_population(self, population: Any) -> Any:
        rule = self.constraint_rule
        assert isinstance(rule, FeasibilityFirst)
        self.selections.append(round(float(rule.eps_cv), 9))
        return super().sort_population(population)


def _problem(*, constrained: bool = True, schedule: Any = _SCHEDULE) -> Problem:
    constraints = (
        [InequalityConstraint(lambda x: 0.5 - float(np.asarray(x)[0]))]
        if constrained
        else []
    )
    return Problem(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        constraints=constraints,
        handler=EpsilonConstraintHandler(schedule) if constrained else None,
    )


def _optimizer(
    *,
    surrogate: bool = False,
    constrained: bool = True,
    comparator: Any = None,
    generations: int = 5,
    schedule: Any = _SCHEDULE,
) -> Optimizer:
    strategy = GenerationBasedStrategy(gen_ctrl=1) if surrogate else DirectStrategy()
    return Optimizer(
        _problem(constrained=constrained, schedule=schedule),
        strategy=strategy,
        initializer=LHSInitializer(6, 4, 7),
        termination=max_gen(generations),
        comparator=comparator,
    )


def _trajectory(optimizer: Optimizer) -> list[tuple[Any, ...]]:
    rows: list[tuple[Any, ...]] = []
    runtime = optimizer.create_runtime(seed=7)
    try:
        for state in runtime.iterate():
            rows.append(
                (
                    state.gen,
                    state.step,
                    state.fe,
                    tuple(np.round(state.population.get_array("f").ravel(), 9)),
                    tuple(np.round(state.population.get_array("cv").ravel(), 9)),
                    tuple(np.round(state.archive.get_array("f").ravel(), 9)),
                )
            )
    finally:
        runtime.close()
    return rows


@pytest.mark.parametrize("surrogate", [False, True], ids=["direct", "generation-based"])
def test_the_schedule_controller_writes_the_epsilon_of_the_step_start(
    surrogate: bool,
) -> None:
    runtime = _optimizer(surrogate=surrogate).create_runtime(seed=7)
    observed: list[tuple[int, float]] = []
    runtime.callbacks.register(
        GenerationStartEvent,
        lambda event: observed.append(
            (
                event.ctx.gen,
                round(float(event.ctx.comparator.constraint_rule.eps_cv), 9),
            )
        ),
    )
    runtime.add_controller(EpsilonSchedule(_SCHEDULE))
    try:
        runtime.run()
    finally:
        runtime.close()

    assert observed[0][0] == 0
    for gen, epsilon in observed:
        assert epsilon == pytest.approx(round(float(_SCHEDULE(gen)), 9))


@pytest.mark.parametrize("surrogate", [False, True], ids=["direct", "generation-based"])
def test_registering_the_schedule_controller_does_not_change_the_run(
    surrogate: bool,
) -> None:
    plain = _trajectory(_optimizer(surrogate=surrogate))
    scheduled = _optimizer(surrogate=surrogate)
    runtime = scheduled.create_runtime(seed=7)
    runtime.add_controller(EpsilonSchedule(_SCHEDULE))
    rows: list[tuple[Any, ...]] = []
    try:
        for state in runtime.iterate():
            rows.append(
                (
                    state.gen,
                    state.step,
                    state.fe,
                    tuple(np.round(state.population.get_array("f").ravel(), 9)),
                    tuple(np.round(state.population.get_array("cv").ravel(), 9)),
                    tuple(np.round(state.archive.get_array("f").ravel(), 9)),
                )
            )
    finally:
        runtime.close()

    assert rows == plain


def test_the_epsilon_write_publishes_nothing() -> None:
    runtime = _optimizer().create_runtime(seed=7)
    versions: list[int] = []
    runtime.callbacks.register(
        ConfigurationCommittedEvent, lambda event: versions.append(event.version)
    )
    runtime.add_controller(EpsilonSchedule(_SCHEDULE))
    try:
        final = runtime.run()
        epsilon = runtime.optimizer.comparator.constraint_rule.eps_cv
    finally:
        runtime.close()

    assert versions == []
    assert epsilon == pytest.approx(float(_SCHEDULE(final.gen)))


def test_the_schedule_controller_reaches_the_comparator_only() -> None:
    runtime = _optimizer().create_runtime(seed=7)
    observed: list[tuple[int, float]] = []
    runtime.callbacks.register(
        GenerationStartEvent,
        lambda event: observed.append(
            (event.ctx.gen, float(event.ctx.comparator.constraint_rule.eps_cv))
        ),
    )
    runtime.add_controller(EpsilonSchedule(_SCHEDULE))
    try:
        runtime.run()
        pareto_epsilon = float(
            runtime._runtime.optimization.published.pareto_archive.eps_cv
        )
    finally:
        runtime.close()

    assert observed
    assert all(
        epsilon == pytest.approx(float(_SCHEDULE(gen))) for gen, epsilon in observed
    )
    assert pareto_epsilon == pytest.approx(0.0)


def test_the_schedule_controller_round_trips_through_to_spec() -> None:
    helper = EpsilonSchedule(halving)

    assert to_spec(build(to_spec(helper))) == to_spec(helper)


@pytest.mark.parametrize("surrogate", [False, True], ids=["direct", "generation-based"])
def test_every_selection_uses_the_schedule_of_its_generation(
    surrogate: bool,
) -> None:
    runtime = _optimizer(
        surrogate=surrogate, comparator=_RecordingComparator()
    ).create_runtime(seed=7)
    starts: list[tuple[int, float]] = []
    runtime.callbacks.register(
        GenerationStartEvent,
        lambda event: starts.append(
            (
                event.ctx.gen,
                round(float(event.ctx.comparator.constraint_rule.eps_cv), 9),
            )
        ),
    )
    runtime.add_controller(EpsilonSchedule(_SCHEDULE))
    try:
        runtime.run()
        sorts = list(runtime.optimizer.comparator.selections)
    finally:
        runtime.close()

    assert [epsilon for _, epsilon in starts] == pytest.approx(
        [round(float(_SCHEDULE(gen)), 9) for gen, _ in starts]
    )
    assert sorts[0] == pytest.approx(0.0)
    if surrogate:
        assert sorts[1:] == [epsilon for _, epsilon in starts for _ in (0, 1)]
    else:
        assert sorts[1:] == [epsilon for _, epsilon in starts]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_replacing_the_comparator_follows_the_running_schedule(
    asynchronous: bool,
) -> None:
    schedule = linear_epsilon_schedule(eps0=0.4, n_gen=3)
    evaluator = AsyncEvaluator(SerialEvaluator()) if asynchronous else None
    runtime = _optimizer(generations=3, schedule=schedule).create_runtime(
        seed=11, evaluator=evaluator, on_rejection="stop"
    )
    runtime.add_controller(EpsilonSchedule(schedule))
    thresholds: list[tuple[int, float, float]] = []
    replaced_from: list[Any] = []

    def on_start(event: Any) -> None:
        if event.ctx.gen >= 2:
            thresholds.append(
                (
                    event.ctx.gen,
                    float(event.ctx.comparator.constraint_rule.eps_cv),
                    float(schedule(event.ctx.gen)),
                )
            )

    def on_end(event: Any) -> None:
        if event.ctx.gen == 1:
            replaced_from.append(runtime.optimizer.comparator)
            runtime.request(
                ReplaceComponent(
                    "comparator", SingleObjectiveComparator(direction=-1.0)
                )
            )

    runtime.callbacks.register(GenerationStartEvent, on_start)
    runtime.callbacks.register(GenerationEndEvent, on_end)
    try:
        final = runtime.run()
        comparator = runtime.optimizer.comparator
        epsilon = float(comparator.constraint_rule.eps_cv)
        settings = type(comparator)
    finally:
        runtime.close()
        if evaluator is not None:
            evaluator.close()

    assert thresholds
    for _, observed, scheduled in thresholds:
        assert observed == pytest.approx(scheduled)
    assert replaced_from and comparator is not replaced_from[0]
    assert settings is SingleObjectiveComparator
    assert epsilon == pytest.approx(float(schedule(final.gen)))


def test_a_rejected_commit_keeps_the_published_comparator_epsilon() -> None:
    runtime = _optimizer(generations=3).create_runtime(seed=11, on_rejection="stop")
    runtime.add_controller(EpsilonSchedule(lambda _gen: 0.25))
    try:
        runtime.step()
        before_comparator = runtime.optimizer.comparator
        before = float(before_comparator.constraint_rule.eps_cv)
        version = runtime._runtime.configuration_version
        fe = runtime._runtime.optimization.observation.fe
        runtime.request(ReplaceComponent("comparator", runtime.optimizer.initializer))
        with pytest.raises(ReplacementRejectedError):
            runtime.step()
        assert runtime.optimizer.comparator is before_comparator
        assert float(
            runtime.optimizer.comparator.constraint_rule.eps_cv
        ) == pytest.approx(before)
        assert runtime._runtime.configuration_version == version
        assert runtime._runtime.optimization.observation.fe == fe
    finally:
        runtime.close()


def test_epsilon_schedule_refuses_a_rule_without_eps_cv_at_registration() -> None:
    class NoRelaxation(ConstraintRule):
        def apply(self, population):
            cv = population.get_array("cv")
            return np.where(cv > 0.0, cv, 0.0), population.get_array("f")

    problem = _problem()
    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(),
        initializer=LHSInitializer(6, 4, 7),
        termination=max_gen(2),
        comparator=SingleObjectiveComparator(
            direction=-1.0, constraint_rule=NoRelaxation()
        ),
    )
    runtime = optimizer.create_runtime(seed=7)
    try:
        with pytest.raises(ConfigurationError, match="eps_cv"):
            runtime.add_controller(EpsilonSchedule(_SCHEDULE))
    finally:
        runtime.close()


def test_feasibility_first_round_trips_with_its_eps_cv() -> None:
    rule = FeasibilityFirst(eps_cv=0.25)
    rebuilt = build(to_spec(rule))
    assert isinstance(rebuilt, FeasibilityFirst)
    assert rebuilt.eps_cv == pytest.approx(0.25)
