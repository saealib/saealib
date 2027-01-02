"""A particle swarm in which some particles get no value."""

from __future__ import annotations

import contextlib
import itertools
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from _support.collection_helpers import (
    SURROGATE_SOURCE_CODE,
    TRUE_SOURCE_CODE,
    UNKNOWN_SOURCE_CODE,
    constraint_source_codes,
)
from _support.strategy_builders import baseline_ga, rbf_surrogate_manager
from _support.warnings import assert_runtime_warnings

from saealib import (
    InequalityConstraint,
    Optimizer,
    PostAskEvent,
    Problem,
    ReplaceComponent,
    max_gen,
)
from saealib.acquisition import MeanPrediction
from saealib.algorithm import PSO
from saealib.evaluation_planner import (
    EvaluationPlan,
    EvaluationPlanner,
    Ratio,
    TopK,
)
from saealib.evaluator import Serial
from saealib.exceptions import ValidationError
from saealib.execution.islands import Islands
from saealib.execution.step_status import StepStatus
from saealib.feedback import (
    ComparatorWorstFallback,
    FeedbackResult,
    Mixed,
    NoFeedback,
    TrueOnly,
)
from saealib.initializer import LHS
from saealib.population import Population
from saealib.strategy import (
    Direct,
    GenerationBased,
    IndividualBased,
    OptimizationStrategy,
    PreSelection,
    Proposal,
)
from saealib.surrogate.training_set import (
    LevelBased,
    ReferencePointComparison,
    TopKBipartition,
)
from saealib.transition import (
    EvaluateRows,
    Transition,
)

N = 8


class _FirstRows(EvaluationPlanner):
    """Evaluate the first ``count`` candidates only."""

    def __init__(self, count: int = 3) -> None:
        self.count = count

    def plan(
        self,
        candidates: Any,
        acquisition: Any,
    ) -> EvaluationPlan:
        del acquisition
        ids = np.asarray(candidates.get_array("id"), dtype=np.int64)[: self.count]
        return EvaluationPlan.of(ids) if len(ids) else EvaluationPlan()


class _OwnTell(PSO):
    def tell(self, population, offspring, feedback, *, comparator):
        population = super().tell(
            population, offspring, feedback, comparator=comparator
        )
        return population


class _CallsSuperAsk(PSO):
    def ask(self, population, archive, *, n_offspring, comparator):
        return super().ask(
            population, archive, n_offspring=n_offspring, comparator=comparator
        )


class _OwnAsk(PSO):
    def ask(self, population, archive, *, n_offspring, comparator):
        del archive, n_offspring
        best = population.get_array("x")[comparator.sort_population(population)[0]]
        assert np.isfinite(best).all()
        candidates = population.extract(np.arange(len(population)))
        candidates.update_array("x", 0.5 * (candidates.get_array("x") + best) + 0.01)
        candidates.update_array("f", np.full((len(candidates), 1), np.nan))
        fresh = population.empty_like(capacity=len(candidates))
        fresh.extend(
            {k: candidates.get_array(k) for k in population.schema if k != "id"}
        )
        return fresh


def _objective(x: Any) -> float:
    return float(np.sum((np.asarray(x) - 0.7) ** 2))


def _constraint(x: Any) -> float:
    return float(x[0] + x[1] + 1.0)


def _problem(func: Any = _objective) -> Problem:
    return Problem(
        func,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-50.0, -50.0],
        ub=[50.0, 50.0],
        constraints=[InequalityConstraint(_constraint)],
    )


def _optimizer(strategy: Any, problem: Problem | None = None, steps: int = 4) -> Any:
    return Optimizer(
        _problem() if problem is None else problem,
        strategy=strategy,
        initializer=LHS(N, N),
        termination=max_gen(steps),
    )


def _scored(cls: Any, *args: Any, training_set: Any = None, **options: Any) -> Any:
    manager = rbf_surrogate_manager()
    if training_set is not None:
        manager = type(manager)(manager.surrogate, training_set=training_set)
    options.setdefault("algorithm", PSO())
    return cls(
        *args, surrogate_manager=manager, acquisition=MeanPrediction(), **options
    )


def _swarm(count: int = 3, algorithm: Any = None) -> Direct:
    return Direct(
        algorithm=PSO() if algorithm is None else algorithm,
        evaluation_planner=_FirstRows(count),
    )


def _column(rows: Any, name: str) -> np.ndarray:
    return np.array(rows.get_array(name), copy=True)


def _without_value(rows: Any) -> np.ndarray:
    return np.isnan(_column(rows, "f")[:, 0])


def _check_swarm(before: Any, after: Any) -> int:
    """Check one generation and return how many particles got no value."""
    moved = _column(before, "x") + _column(after, "velocity")
    np.testing.assert_allclose(_column(after, "x"), np.clip(moved, -50.0, 50.0))
    assert np.any(_column(after, "velocity") != 0.0, axis=1).sum() >= N - 1
    missing = _without_value(after)
    assert np.isnan(_column(after, "g")[missing]).all()
    assert np.isposinf(_column(after, "cv")[missing]).all()
    assert (_column(after, "objective_source")[missing] == 255).all()
    for x, f in zip(_column(after, "x")[~missing], after.f[~missing], strict=True):
        assert f[0] == pytest.approx(_objective(x))
    first = np.isnan(_column(before, "pbest_f")[:, 0])
    for best, own in (("pbest_x", "x"), ("pbest_f", "f")):
        expected = _column(before, best)
        expected[first] = _column(before, own)[first]
        np.testing.assert_array_equal(_column(after, best)[missing], expected[missing])
    for x, f in zip(_column(after, "pbest_x"), after.pbest_f, strict=True):
        assert f[0] == pytest.approx(_objective(x))
    return int(missing.sum())


_STRATEGIES = {
    "direct": lambda: _swarm(),
    "direct_mixed": lambda: Direct(
        algorithm=PSO(),
        evaluation_planner=_FirstRows(),
        feedback=Mixed(),
    ),
    "pre_selection": lambda: _scored(PreSelection, N, 3),
    "pre_selection_topk": lambda: _scored(
        PreSelection, N, 3, evaluation_planner=TopK(3)
    ),
    "individual_true_only": lambda: _scored(IndividualBased, 0.4, feedback=TrueOnly()),
    "individual_labels": lambda: _scored(
        IndividualBased, 0.4, training_set=TopKBipartition()
    ),
    "generation_topk": lambda: _scored(GenerationBased, 0, evaluation_planner=TopK(3)),
    "generation_ratio": lambda: _scored(
        GenerationBased, 0, evaluation_planner=Ratio(0.4)
    ),
    "super_ask": lambda: _swarm(algorithm=_CallsSuperAsk()),
}


@pytest.mark.parametrize("name", sorted(_STRATEGIES))
def test_particles_without_value_move_and_keep_their_personal_best(
    name: str, checked_runtime: Any
) -> None:
    with checked_runtime(_optimizer(_STRATEGIES[name]()), seed=1) as runtime:
        states = list(runtime.iterate())
    assert len(states) == 5
    for before, after in itertools.pairwise(states):
        assert _check_swarm(before.population, after.population) == N - 3
        assert not np.isnan(after.archive.f).any()
        assert after.fe == before.fe + 3


@pytest.mark.parametrize("planner", [TopK(3), Ratio(0.4)])
def test_surrogate_generations_precede_a_partly_evaluated_generation(
    planner: Any, checked_runtime: Any
) -> None:
    strategy = _scored(GenerationBased, 1, evaluation_planner=planner)
    with checked_runtime(_optimizer(strategy), seed=1) as runtime:
        states = list(runtime.iterate())
    assert [state.gen for state in states] == [0, 2, 4]
    for before, after in itertools.pairwise(states):
        assert (before.population.x != after.population.x).any(axis=1).all()
        assert _without_value(after.population).sum() == N - 3


@pytest.mark.parametrize(
    "strategy",
    [
        lambda: _swarm(0),
        lambda: Direct(algorithm=PSO(), feedback=NoFeedback()),
    ],
    ids=["nothing_evaluated", "values_withheld"],
)
def test_a_swarm_that_receives_no_value_moves(
    strategy: Any, checked_runtime: Any
) -> None:
    with checked_runtime(_optimizer(strategy()), seed=1) as runtime:
        states = list(runtime.iterate())
    assert len(states) == 5
    for before, after in itertools.pairwise(states):
        assert _check_swarm(before.population, after.population) == N


def test_a_failed_evaluation_leaves_the_particle_without_value(
    checked_runtime: Any,
) -> None:
    calls = [0]

    def func(x: Any) -> float:
        calls[0] += 1
        if calls[0] > N and calls[0] % 5 == 0:
            raise RuntimeError("row exploded")
        return _objective(x)

    optimizer = _optimizer(Direct(algorithm=PSO()), _problem(func))
    with (
        pytest.warns(RuntimeWarning, match="row exploded"),
        checked_runtime(
            optimizer, seed=1, evaluator=Serial(on_failure="skip")
        ) as runtime,
    ):
        states = list(runtime.iterate())
    missing = [
        _check_swarm(before.population, after.population)
        for before, after in itertools.pairwise(states)
    ]
    assert sum(missing) == calls[0] // 5 - N // 5
    assert min(missing) > 0


def test_mixed_feedback_updates_personal_bests_from_predictions(
    checked_runtime: Any,
) -> None:
    strategy = _scored(IndividualBased, 0.4)
    with checked_runtime(_optimizer(strategy), seed=1) as runtime:
        runtime.run()
        rows = runtime.optimizer.observation.population
    assert not _without_value(rows).any()
    assert np.isfinite(rows.get_array("cv")).all()
    assert 1 in rows.get_array("pbest_source")


def test_covered_candidates_ignore_prefilled_constraint_codes(
    checked_runtime: Any,
) -> None:
    class _PrefilledSwarm(PSO):
        _takes_rows_without_value = True

        def ask(self, population, archive, *, n_offspring, comparator):
            candidates = super().ask(
                population,
                archive,
                n_offspring=n_offspring,
                comparator=comparator,
            )
            candidates.update_array(
                "_constraint_source",
                np.full(len(candidates), 2, dtype=np.uint8),
            )
            return candidates

    strategy = Direct(algorithm=_PrefilledSwarm(), evaluation_planner=_FirstRows(3))
    with checked_runtime(_optimizer(strategy, steps=1), seed=1) as runtime:
        runtime.run()
        rows = runtime.optimizer.observation.population
    codes = constraint_source_codes(rows)
    assert set(codes) <= {TRUE_SOURCE_CODE, UNKNOWN_SOURCE_CODE}
    assert TRUE_SOURCE_CODE in codes
    assert UNKNOWN_SOURCE_CODE in codes


def test_rows_without_value_rank_after_infeasible_rows(checked_runtime: Any) -> None:
    ranked = 0
    with checked_runtime(_optimizer(_swarm()), seed=1) as runtime:
        for state in runtime.iterate():
            rows = state.population
            missing = _without_value(rows)
            order = runtime.optimizer.comparator.sort_population(rows)
            assert missing[order].tolist() == sorted(missing.tolist())
            ranked += int((rows.cv[~missing] > 0.0).any() and missing.any())
    assert ranked


def test_history_summary_leaves_out_rows_without_value(checked_runtime: Any) -> None:
    options = {"seed": 1, "record": ("summary",)}
    with checked_runtime(_optimizer(_swarm()), **options) as runtime:
        states = list(runtime.iterate())
        summary = runtime.histories[0].history.table("summary")
        for row, state in enumerate(states):
            cv = state.population.cv[~_without_value(state.population)]
            assert summary.get("min_cv")[row] == cv.min()
            assert summary.get("feasible_ratio")[row] == np.mean(cv == 0.0)


def test_a_subclass_with_its_own_ask_moves_and_ranks_with_the_comparator(
    checked_runtime: Any,
) -> None:
    with checked_runtime(_optimizer(_swarm(algorithm=_OwnAsk())), seed=1) as runtime:
        states = list(runtime.iterate())
    for before, after in itertools.pairwise(states):
        assert (before.population.x != after.population.x).any(axis=1).all()
        assert _without_value(after.population).sum() == N - 3


def test_an_algorithm_that_needs_every_value_warns_once_and_keeps_its_population(
    checked_runtime: Any,
) -> None:
    strategy = _scored(PreSelection, N, 3, algorithm=_OwnTell())
    with (
        pytest.warns(RuntimeWarning) as caught,
        checked_runtime(_optimizer(strategy), seed=1) as runtime,
    ):
        states = list(runtime.iterate())
    assert_runtime_warnings(
        caught,
        "strategy.surrogate_manager: constraints_not_learned: "
        "surrogate.manager.Global does not learn the problem's constraints; "
        "an explicit manager is used as configured. The default manager learns "
        "the objective and all constraints.",
        "_OwnTell needs a value for every candidate, and 5 of 8 candidates got "
        "none, so the population stays as it was; later generations of this run "
        "are not reported. Evaluate every candidate and retry failed "
        "evaluations, or use feedback=feedback.ComparatorWorstFallback() with a "
        "surrogate strategy.",
    )
    for state in states:
        np.testing.assert_array_equal(state.population.x, states[0].population.x)


def test_a_plan_that_skips_rows_is_refused_for_an_algorithm_that_needs_them(
    checked_runtime: Any,
) -> None:
    strategy = _scored(
        GenerationBased,
        0,
        algorithm=_OwnTell(),
        evaluation_planner=TopK(3),
    )
    with (
        checked_runtime(_optimizer(strategy), seed=1) as runtime,
        pytest.raises(ValidationError, match="needs one evaluated row per candidate"),
    ):
        runtime.run()


class _NamesLastRow(TrueOnly):
    def build(
        self,
        candidates,
        prediction,
        evaluation,
        evaluated_indices,
        problem=None,
        *,
        population,
        comparator,
    ):
        return FeedbackResult(
            candidates.get_array("id")[-1:],
            np.ones((1, 1)),
            None,
            None,
            np.ones(1, dtype=bool),
            np.zeros(1, dtype=np.uint8),
        )


@pytest.mark.parametrize("builder", [_NamesLastRow, ComparatorWorstFallback])
def test_a_value_for_a_row_that_was_not_evaluated_is_refused(
    builder: Any, checked_runtime: Any
) -> None:
    strategy = Direct(
        algorithm=PSO(),
        evaluation_planner=_FirstRows(),
        feedback=builder(),
    )
    with (
        checked_runtime(_optimizer(strategy), seed=1) as runtime,
        pytest.raises(ValidationError, match="did not evaluate"),
    ):
        runtime.run()


def _swarm_state(checked_runtime: Any) -> tuple[Any, Any]:
    with checked_runtime(_optimizer(_swarm()), seed=1) as runtime:
        for _ in range(4):
            runtime.step()
        state = runtime.optimizer.observation
        rows = state.population.extract(np.arange(N))
        return rows, state.archive.extract(np.arange(len(state.archive)))


def test_only_rows_with_a_value_are_marked_as_evaluated(checked_runtime: Any) -> None:
    marks: list[tuple[Any, np.ndarray]] = []

    class Recording(PSO):
        _takes_rows_without_value = True

        def tell(self, population, offspring, feedback, *, comparator):
            marks.append((feedback.evaluated_mask, ~_without_value(offspring)))
            population = super().tell(
                population, offspring, feedback, comparator=comparator
            )
            return population

    with checked_runtime(_optimizer(_swarm(algorithm=Recording())), seed=1) as runtime:
        runtime.run()
    assert len(marks) == 4
    for evaluated, valued in marks:
        assert evaluated.sum() == 3
        np.testing.assert_array_equal(evaluated, valued)


def test_an_own_tell_gets_an_infinite_cv_for_rows_without_a_value(
    checked_runtime: Any,
) -> None:
    strategy = _scored(
        IndividualBased,
        0.4,
        algorithm=_OwnTell(),
        training_set=TopKBipartition(),
    )
    with checked_runtime(_optimizer(strategy), seed=1) as runtime:
        states = list(runtime.iterate())
    for state in states[1:]:
        rows = state.population
        missing = _without_value(rows)
        assert missing.sum() == N - 3
        assert np.isposinf(rows.cv[missing]).all()
        assert np.isfinite(rows.cv[~missing]).all()


@pytest.mark.parametrize(
    ("takes_missing", "deliveries"),
    [(True, ([1], [4])), (False, ([0, 1, 2, 3, 4], [5, 6, 7]))],
)
def test_a_swarm_is_told_once_with_the_rows_of_every_delivery(
    takes_missing: bool, deliveries: Any, checked_runtime: Any
) -> None:
    rows, _ = _swarm_state(checked_runtime)
    told: list[Any] = []

    class Recording(PSO):
        _takes_rows_without_value = takes_missing

        def tell(self, population, offspring, feedback, *, comparator):
            told.append(_column(offspring, "f")[:, 0])
            return population

    class Values(TrueOnly):
        def build(
            self,
            candidates,
            prediction,
            evaluation,
            evaluated_indices,
            problem=None,
            *,
            population,
            comparator,
        ):
            count = len(evaluated_indices)
            return FeedbackResult(
                evaluated_indices,
                evaluation.f,
                None,
                None,
                np.ones(count, dtype=bool),
                np.zeros(count, dtype=np.uint8),
            )

    strategy = Direct(algorithm=Recording(), feedback=Values())
    rows.update_array("f", np.arange(N, dtype=float)[:, None])
    evaluated = np.zeros(N, dtype=bool)
    for delivered in deliveries:
        evaluated[delivered] = True
        strategy.apply_results(
            SimpleNamespace(
                candidates=rows,
                evaluated=evaluated,
                arrived=np.isin(np.arange(N), delivered),
                final=delivered is deliveries[-1],
            ),
            rows,
            None,
            comparator=object(),
        )
    (values,) = told
    np.testing.assert_array_equal(~np.isnan(values), evaluated)
    assert values[evaluated].tolist() == np.flatnonzero(evaluated).tolist()


class _Forgetful(PSO):
    """Lose the value and the personal best of every particle after ``known``."""

    _takes_rows_without_value = True

    def __init__(self, known: int) -> None:
        super().__init__()
        self.known = known

    def tell(self, population, offspring, feedback, *, comparator):
        population = super().tell(
            population, offspring, feedback, comparator=comparator
        )
        for name in ("f", "pbest_x", "pbest_f", "pbest_cv", "pbest_g"):
            values = _column(population, name)
            values[self.known :] = np.nan
            population.update_array(name, values)
        return population


@pytest.mark.parametrize("known", [0, 1])
def test_a_particle_without_personal_best_adds_no_attraction(
    known: int, checked_runtime: Any, monkeypatch: Any
) -> None:
    from saealib.algorithm import _pso as pso

    seen: list[tuple[np.ndarray, np.ndarray]] = []
    original = pso._moved_positions

    def moved(v, x, pbest_x, leader, r1, r2, **options):
        seen.append((pbest_x - x, leader - x))
        return original(v, x, pbest_x, leader, r1, r2, **options)

    monkeypatch.setattr(pso, "_moved_positions", moved)
    strategy = Direct(algorithm=_Forgetful(known))
    with checked_runtime(_optimizer(strategy, steps=2), seed=1) as runtime:
        states = list(runtime.iterate())
    rows = states[1].population
    personal, social = seen[1]
    assert not personal[known:].any()
    expected = rows.pbest_x[0] - rows.x if known else np.zeros((N, 2))
    np.testing.assert_array_equal(social, expected)
    assert np.isfinite(states[2].population.x).all()


def _personal_best_rows(rows: Any) -> np.ndarray:
    """Return the ``x`` and ``f`` that leave the swarm, one row per particle."""
    missing = _without_value(rows)[:, None]
    current = np.hstack([rows.x, rows.f])
    best = np.hstack([rows.pbest_x, rows.pbest_f])
    return np.where(missing, best, current)


def _replace_after_two_steps(
    checked_runtime: Any, command: Any, algorithm: Any = None
) -> tuple[Any, Any]:
    """Return the swarm before the replacement and the rows the next step reads."""
    strategy = _swarm(algorithm=algorithm)
    with checked_runtime(_optimizer(strategy, steps=6), seed=1) as runtime:
        for _ in range(3):
            assert runtime.step() is StepStatus.ADVANCED
        before = runtime.optimizer.observation.population
        runtime.request(command)
        captured: list[Any] = []
        runtime.callbacks.register(PostAskEvent, captured.append)
        assert runtime.step() is StepStatus.ADVANCED
        return before, captured[0].ctx.population


@pytest.mark.parametrize("position", ["strategy.algorithm", "strategy"])
def test_a_replaced_swarm_hands_over_personal_bests_of_rows_without_value(
    position: str, checked_runtime: Any
) -> None:
    ga = baseline_ga(_problem())
    value = ga if position == "strategy.algorithm" else Direct(algorithm=ga)
    before, after = _replace_after_two_steps(
        checked_runtime, ReplaceComponent(position, value)
    )
    missing = _without_value(before)
    assert missing.any() and not missing.all()
    np.testing.assert_array_equal(
        np.hstack([after.x, after.f]), _personal_best_rows(before)
    )
    np.testing.assert_array_equal(after.get_array("id"), before.get_array("id"))
    np.testing.assert_array_equal(after.g[missing], before.pbest_g[missing])
    np.testing.assert_array_equal(after.cv[missing], before.pbest_cv[missing])
    assert not after.get_array("objective_source").any()
    assert "pbest_x" not in after.schema


def test_a_row_evaluated_by_the_transition_keeps_its_new_value(
    checked_runtime: Any,
) -> None:
    asked: list[int] = []

    def evaluate_one(context: Any) -> Any:
        rows = context.observation.population
        asked.append(int(np.flatnonzero(_without_value(rows))[0]))
        yield EvaluateRows(rows.get_array("id")[asked])

    before, after = _replace_after_two_steps(
        checked_runtime,
        ReplaceComponent(
            "strategy.algorithm",
            baseline_ga(_problem()),
            transition=Transition.from_function(evaluate_one),
        ),
    )
    expected = _personal_best_rows(before)
    (row,) = asked
    expected[row] = [*before.x[row], _objective(before.x[row])]
    np.testing.assert_allclose(np.hstack([after.x, after.f]), expected)


def test_a_swarm_that_replaces_a_swarm_continues_its_particles(
    checked_runtime: Any,
) -> None:
    before, after = _replace_after_two_steps(
        checked_runtime, ReplaceComponent("strategy.algorithm", PSO(w=0.3))
    )
    assert _without_value(before).any()
    for name in before.schema:
        np.testing.assert_array_equal(after.get_array(name), before.get_array(name))


def test_an_aggregator_replaced_with_the_swarm_applies_to_handed_over_rows(
    checked_runtime: Any,
) -> None:
    with checked_runtime(_optimizer(_swarm(), steps=6), seed=1) as runtime:
        for _ in range(3):
            runtime.step()
        before = runtime.optimizer.observation.population
        missing = _without_value(before)
        assert (before.pbest_cv[missing] > 0.0).any()
        captured: list[Any] = []
        runtime.callbacks.register(PostAskEvent, captured.append)
        runtime.request(ReplaceComponent("strategy.algorithm", baseline_ga(_problem())))
        runtime.request(
            ReplaceComponent(
                "violation_aggregator", lambda violations, x, g: 3 * violations.sum(1)
            )
        )
        runtime.step()
    after = captured[0].ctx.population
    np.testing.assert_allclose(after.cv[missing], 3 * before.pbest_cv[missing])


def _islands_run(source: Any, target: Any, *, generations: int = 2) -> Any:
    """Run two islands with one migration at the end; return their last rows."""
    base = _problem()

    def island(strategy: Any) -> Optimizer:
        return Optimizer(
            strategy=strategy,
            initializer=LHS(N, N),
            termination=max_gen(generations + 1),
            problem=base.derive(),
        )

    root = Islands(
        [island(source), island(target)],
        topology=[[0, 1], [0, 0]],
        migration_interval=generations,
        migration_size=2,
    )
    before: list[Any] = []
    original = root._migrate_ready

    def migrate() -> None:
        rows = [item.observation.population for item in root.islands]
        count = len(root.migration_events)
        original()
        if len(root.migration_events) > count:
            before.extend([*rows, root.islands[1].observation.population])

    object.__setattr__(root, "_migrate_ready", migrate)
    with contextlib.closing(
        _runtime_configured(root, base, Serial(), seed=1)
    ) as runtime:
        runtime.run()
    return before[:3]


def _ranks(rows: Any) -> np.ndarray:
    """Return ``cv`` and ``f`` of the rows that leave the swarm, feasible first."""
    missing = _without_value(rows)
    cv = np.where(missing, rows.pbest_cv, rows.cv)
    return np.lexsort((_personal_best_rows(rows)[:, -1], cv))


def test_migrating_particles_carry_and_rank_by_their_personal_bests() -> None:
    source, target, after = _islands_run(_swarm(1), _swarm())
    sent = _ranks(source)[:2]
    replaced = _ranks(target)[-2:]
    assert _without_value(source)[sent].any()
    np.testing.assert_array_equal(
        np.hstack([after.x, after.f])[replaced], _personal_best_rows(source)[sent]
    )
    for name in ("pbest_x", "pbest_f", "velocity"):
        np.testing.assert_array_equal(
            after.get_array(name)[replaced], source.get_array(name)[sent]
        )
    kept = np.setdiff1d(np.arange(N), replaced)
    np.testing.assert_array_equal(after.pbest_x[kept], target.pbest_x[kept])


def test_the_receiving_island_ranks_its_particles_by_their_personal_bests() -> None:
    _, target, after = _islands_run(_swarm(8), _swarm(6), generations=4)
    replaced = _ranks(target)[-2:]
    missing = np.flatnonzero(_without_value(target))
    assert len(missing) == 2 and set(missing) != set(replaced)
    changed = np.flatnonzero((target.x != after.x).any(axis=1))
    assert set(changed) == set(replaced)


def test_a_row_from_a_genetic_algorithm_starts_as_a_fresh_particle() -> None:
    problem = _problem()
    _, target, after = _islands_run(Direct(algorithm=baseline_ga(problem)), _swarm())
    replaced = _ranks(target)[-2:]
    assert not np.isnan(target.pbest_f[replaced]).any()
    assert np.isnan(after.pbest_x[replaced]).all()
    assert np.isnan(after.pbest_f[replaced]).all()
    assert not after.velocity[replaced].any()


def test_rows_without_value_and_personal_best_do_not_migrate() -> None:
    _, target, after = _islands_run(Direct(algorithm=_Forgetful(1)), _swarm())
    changed = (target.x != after.x).any(axis=1)
    assert changed.sum() == 1
    assert not np.isnan(after.f[changed]).any()


class _Caller(OptimizationStrategy):
    """Copy a template from the rows of another run's swarm in the first step."""

    _required_children = ("template", "algorithm")

    def __init__(self, template: Any, rows: Any, solve: bool = False) -> None:
        self.template = template
        self.algorithm = baseline_ga(_problem())
        self.rows = rows
        self.solves = solve
        self.found: list[Any] = []

    def propose(self, population, archive, *, limit, comparator=None):
        if self.progress.step == 1 and self.solves:
            state = self.solve(self.template, key=0, population=self.rows)
            self.found.append(state.population)
        elif self.progress.step == 1:
            child = self.branch(self.template, key=0, population=self.rows)
            child.step_once()
            self.found.append(child.observation.population)
            child.step_once()
            self.found.append(child.observation.population)
        return Proposal(candidates=population.empty_like())

    def apply_results(
        self, results, population, archive, *, comparator=None
    ) -> Population:
        return population

    reads = ("progress.step", "progress.fe", "progress.gen", "progress.decision_count")


def _branch_from(
    rows: Any, algorithm: Any, checked_runtime: Any, *, solve: bool = False
) -> list[Any]:
    template = Optimizer(
        strategy=_swarm(algorithm=algorithm),
        initializer=LHS(N, N),
        termination=max_gen(0 if solve else 1),
    )
    caller = _Caller(template, rows, solve)
    with checked_runtime(_optimizer(caller, steps=1), seed=2) as runtime:
        runtime.run()
        return runtime.optimizer.strategy.found


@pytest.mark.parametrize("solve", [False, True], ids=["branch", "solve"])
def test_a_copy_without_a_swarm_starts_from_personal_bests(
    solve: bool, checked_runtime: Any
) -> None:
    rows, _ = _swarm_state(checked_runtime)
    start = _branch_from(rows, baseline_ga(_problem()), checked_runtime, solve=solve)[0]
    np.testing.assert_array_equal(
        np.hstack([start.x, start.f]), _personal_best_rows(rows)
    )
    assert _without_value(rows).any()


def test_a_branch_with_a_swarm_continues_the_particles(checked_runtime: Any) -> None:
    rows, _ = _swarm_state(checked_runtime)
    start, moved = _branch_from(rows, PSO(), checked_runtime)
    for name in ("x", "f", "cv", "velocity", "pbest_x", "pbest_f"):
        np.testing.assert_array_equal(start.get_array(name), rows.get_array(name))
    assert _check_swarm(start, moved) == N - 3


@pytest.mark.parametrize("algorithm", [PSO, lambda: baseline_ga(_problem())])
def test_a_branch_refuses_a_particle_without_value_and_personal_best(
    algorithm: Any, checked_runtime: Any
) -> None:
    rows, _ = _swarm_state(checked_runtime)
    best = _column(rows, "pbest_f")
    best[np.flatnonzero(_without_value(rows))[0]] = np.nan
    rows.update_array("pbest_f", best)
    with pytest.raises(ValidationError, match="every starting row needs a value"):
        _branch_from(rows, algorithm(), checked_runtime)


class _PredictedBests(PSO):
    """Record every personal best as a prediction."""

    _takes_rows_without_value = True

    def tell(self, population, offspring, feedback, *, comparator):
        population = super().tell(
            population, offspring, feedback, comparator=comparator
        )
        codes = np.full(len(population), SURROGATE_SOURCE_CODE, dtype=np.uint8)
        population.update_array("pbest_source", codes)
        return population


def test_a_handed_over_prediction_stays_marked_as_a_prediction(
    checked_runtime: Any,
) -> None:
    before, after = _replace_after_two_steps(
        checked_runtime,
        ReplaceComponent("strategy.algorithm", baseline_ga(_problem())),
        algorithm=_PredictedBests(),
    )
    codes = after.get_array("objective_source")
    missing = _without_value(before)
    assert set(codes[missing]) == {SURROGATE_SOURCE_CODE}
    assert set(codes[~missing]) == {TRUE_SOURCE_CODE}


@pytest.mark.parametrize(
    "training_set",
    [
        TopKBipartition(source="population"),
        LevelBased(n_levels=2),
        ReferencePointComparison(),
    ],
    ids=lambda value: type(value).__name__,
)
@pytest.mark.parametrize("count", [0, 3])
def test_training_sets_leave_out_rows_without_value(
    training_set: Any, count: int, checked_runtime: Any
) -> None:
    built: list[tuple[Any, Any, Any]] = []
    cls = type(training_set)
    original = cls.build

    def build(self, archive, population, candidate_x=None, **options):
        data = original(self, archive, population, candidate_x, **options)
        built.append((archive.extract(np.arange(len(archive))), population, data))
        return data

    strategy = _scored(
        PreSelection,
        N,
        3,
        training_set=training_set,
        evaluation_planner=_FirstRows(count),
    )
    seen = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cls, "build", build)
        with checked_runtime(_optimizer(strategy), seed=1) as runtime:
            for state in runtime.iterate():
                seen.append(state)
    assert len(built) == 4
    for (archive, _, data), state in zip(built[1:], seen[1:], strict=False):
        rows = state.population
        valued = ~_without_value(rows)
        assert valued.sum() == count
        source = rows.x[valued] if count else archive.x
        if cls is ReferencePointComparison:
            assert len(data.train_x) == len(archive)
            assert data.train_y.any()
            continue
        assert sorted(data.train_x.tolist()) == sorted(source.tolist())
