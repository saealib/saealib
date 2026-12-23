"""Tests for PymooAlgorithm against the real pymoo library."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest
from _algorithm_boundary import StandaloneState
from _algorithm_boundary import ask as algorithm_ask
from _algorithm_boundary import tell as algorithm_tell
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.soo.nonconvex.ga import GA as PymooGA  # noqa: N811

from saealib import (
    LHSInitializer,
    Optimizer,
    Penalty,
    StochasticRanking,
    max_fe,
    minimize,
)
from saealib.algorithms.pymoo_algorithm import (
    PymooAlgorithm,
    _assign_objectives,
    _build_pymoo_problem,
    _candidate_ids,
    _mirror_engine_population,
)
from saealib.comparators import (
    FeasibilityFirst,
    SingleObjectiveComparator,
)
from saealib.exceptions import ConfigurationError
from saealib.execution.preparation import preparation_diagnostics, validate_preparation
from saealib.population import Archive, ParetoArchive, Population, PopulationAttribute
from saealib.problem import Problem
from saealib.problem.constraint import EqualityConstraint, InequalityConstraint
from saealib.strategies.direct import DirectStrategy
from saealib.strategies.ps import PreSelectionStrategy

DIM = 5
N_POP = 10


class _DummyProvider:
    def dispatch(self, event):
        pass


class _CountingContext:
    def __init__(self, ctx: StandaloneState) -> None:
        self._ctx = ctx
        self.population_lookups = 0

    @property
    def population(self):
        self.population_lookups += 1
        return self._ctx.population

    def __getattr__(self, name):
        return getattr(self._ctx, name)


def _make_problem(
    n_obj: int = 1, direction: float = -1.0, constrained: bool = False
) -> Problem:
    if n_obj == 1:

        def func(x: np.ndarray) -> np.ndarray:
            return np.array([np.sum(x**2)])
    else:

        def func(x: np.ndarray) -> np.ndarray:
            f1 = x[0]
            g = 1.0 + 9.0 * np.sum(x[1:]) / (len(x) - 1)
            f2 = g * (1.0 - np.sqrt(max(f1 / g, 0.0)))
            return np.array([f1, f2])

    constraints = (
        [InequalityConstraint(lambda x: x[0] - 3.0, threshold=0.0)]
        if constrained
        else None
    )

    return Problem(
        func=func,
        dim=DIM,
        n_obj=n_obj,
        direction=np.full(n_obj, direction),
        lb=[0.0] * DIM if n_obj > 1 else [-5.0] * DIM,
        ub=[1.0] * DIM if n_obj > 1 else [5.0] * DIM,
        constraints=constraints,
    )


def _threshold_problem() -> Problem:
    return Problem(
        func=lambda x: np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=DIM,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0] * DIM,
        ub=[5.0] * DIM,
        constraints=[
            InequalityConstraint(lambda x: float(x[0]), threshold=1.0),
            EqualityConstraint(
                lambda x: float(x[1]) - 0.1,
                tolerance=0.05,
            ),
        ],
    )


def _rows_with_true_values(
    problem: Problem, x_values: np.ndarray, ids: np.ndarray
) -> Population:
    attrs = [
        PopulationAttribute("x", float, (problem.dim,), default=np.nan),
        PopulationAttribute("f", float, (problem.n_obj,), default=np.nan),
        PopulationAttribute("g", float, (problem.n_constraints,), default=0.0),
        PopulationAttribute("cv", float, (), default=0.0),
        PopulationAttribute("id", np.int64, (), default=-1),
    ]
    rows = Population(attrs, init_capacity=len(x_values))
    from saealib.execution._derivation import aggregate_violations

    g = np.asarray([problem.evaluate_constraints(x) for x in x_values])
    cv = aggregate_violations(None, problem.constraints, g, x_values)
    f = np.asarray([problem.func(x) for x in x_values])
    rows._extend_internal(
        {"x": x_values, "f": f, "g": g, "cv": cv, "id": ids},
        preserve_ids=True,
    )
    return rows


class _EngineRows:
    def __init__(self, size: int, n_obj: int = 1) -> None:
        self._data = {
            "F": np.zeros((size, n_obj), dtype=float),
            "G": np.zeros((size, 1), dtype=float),
        }
        self.written: set[str] = set()

    def get(self, *args: object, **kwargs: object) -> Any:
        del kwargs
        return self._data.get(str(args[0]))

    def set(self, *args: object, **kwargs: object) -> Any:
        del kwargs
        key = str(args[0])
        self._data[key] = np.asarray(args[1])
        self.written.add(key)
        return self

    def __len__(self) -> int:
        return len(self._data["F"])


def _make_ctx(
    algo: PymooAlgorithm,
    problem: Problem,
    n_pop: int = N_POP,
    rng_seed: int = 0,
    with_ids: bool = False,
    with_objective_source: bool = False,
) -> StandaloneState:
    rng = np.random.default_rng(rng_seed)
    attrs = [
        PopulationAttribute("x", float, (problem.dim,), default=np.nan),
        PopulationAttribute("f", float, (problem.n_obj,), default=np.nan),
        PopulationAttribute("g", float, (problem.n_constraints,), default=0.0),
        PopulationAttribute("cv", float, (), default=0.0),
        *algo.get_required_attrs(problem),
    ]
    if with_ids:
        attrs.insert(4, PopulationAttribute("id", np.int64, (), default=-1))
    if with_objective_source:
        attrs.append(PopulationAttribute("objective_source", np.uint8, (), default=0))
    pop = Population(attrs, init_capacity=n_pop + 5)
    xs = rng.uniform(problem.lb, problem.ub, size=(n_pop, problem.dim))
    fs = np.array([problem.func(x) for x in xs])
    gs = np.zeros((n_pop, problem.n_constraints))
    cvs = np.zeros(n_pop)
    data = {"x": xs, "f": fs, "g": gs, "cv": cvs}
    if with_ids:
        pop._extend_internal(
            {**data, "id": np.arange(n_pop, dtype=np.int64)}, preserve_ids=True
        )
    else:
        pop.extend(data)
    arc = Archive(attrs, init_capacity=n_pop + 5)
    pareto_arc = ParetoArchive(
        attrs, init_capacity=n_pop + 5, direction=problem.direction
    )
    return StandaloneState(
        problem=problem,
        population=pop,
        archive=arc,
        pareto_archive=pareto_arc,
        rng=np.random.default_rng(rng_seed),
    )


# ---------------------------------------------------------------------------
# ask / tell round trip (whitebox)
# ---------------------------------------------------------------------------


class TestPymooAlgorithmAskTell:
    def test_ask_produces_popsize_candidates(self):
        problem = _make_problem()
        algo = PymooAlgorithm(PymooGA(pop_size=N_POP))
        ctx = _make_ctx(algo, problem)
        cand = algorithm_ask(algo, ctx, _DummyProvider())
        assert len(cand) == N_POP
        assert np.all(cand.x >= problem.lb) and np.all(cand.x <= problem.ub)
        np.testing.assert_array_equal(
            np.sort(cand.get_array("pymoo_idx")), np.arange(N_POP)
        )

    def test_ask_and_sync_resolve_population_once_each(self):
        problem = _make_problem()
        algo = PymooAlgorithm(PymooGA(pop_size=N_POP))
        ctx = _make_ctx(algo, problem)
        population = ctx.population
        algorithm_ask(algo, ctx, _DummyProvider())

        counting_ctx = _CountingContext(ctx)
        algorithm_ask(algo, cast(StandaloneState, counting_ctx), _DummyProvider())
        assert counting_ctx.population_lookups == 1
        _mirror_engine_population(
            counting_ctx.population,
            None,
            algo._working_engine.pop,
            problem,
        )
        assert counting_ctx.population_lookups == 2
        assert ctx.population is population

    def test_ask_tell_round_trip_updates_population(self):
        problem = _make_problem()
        algo = PymooAlgorithm(PymooGA(pop_size=N_POP))
        ctx = _make_ctx(algo, problem)
        cand = algorithm_ask(algo, ctx, _DummyProvider())
        cand.update_array("f", np.array([problem.func(x) for x in cand.x]))
        algorithm_tell(algo, ctx, cand, _DummyProvider())
        assert len(ctx.population) == N_POP
        assert np.isfinite(ctx.population.get_array("f")).all()

    def test_tell_with_reordered_offspring_still_aligns(self):
        """Simulates SortByScoreStage: offspring reordered before tell().

        The pymoo_idx column must recover the correct X<->F mapping even
        after a permutation, otherwise pymoo's internal survival compares
        the wrong F against the wrong X.
        """
        problem = _make_problem()
        algo = PymooAlgorithm(PymooGA(pop_size=N_POP))
        ctx = _make_ctx(algo, problem)
        cand = algorithm_ask(algo, ctx, _DummyProvider())

        f_correct = np.array([problem.func(x) for x in cand.x])
        cand.update_array("f", f_correct)

        perm = np.random.default_rng(1).permutation(N_POP)
        reordered = cand.extract(perm)
        # sanity: the permutation actually changed the order
        assert not np.array_equal(
            reordered.get_array("pymoo_idx"), cand.get_array("pymoo_idx")
        )

        algorithm_tell(algo, ctx, reordered, _DummyProvider())

        # every surviving x must match its own true f, not a mismatched one
        for x, f in zip(ctx.population.x, ctx.population.f, strict=True):
            np.testing.assert_allclose(f, problem.func(x), atol=1e-8)

    def test_maximize_sign_conversion(self):
        """F must be negated for saealib direction=+1 (maximize) and passed
        through unmodified for direction=-1 (minimize)."""
        for direction, expect_negated in [(-1.0, False), (1.0, True)]:
            problem = _make_problem(direction=direction)
            algo = PymooAlgorithm(PymooGA(pop_size=N_POP))
            ctx = _make_ctx(algo, problem)
            cand = algorithm_ask(algo, ctx, _DummyProvider())
            f = np.array([problem.func(x) for x in cand.x])
            cand.update_array("f", f)
            algorithm_tell(algo, ctx, cand, _DummyProvider())

            alg_pop = algo._working_engine.pop
            assert alg_pop is not None
            pymoo_f = np.asarray(alg_pop.get("F"), dtype=float)
            saealib_f = ctx.population.get_array("f")
            # pymoo always stores minimization-form F; saealib_f is the
            # direction-aware value, so they should differ in sign iff
            # direction == +1.
            if expect_negated:
                np.testing.assert_allclose(pymoo_f, -saealib_f, atol=1e-8)
            else:
                np.testing.assert_allclose(pymoo_f, saealib_f, atol=1e-8)

    def test_multi_objective_ask_tell(self):
        problem = _make_problem(n_obj=2)
        algo = PymooAlgorithm(NSGA2(pop_size=20))
        ctx = _make_ctx(algo, problem, n_pop=20)
        cand = algorithm_ask(algo, ctx, _DummyProvider())
        assert len(cand) == 20
        f = np.array([problem.func(x) for x in cand.x])
        cand.update_array("f", f)
        algorithm_tell(algo, ctx, cand, _DummyProvider())
        assert len(ctx.population) == 20
        assert ctx.population.get_array("f").shape == (20, 2)

    def test_constrained_g_round_trips(self):
        problem = _make_problem(constrained=True)
        algo = PymooAlgorithm(PymooGA(pop_size=N_POP))
        ctx = _make_ctx(algo, problem)
        cand = algorithm_ask(algo, ctx, _DummyProvider())
        g = np.array([problem.evaluate_constraints(x) for x in cand.x])
        f = np.array([problem.func(x) for x in cand.x])
        cand.update_array("f", f)
        cand.update_array("g", g)
        algorithm_tell(algo, ctx, cand, _DummyProvider())
        assert ctx.population.get_array("g").shape == (N_POP, 1)
        assert np.isfinite(ctx.population.get_array("cv")).all()

    def test_constraints_build_one_aggregated_inequality_channel(self):
        threshold = _threshold_problem()
        built = _build_pymoo_problem(threshold, (threshold.lb, threshold.ub))
        assert built.n_ieq_constr == 1
        assert built.n_eq_constr == 0
        unconstrained = _make_problem()
        built = _build_pymoo_problem(
            unconstrained, (unconstrained.lb, unconstrained.ub)
        )
        assert built.n_ieq_constr == 0
        assert built.n_eq_constr == 0

    def test_reordered_tell_writes_receiver_cv_as_one_g_column(self):
        problem = _threshold_problem()
        x = np.array(
            [
                [0.2, 0.1, 0.0, 0.0, 0.0],
                [1.4, 0.1, 0.0, 0.0, 0.0],
                [0.5, 0.14, 0.0, 0.0, 0.0],
                [0.2, 0.5, 0.0, 0.0, 0.0],
            ]
        )
        rows = _rows_with_true_values(problem, x, np.arange(4, dtype=np.int64))
        order = np.array([2, 0, 3, 1], dtype=np.intp)
        engine = _EngineRows(4)
        _assign_objectives(engine, rows, problem, scatter_order=order)
        expected_g = np.zeros((4, 1), dtype=float)
        expected_g[order, 0] = rows.get_array("cv")
        np.testing.assert_allclose(engine.get("G"), expected_g, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            engine.get("F"), -problem.direction * rows.get_array("f")[np.argsort(order)]
        )
        assert "H" not in engine.written

    def test_partial_tell_uses_receiver_cv_of_selected_rows(self):
        problem = _threshold_problem()
        algo = PymooAlgorithm(NSGA2(pop_size=4), allow_partial_tell=True)
        ctx = _make_ctx(algo, problem, n_pop=4, with_ids=True)
        parent_x = np.array(
            [
                [0.2, 0.1, 1.0, 1.0, 1.0],
                [1.4, 0.1, 0.0, 0.0, 0.0],
                [0.5, 0.14, 0.0, 0.0, 0.0],
                [0.2, 0.5, 0.0, 0.0, 0.0],
            ]
        )
        parents = _rows_with_true_values(
            problem, parent_x, np.arange(4, dtype=np.int64)
        )
        for name in ("x", "f", "g", "cv"):
            ctx.population.update_array(name, parents.get_array(name))
        cand = algorithm_ask(algo, ctx, _DummyProvider())
        cand_x = np.array(
            [
                [0.3, 0.1, 0.0, 0.0, 0.0],
                [0.0, 0.5, 0.0, 0.0, 0.0],
                [1.2, 0.11, 0.0, 0.0, 0.0],
                [0.7, 0.14, 0.0, 0.0, 0.0],
            ]
        )
        cand_rows = _rows_with_true_values(problem, cand_x, cand.get_array("id").copy())
        for name in ("x", "f", "g", "cv"):
            cand.update_array(name, cand_rows.get_array(name))
        selected = cand.extract(np.array([3, 1], dtype=np.intp))
        algorithm_tell(algo, ctx, selected, _DummyProvider())
        engine_pop = algo._working_engine.pop
        assert engine_pop is not None
        np.testing.assert_allclose(
            np.asarray(engine_pop.get("G")),
            np.asarray(ctx.population.get_array("cv")).reshape((-1, 1)),
            rtol=1e-12,
            atol=1e-12,
        )
        h = engine_pop.get("H")
        assert h is None or np.asarray(h).shape == (4, 0)

    def test_popsize_mismatch_raises_configuration_error(self):
        problem = _make_problem()
        algo = PymooAlgorithm(PymooGA(pop_size=N_POP + 3))
        ctx = _make_ctx(algo, problem, n_pop=N_POP)
        with pytest.raises(ConfigurationError):
            algorithm_ask(algo, ctx, _DummyProvider())

    def test_partial_tell_default_raises(self):
        problem = _make_problem()
        algo = PymooAlgorithm(PymooGA(pop_size=N_POP))
        ctx = _make_ctx(algo, problem)
        cand = algorithm_ask(algo, ctx, _DummyProvider())
        cand.update_array("f", np.array([problem.func(x) for x in cand.x]))
        truncated = cand.extract(np.arange(N_POP - 2))
        with pytest.raises(ConfigurationError):
            algorithm_tell(algo, ctx, truncated, _DummyProvider())

    def test_partial_tell_opt_in_runs(self):
        problem = _make_problem()
        algo = PymooAlgorithm(PymooGA(pop_size=N_POP), allow_partial_tell=True)
        ctx = _make_ctx(algo, problem)
        cand = algorithm_ask(algo, ctx, _DummyProvider())
        cand.update_array("f", np.array([problem.func(x) for x in cand.x]))
        truncated = cand.extract(np.arange(N_POP - 2))
        algorithm_tell(algo, ctx, truncated, _DummyProvider())  # should not raise
        assert len(ctx.population) == N_POP


# ---------------------------------------------------------------------------
# _sync_population candidate-ID continuity
# ---------------------------------------------------------------------------


class TestPymooSyncPopulationIdContinuity:
    def test_resyncing_unchanged_pop_preserves_ids(self):
        problem = _make_problem()
        algo = PymooAlgorithm(PymooGA(pop_size=N_POP))
        attrs = [
            PopulationAttribute("x", float, (problem.dim,), default=np.nan),
            PopulationAttribute("f", float, (problem.n_obj,), default=np.nan),
            PopulationAttribute("g", float, (problem.n_constraints,), default=0.0),
            PopulationAttribute("cv", float, (), default=0.0),
            PopulationAttribute("id", np.int64, (), default=-1),
            *algo.get_required_attrs(problem),
        ]
        rng = np.random.default_rng(0)
        xs = rng.uniform(problem.lb, problem.ub, size=(N_POP, problem.dim))
        fs = np.array([problem.func(x) for x in xs])
        pop = Population(attrs, init_capacity=N_POP + 5)
        pop._extend_internal(
            {
                "x": xs,
                "f": fs,
                "g": np.zeros((N_POP, problem.n_constraints)),
                "cv": np.zeros(N_POP),
                "id": np.arange(N_POP, dtype=np.int64),
            },
            preserve_ids=True,
        )
        arc = Archive(attrs, init_capacity=N_POP + 5)
        pareto_arc = ParetoArchive(
            attrs, init_capacity=N_POP + 5, direction=problem.direction
        )
        ctx = StandaloneState(
            problem=problem,
            population=pop,
            archive=arc,
            pareto_archive=pareto_arc,
            rng=np.random.default_rng(0),
        )

        cand = algorithm_ask(algo, ctx, _DummyProvider())
        cand.update_array("f", np.array([problem.func(x) for x in cand.x]))
        algorithm_tell(algo, ctx, cand, _DummyProvider())

        ids_after_first_sync = ctx.population.get_array("id").copy()
        x_after_first_sync = ctx.population.get_array("x").copy()
        assert np.all(ids_after_first_sync != -1)
        assert len(np.unique(ids_after_first_sync)) == N_POP

        # Re-sync with no intervening ask()/tell(): the wrapped algorithm's
        # .pop is unchanged, so every row's x is identical -- ids must be
        # preserved exactly, not re-minted.
        _mirror_engine_population(
            ctx.population,
            None,
            algo._working_engine.pop,
            problem,
        )
        np.testing.assert_array_equal(ctx.population.get_array("x"), x_after_first_sync)
        np.testing.assert_array_equal(
            ctx.population.get_array("id"), ids_after_first_sync
        )

    def test_duplicate_x_rows_keep_explicit_pymoo_ids(self):
        problem = _make_problem()
        algo = PymooAlgorithm(PymooGA(pop_size=N_POP))
        ctx = _make_ctx(algo, problem, with_ids=True)
        ctx.population.update_array("x", np.zeros_like(ctx.population.x))

        cand = algorithm_ask(algo, ctx, _DummyProvider())
        cand.update_array("f", np.array([problem.func(x) for x in cand.x]))
        algorithm_tell(algo, ctx, cand, _DummyProvider())

        ids = ctx.population.get_array("id")
        xs = ctx.population.get_array("x")
        assert len(np.unique(ids)) == len(ids)
        for row in range(len(xs)):
            matches = np.flatnonzero(np.all(xs == xs[row], axis=1))
            if len(matches) > 1:
                assert len(np.unique(ids[matches])) == len(matches)

    @pytest.mark.parametrize("offspring_objective", [0.0, 1_000.0])
    def test_survivor_ids_match_pymoo_provenance_for_both_sources(
        self, offspring_objective
    ):
        problem = _make_problem()
        algo = PymooAlgorithm(NSGA2(pop_size=N_POP))
        ctx = _make_ctx(algo, problem, with_ids=True)
        parent_ids = ctx.population.get_array("id").copy()
        cand = algorithm_ask(algo, ctx, _DummyProvider())
        offspring_ids = cand.get_array("id").copy()
        cand.update_array(
            "f", np.full((len(cand), 1), offspring_objective, dtype=np.float64)
        )

        algorithm_tell(algo, ctx, cand, _DummyProvider())

        pymoo_ids = np.asarray(
            algo._working_engine.pop.get("saealib_candidate_id"),
            dtype=np.int64,
        )
        np.testing.assert_array_equal(ctx.population.get_array("id"), pymoo_ids)
        assert set(pymoo_ids) <= set(parent_ids) | set(offspring_ids)
        expected_source = offspring_ids if offspring_objective == 0.0 else parent_ids
        assert set(pymoo_ids) == set(expected_source)

    @pytest.mark.parametrize("offspring_objective", [0.0, 1_000.0])
    def test_sync_carries_objective_source_of_each_survivor(self, offspring_objective):
        problem = _make_problem()
        algo = PymooAlgorithm(NSGA2(pop_size=N_POP))
        ctx = _make_ctx(algo, problem, with_ids=True, with_objective_source=True)
        parent_sources = (np.arange(N_POP) % 2).astype(np.uint8)
        ctx.population.update_array("objective_source", parent_sources)
        cand = algorithm_ask(algo, ctx, _DummyProvider())
        cand.update_array(
            "f", np.full((len(cand), 1), offspring_objective, dtype=np.float64)
        )
        cand.update_array("objective_source", np.full(len(cand), 2, dtype=np.uint8))
        known = dict(
            zip(
                ctx.population.get_array("id").tolist(),
                parent_sources.tolist(),
                strict=True,
            )
        )
        known.update((int(i), 2) for i in cand.get_array("id"))

        algorithm_tell(algo, ctx, cand, _DummyProvider())

        expected = [known[int(i)] for i in ctx.population.get_array("id")]
        np.testing.assert_array_equal(
            ctx.population.get_array("objective_source"), expected
        )

    def test_partial_tell_scatter_preserves_noncontiguous_provenance(self):
        problem = _make_problem()
        algo = PymooAlgorithm(NSGA2(pop_size=N_POP), allow_partial_tell=True)
        ctx = _make_ctx(algo, problem, with_ids=True)
        cand = algorithm_ask(algo, ctx, _DummyProvider())
        infill_ids = cand.get_array("id").copy()
        selected_idx = np.array([1, 3, 6, 9], dtype=np.intp)
        selected = cand.extract(selected_idx)
        selected.update_array("f", np.full((len(selected), 1), 0.0, dtype=np.float64))

        algorithm_tell(algo, ctx, selected, _DummyProvider())

        survivors = _candidate_ids(algo._working_engine.pop)
        np.testing.assert_array_equal(survivors, ctx.population.get_array("id"))
        assert set(selected.get_array("id").tolist()) <= set(
            np.asarray(survivors).tolist()
        )
        assert not set(np.delete(infill_ids, selected_idx).tolist()).intersection(
            np.asarray(survivors).tolist()
        )

    def test_missing_survivor_provenance_is_rejected(self):
        problem = _make_problem()
        algo = PymooAlgorithm(NSGA2(pop_size=N_POP))
        ctx = _make_ctx(algo, problem, with_ids=True)
        cand = algorithm_ask(algo, ctx, _DummyProvider())
        cand.update_array("f", np.zeros((len(cand), 1), dtype=np.float64))
        algorithm_tell(algo, ctx, cand, _DummyProvider())
        survivors = algo._working_engine.pop
        survivors.set(
            "saealib_candidate_id", np.full(len(survivors), -1, dtype=np.int64)
        )
        with pytest.raises(ConfigurationError, match="provenance"):
            _mirror_engine_population(ctx.population, cand, survivors, problem)


# ---------------------------------------------------------------------------
# End-to-end via minimize()
# ---------------------------------------------------------------------------


class TestPymooAlgorithmEndToEnd:
    def test_single_objective_ga_direct_strategy(self):
        result = minimize(
            lambda x: np.sum(x**2),
            dim=DIM,
            lb=[-5.0] * DIM,
            ub=[5.0] * DIM,
            algorithm=PymooAlgorithm(PymooGA(pop_size=N_POP)),
            strategy=DirectStrategy(),
            max_fe=100,
            pop_size=N_POP,
            seed=0,
            verbose=False,
        )
        assert result.fe > 0
        assert np.isfinite(result.f).all()

    def test_multi_objective_nsga2(self):
        def zdt1(x):
            f1 = x[0]
            g = 1.0 + 9.0 * np.sum(x[1:]) / (len(x) - 1)
            f2 = g * (1.0 - np.sqrt(f1 / g))
            return np.array([f1, f2])

        result = minimize(
            zdt1,
            dim=10,
            lb=[0.0] * 10,
            ub=[1.0] * 10,
            n_obj=2,
            algorithm=PymooAlgorithm(NSGA2(pop_size=20)),
            strategy=DirectStrategy(),
            max_fe=200,
            pop_size=20,
            seed=0,
            verbose=False,
        )
        assert result.fe > 0
        assert result.x is not None
        assert result.x.shape[-1] == 10

    def test_preselection_partial_tell_uses_policy_feedback(self):
        result = minimize(
            lambda x: np.sum(x**2),
            dim=DIM,
            lb=[-5.0] * DIM,
            ub=[5.0] * DIM,
            algorithm=PymooAlgorithm(PymooGA(pop_size=N_POP), allow_partial_tell=True),
            surrogate="rbf",
            strategy=PreSelectionStrategy(n_candidates=N_POP, n_select=N_POP - 3),
            max_fe=100,
            pop_size=N_POP,
            seed=0,
            verbose=False,
        )
        assert result.fe > 0


class TestPymooConstraintRulesAndChannels:
    def test_assign_objectives_sends_values_and_tier_with_eps_cv(self) -> None:
        problem = _make_problem(constrained=True)
        rows = _rows_with_true_values(
            problem,
            np.array([[0.2] + [0.0] * 4, [1.4] + [0.0] * 4]),
            np.arange(2, dtype=np.int64),
        )
        rows.update_array("f", np.array([[3.0], [1.0]]))
        rows.update_array("cv", np.array([0.1, 0.5]))
        comparator = SingleObjectiveComparator(
            direction=-1.0, constraint_rule=FeasibilityFirst(eps_cv=0.3)
        )
        engine = _EngineRows(2)
        _assign_objectives(engine, rows, problem, comparator)
        np.testing.assert_allclose(engine.get("F"), [[3.0], [1.0]])
        np.testing.assert_allclose(engine.get("G"), [[0.0], [0.5]])

    def test_assign_objectives_sends_penalty_values_and_zero_tier(self) -> None:
        problem = _make_problem(constrained=True)
        rows = _rows_with_true_values(
            problem,
            np.array([[0.2] + [0.0] * 4, [1.4] + [0.0] * 4]),
            np.arange(2, dtype=np.int64),
        )
        rows.update_array("f", np.array([[1.0], [4.0]]))
        rows.update_array("cv", np.array([0.5, 0.0]))
        comparator = SingleObjectiveComparator(
            direction=-1.0, constraint_rule=Penalty(10.0)
        )
        engine = _EngineRows(2)
        _assign_objectives(engine, rows, problem, comparator)
        np.testing.assert_allclose(engine.get("F"), [[6.0], [4.0]])
        np.testing.assert_allclose(engine.get("G"), [[0.0], [0.0]])

    def test_preparation_refuses_other_constraint_rules_and_names_them(self) -> None:
        problem = _make_problem(constrained=True)
        component = PymooAlgorithm(PymooGA(pop_size=4))
        root = Optimizer(
            problem,
            strategy=DirectStrategy(n_offspring=4, algorithm=component),
            comparator=SingleObjectiveComparator(
                direction=-1.0,
                constraint_rule=StochasticRanking(pf=0.5),
            ),
            initializer=LHSInitializer(4, 4),
            termination=max_fe(4),
        )
        _, diagnostics = preparation_diagnostics(root, problem)
        found = [
            item
            for item in diagnostics
            if item.code == "pymoo_unsupported_constraint_rule"
        ]
        assert len(found) == 1
        assert "StochasticRanking" in found[0].message
        assert any(
            "StochasticRanking" in message
            for message in validate_preparation(root, problem)
        )

        accepted = Optimizer(
            problem,
            strategy=DirectStrategy(n_offspring=4, algorithm=component),
            comparator=SingleObjectiveComparator(
                direction=-1.0, constraint_rule=Penalty(5.0)
            ),
            initializer=LHSInitializer(4, 4),
            termination=max_fe(4),
        )
        assert validate_preparation(accepted, problem) == []

    def test_mirror_without_ids_uses_saved_raw_columns(self) -> None:
        problem = _make_problem(constrained=True)
        component = PymooAlgorithm(PymooGA(pop_size=2))
        attrs = [
            PopulationAttribute("x", float, (problem.dim,), default=np.nan),
            PopulationAttribute("f", float, (problem.n_obj,), default=np.nan),
            PopulationAttribute("g", float, (problem.n_constraints,), default=0.0),
            PopulationAttribute("cv", float, (), default=0.0),
            *component.get_required_attrs(problem),
        ]
        population = Population(attrs, 2)
        population.extend(
            {
                "x": np.zeros((2, problem.dim)),
                "f": np.zeros((2, 1)),
                "g": np.zeros((2, problem.n_constraints)),
                "cv": np.zeros(2),
                "pymoo_idx": np.full(2, -1, dtype=np.int64),
            }
        )
        engine = _EngineRows(2)
        engine.set("X", np.array([[0.1] * problem.dim, [0.2] * problem.dim]))
        engine.set("F", np.array([[99.0], [98.0]]))
        engine.set("G", np.zeros((2, 1)))
        engine.set("CV", np.zeros(2))
        engine.set("saealib_raw_f", np.array([[1.0], [2.0]]))
        engine.set("saealib_raw_g", np.array([[3.0], [4.0]]))
        engine.set("saealib_raw_cv", np.array([5.0, 6.0]))
        _mirror_engine_population(population, None, engine, problem)
        np.testing.assert_allclose(population.get_array("f"), [[1.0], [2.0]])
        np.testing.assert_allclose(population.get_array("g"), [[3.0], [4.0]])
        np.testing.assert_allclose(population.get_array("cv"), [5.0, 6.0])


def test_repaired_candidates_survive_in_the_population_with_their_values() -> None:
    from saealib import Repair

    class HalfGrid(Repair):
        def repair(self, x, *, constraints, lb, ub):
            del constraints, lb, ub
            return np.round(x * 2) / 2

    def func(x: np.ndarray) -> float:
        return float(np.sum((x - 2.3) ** 2))

    result = minimize(
        Problem(func, dim=2, n_obj=1, direction=np.array([-1.0]), lb=[0, 0], ub=[9, 9]),
        algorithm=PymooAlgorithm(PymooGA(pop_size=N_POP)),
        strategy=DirectStrategy(),
        repair=HalfGrid(),
        pop_size=N_POP,
        max_fe=60,
        seed=0,
        verbose=False,
    )
    x = result.population.get_array("x")
    f = result.population.get_array("f")[:, 0]
    assert (x == np.round(x * 2) / 2).any(axis=1).all()
    np.testing.assert_allclose([func(row) for row in x], f)
