"""The pymoo algorithm adapter on the driven runtime."""

from __future__ import annotations

import copy
import random
from contextlib import closing
from typing import Any

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from _support.collection_helpers import (
    SAMPLE_GENOMES,
    SURROGATE_SOURCE_CODE,
    TRUE_SOURCE_CODE,
    assert_same_collection_rows,
    assert_same_collections,
    collection_ids,
    objective_source_codes,
)
from _support.component_fixtures import FixedInitializer, FixedRows
from _support.driven_runtimes import strategy_runtime_context
from _support.evaluation_plans import SplitPlanner
from _support.narrowing import random_state_tuple, root_strategy
from _support.operator_fixtures import ClampRepair
from _support.problems import (
    linear_permutation_problem,
    optional_constraint_sphere_problem,
)
from _support.run_copies import run_copy
from _support.runtime_control import drive_limited, settle_runtime
from _support.scripted_evaluators import (
    PartialScriptedEvaluator,
    ReversedDelivery,
    ScriptedEvaluator,
)
from _support.strategy_builders import (
    baseline_ga,
    generation_strategy,
    rbf_surrogate_manager,
)
from pymoo.algorithms.moo.gde3 import GDE3
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.soo.nonconvex.ga import GA as PymooGA  # noqa: N811
from pymoo.core.population import Population as PymooPopulation
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM

import saealib.algorithm as _sl_algorithm
import saealib.crossover as _sl_crossover
import saealib.mutation as _sl_mutation
from saealib import (
    max_gen,
    runtime_parameters,
)
from saealib.acquisition import MeanPrediction
from saealib.algorithm import GA
from saealib.comparator import SingleObjective
from saealib.comparator.constraint_rule import (
    Penalty,
    StochasticRanking,
)
from saealib.component.roles import roles_of
from saealib.core import Position, ProblemView
from saealib.diagnostics import Severity
from saealib.evaluator import Serial
from saealib.exceptions import (
    ConfigurationError,
    ReplacementRejectedError,
)
from saealib.execution._component_streams import _standalone
from saealib.execution._random_streams import _derive_stream
from saealib.execution.commit import (
    ReplaceComponent,
    SetParameter,
    _AppendEvaluatedRows,
    _AppendUnevaluatedRows,
)
from saealib.execution.optimizer import Optimizer as DrivenOptimizer
from saealib.execution.preparation import preparation_diagnostics, validate_preparation
from saealib.execution.step_status import StepStatus
from saealib.feedback import (
    FeedbackResult,
    Mixed,
)
from saealib.initializer import Random as DrivenRandom
from saealib.parent_selection import Sequential
from saealib.population import Archive, Population, PopulationAttribute
from saealib.population.genome import DenseVectorBatch
from saealib.problem import (
    Problem,
    ViolationAggregator,
)
from saealib.problem.constraint import (
    EqualityConstraint,
    InequalityConstraint,
)
from saealib.strategy import (
    Direct,
    PreSelection,
    ProposalResults,
    SteadyState,
)
from saealib.survivor_selection import Truncation
from saealib.variables import ContinuousVariable, IntegerVariable

_DIM = 2
_LOWER = [-5.0, -5.0]
_UPPER = [5.0, 5.0]


def _constrained_problem() -> Problem:
    return Problem(
        func=lambda x: np.asarray([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=_DIM,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=_LOWER,
        ub=_UPPER,
        constraints=[
            InequalityConstraint(
                lambda x: float(np.sum(np.asarray(x, dtype=float))) - 0.5
            ),
            EqualityConstraint(lambda x: float(np.asarray(x, dtype=float)[0]) - 0.25),
        ],
    )


def _zdt1(x: Any) -> np.ndarray:
    values = np.asarray(x, dtype=float)
    scale = 1.0 + 9.0 * float(np.sum(values[1:])) / (len(values) - 1)
    first = float(values[0])
    second = scale * (1.0 - np.sqrt(max(first / scale, 0.0)))
    return np.asarray([first, second])


def _threshold_constrained_problem() -> Problem:
    return Problem(
        func=lambda x: np.asarray([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=_DIM,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0] * _DIM,
        ub=[2.0] * _DIM,
        constraints=[
            InequalityConstraint(
                lambda x: float(np.sum(np.asarray(x, dtype=float))),
                threshold=1.0,
            ),
            EqualityConstraint(
                lambda x: float(np.asarray(x, dtype=float)[0])
                - float(np.asarray(x, dtype=float)[1])
                - 0.1,
                tolerance=0.2,
            ),
        ],
    )


def _multiobjective_problem() -> Problem:
    return Problem(
        func=_zdt1,
        dim=4,
        n_obj=2,
        direction=np.array([-1.0, -1.0]),
        lb=[0.0] * 4,
        ub=[1.0] * 4,
    )


class _FixedCandidatesGA(PymooGA):
    """Return fixed infill candidates regardless of pymoo's draws."""

    def __init__(self, candidates: Any, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.candidates = np.asarray(candidates, dtype=float)

    def _infill(self) -> Any:
        return PymooPopulation.new(X=self.candidates)


class _RecordingPymooGA(PymooGA):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.setup_seeds: list[int | None] = []

    def setup(
        self, problem: Any, verbose: bool = False, progress: bool = False, **kwargs: Any
    ) -> Any:
        self.setup_seeds.append(kwargs.get("seed"))
        return super().setup(problem, verbose=verbose, **kwargs)


def _pymoo(
    problem: Problem,
    engine: Any = None,
    *,
    allow_partial_tell: bool = False,
) -> _sl_algorithm.Pymoo:
    engine = PymooGA(pop_size=4) if engine is None else engine
    return _sl_algorithm.Pymoo(engine, allow_partial_tell=allow_partial_tell)


def _unused_archive() -> Archive:
    return Archive([PopulationAttribute("x", float, (), 0.0)], init_capacity=0)


def _unused_comparator() -> SingleObjective:
    return SingleObjective()


def _unused_feedback() -> FeedbackResult:
    return FeedbackResult(
        candidate_ids=np.empty(0, dtype=np.int64),
        f=np.empty((0, 1), dtype=float),
        g=None,
        cv=None,
        evaluated_mask=np.empty(0, dtype=bool),
        source=np.empty(0, dtype=np.uint8),
    )


def _ps(
    problem: Problem,
    algorithm: Any,
    *,
    n_candidates: int = 4,
    n_select: int = 2,
    manager: Any = None,
    feedback: Any = None,
) -> Any:
    return PreSelection(
        n_candidates,
        n_select,
        algorithm=algorithm,
        surrogate_manager=rbf_surrogate_manager() if manager is None else manager,
        acquisition=MeanPrediction(),
        feedback=feedback,
    )


def _initial_population(problem: Problem, rows: np.ndarray) -> Population:
    attrs = [
        PopulationAttribute("x", float, (problem.dim,), default=np.nan),
        PopulationAttribute("f", float, (problem.n_obj,), default=np.nan),
        PopulationAttribute("g", float, (problem.n_constraints,), default=0.0),
        PopulationAttribute("cv", float, (), default=0.0),
        PopulationAttribute("id", np.int64, (), default=-1),
        PopulationAttribute("pymoo_idx", np.int64, (), default=-1),
    ]
    population = Population(attrs, init_capacity=len(rows) + 4)
    xs = np.asarray(rows, dtype=float)
    population._extend_internal(
        {
            "x": xs,
            "f": np.asarray([problem.func(row) for row in xs], dtype=float),
            "g": np.zeros((len(xs), problem.n_constraints)),
            "cv": np.zeros(len(xs)),
            "id": np.arange(len(xs), dtype=np.int64),
            "pymoo_idx": np.full(len(xs), -1, dtype=np.int64),
        },
        preserve_ids=True,
    )
    return population


def _assert_rows(problem: Problem, collection: Any) -> None:
    x = np.asarray(collection.get_array("x"), dtype=float)
    f = np.asarray(collection.get_array("f"), dtype=float)
    expected = np.asarray([problem.func(row) for row in x], dtype=float)
    np.testing.assert_allclose(f, expected, rtol=1e-12, atol=1e-12)
    assert np.isfinite(f).all()


def _assert_mirrored(population: Any, component: Any) -> None:
    engine = component._working_engine
    assert engine is not None
    ids = collection_ids(population)
    assert len(ids) == len(set(ids))
    assert (
        ids
        == np.asarray(engine.pop.get("saealib_candidate_id"), dtype=np.int64).tolist()
    )
    assert np.asarray(population.get_array("pymoo_idx"), dtype=np.int64).tolist() == [
        -1
    ] * len(population)


class _NonCopyableGA(PymooGA):
    def __deepcopy__(self, memo: Any) -> Any:
        del memo
        raise RuntimeError("cannot copy")


class _UnverifiableEngine:
    def __init__(self) -> None:
        self.pop = None

    def setup(self, problem: Any, **kwargs: Any) -> None:
        del problem, kwargs
        raise RuntimeError("cannot determine size")

    def ask(self) -> Any:
        raise RuntimeError("cannot determine size")

    def tell(self, **kwargs: Any) -> None:
        del kwargs


class _FixedRows:
    def __init__(self, rows: int) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return self.rows


class _SimulatedSizeEngine:
    def __init__(self, rows: int) -> None:
        self.rows = rows
        self.pop = None

    def setup(self, problem: Any, **kwargs: Any) -> None:
        del problem, kwargs

    def ask(self) -> Any:
        return _FixedRows(self.rows)

    def tell(self, **kwargs: Any) -> None:
        del kwargs


_FAIL_TELL = {"remaining": 0}


class _FailTellGA(PymooGA):
    def tell(self, *args: Any, **kwargs: Any) -> Any:
        result = super().tell(*args, **kwargs)
        if _FAIL_TELL["remaining"]:
            _FAIL_TELL["remaining"] -= 1
            raise RuntimeError("tell failed")
        return result


class _StoringFailTellGA(_FailTellGA):
    """Record whether tell receives the population its ask stored."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.asked: Any = None
        self.told_asked: list[bool] = []

    def ask(self) -> Any:
        result = super().ask()
        self.asked = result
        return result

    def tell(self, *args: Any, **kwargs: Any) -> Any:
        infills = kwargs.get("infills")
        if infills is None and args:
            infills = args[0]
        self.told_asked.append(infills is not None and infills is self.asked)
        return super().tell(*args, **kwargs)


class _RefillablePymooComponent(_sl_algorithm.Pymoo):
    """Let a refill run tell a published ask in a later trial."""

    _allows_concurrent_asks = True


def _pymoo_pop_state(population: Any) -> dict[str, Any]:
    state: dict[str, Any] = {}
    for name in ("X", "F", "G", "H", "CV", "saealib_candidate_id"):
        try:
            value = population.get(name)
        except (KeyError, AttributeError, TypeError):
            value = None
        state[name] = None if value is None else np.asarray(value).tolist()
    return state


def test_component_assembly_roles_subclass_refusal_and_column_declaration() -> None:
    problem = optional_constraint_sphere_problem()
    engine = PymooGA(pop_size=4)
    public = _sl_algorithm.Pymoo(engine, allow_partial_tell=True)
    component = public
    assert isinstance(component, _sl_algorithm.Pymoo)
    assert component.pymoo_algorithm is engine
    assert component._working_engine is None
    assert component.allow_partial_tell is True
    assert not hasattr(component, "bounds")
    assert {role.name for role in roles_of(type(component))} == {
        "algorithm",
    }
    assert not hasattr(component, "contract")
    attrs = component.get_required_attrs(problem)
    assert [(attr.name, attr.dtype, attr.shape, attr.default) for attr in attrs] == [
        ("pymoo_idx", np.int64, (), -1)
    ]
    assert Direct(n_offspring=4, algorithm=public).algorithm is public

    class Derived(_sl_algorithm.Pymoo):
        pass

    assert isinstance(Derived(PymooGA(pop_size=4)), Derived)
    evaluator = ScriptedEvaluator()
    with (
        pytest.raises(ConfigurationError, match="BoundsService"),
        strategy_runtime_context(
            linear_permutation_problem(),
            Direct(
                n_offspring=4,
                algorithm=_sl_algorithm.Pymoo(PymooGA(pop_size=4)),
            ),
            evaluator,
            initializer=DrivenRandom(4, 4),
            termination=max_gen(2),
            seed=5,
        ),
    ):
        pass
    assert evaluator.submitted == []


def test_builtin_pymoo_ga_direct_run_completes_on_sphere() -> None:
    problem = optional_constraint_sphere_problem()
    engine = PymooGA(pop_size=4)
    component = _pymoo(problem, engine)
    with strategy_runtime_context(
        problem,
        Direct(n_offspring=4, algorithm=component),
        initializer=DrivenRandom(4, 4),
        termination=max_gen(3),
        seed=17,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        assert run.optimization.finish_reason == "termination"
        obs = run.optimization.observation
        assert (obs.gen, obs.fe, obs.decision_count) == (3, 16, 3)
        assert len(obs.population) == 4
        assert len(obs.archive) == 16
        _assert_mirrored(obs.population, component)
        _assert_rows(problem, obs.population)
        _assert_rows(problem, obs.archive)
        assert all(
            source == TRUE_SOURCE_CODE
            for source in objective_source_codes(obs.population)
        )
        assert all(
            source == TRUE_SOURCE_CODE for source in objective_source_codes(obs.archive)
        )
        assert all(
            source == TRUE_SOURCE_CODE
            for source in objective_source_codes(obs.pareto_archive)
        )


def test_refill_refuses_pymoo_algorithm_at_construction_and_replacement() -> None:
    problem = optional_constraint_sphere_problem()
    with pytest.raises(ConfigurationError, match="single pending ask"):
        SteadyState(algorithm=_pymoo(problem))
    first = baseline_ga(problem)
    strategy = SteadyState(algorithm=first)
    evaluator = ScriptedEvaluator()
    with strategy_runtime_context(
        problem,
        strategy,
        evaluator,
        initializer=DrivenRandom(4, 4),
        termination=max_gen(3),
        seed=7,
    ) as run:
        assert settle_runtime(run) is StepStatus.ADVANCED
        replacement = _pymoo(problem)
        charged = run.ledger.charged
        submitted = len(evaluator.submitted)
        run.request(ReplaceComponent(run.tree.position_of(first), replacement))
        with pytest.warns(RuntimeWarning, match="refused a change"):
            assert settle_runtime(run) is StepStatus.ADVANCED
        assert root_strategy(run, SteadyState).algorithm is first
        assert root_strategy(run, SteadyState).algorithm is not replacement
        assert (run.ledger.charged, len(evaluator.submitted)) == (
            charged + 1,
            submitted + 1,
        )


def test_generation_based_pymoo_run_completes() -> None:
    problem = optional_constraint_sphere_problem()
    engine = PymooGA(pop_size=4)
    strategy = _pymoo(problem, engine)
    with strategy_runtime_context(
        problem,
        generation_strategy(problem, gen_ctrl=2, algorithm=strategy),
        initializer=DrivenRandom(4, 4),
        termination=max_gen(2),
        seed=23,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        observation = run.optimization.observation
        assert (observation.gen, run.optimization.decision_count) == (3, 1)
        assert len(observation.population) == 4
        _assert_mirrored(observation.population, strategy)
        assert set(objective_source_codes(observation.population)) <= {
            TRUE_SOURCE_CODE,
            SURROGATE_SOURCE_CODE,
        }
        _assert_rows(problem, observation.archive)
        assert all(
            source == TRUE_SOURCE_CODE
            for source in objective_source_codes(observation.archive)
        )


@pytest.mark.parametrize("engine_type", [PymooGA, GDE3])
def test_constrained_pymoo_engine_receives_receiver_cv_for_threshold_and_tolerance(
    engine_type: Any,
) -> None:
    problem = _threshold_constrained_problem()
    component = _pymoo(problem, engine_type(pop_size=4))
    with strategy_runtime_context(
        problem,
        Direct(n_offspring=4, algorithm=component),
        initializer=DrivenRandom(4, 4),
        termination=max_gen(3),
        seed=19,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        engine_pop = component._working_engine.pop
        assert engine_pop is not None
        np.testing.assert_allclose(
            np.asarray(engine_pop.get("G"), dtype=float)[:, 0],
            np.asarray(obs.population.get_array("cv"), dtype=float),
            rtol=1e-12,
            atol=1e-12,
        )
        equality = engine_pop.get("H")
        assert equality is None or np.asarray(equality).shape[1] == 0
        for collection in (obs.population, obs.archive):
            x = np.asarray(collection.get_array("x"), dtype=float)
            expected_g = np.asarray(
                [problem.evaluate_constraints(row) for row in x], dtype=float
            )
            from saealib.execution._violation_values import aggregate_violations

            expected_cv = np.asarray(
                aggregate_violations(None, problem.constraints, expected_g, x),
                dtype=float,
            )
            np.testing.assert_allclose(
                collection.get_array("g"), expected_g, rtol=1e-12, atol=1e-12
            )
            np.testing.assert_allclose(
                collection.get_array("cv"), expected_cv, rtol=1e-12, atol=1e-12
            )


def test_builtin_pymoo_nsga2_multiobjective_run_completes() -> None:
    problem = _multiobjective_problem()
    engine = NSGA2(pop_size=4)
    component = _pymoo(problem, engine)
    with strategy_runtime_context(
        problem,
        Direct(n_offspring=4, algorithm=component),
        initializer=DrivenRandom(4, 4),
        termination=max_gen(2),
        seed=13,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        assert (obs.gen, obs.fe, obs.decision_count) == (2, 12, 2)
        assert len(obs.archive) == 12 and len(obs.pareto_archive) > 0
        _assert_mirrored(obs.population, component)
        _assert_rows(problem, obs.population)
        _assert_rows(problem, obs.archive)
        _assert_rows(problem, obs.pareto_archive)
        assert all(
            source == TRUE_SOURCE_CODE
            for source in objective_source_codes(obs.population)
        )
        assert all(
            source == TRUE_SOURCE_CODE for source in objective_source_codes(obs.archive)
        )


def test_builtin_pymoo_constrained_run_round_trips_g_and_cv() -> None:
    problem = _constrained_problem()
    engine = PymooGA(pop_size=4)
    component = _pymoo(problem, engine)
    with strategy_runtime_context(
        problem,
        Direct(n_offspring=4, algorithm=component),
        initializer=DrivenRandom(4, 4),
        termination=max_gen(1),
        seed=19,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        assert (obs.gen, obs.fe, obs.decision_count) == (1, 8, 1)
        _assert_mirrored(obs.population, component)
        for collection in (obs.population, obs.archive):
            x = np.asarray(collection.get_array("x"), dtype=float)
            g = np.asarray(collection.get_array("g"), dtype=float)
            cv = np.asarray(collection.get_array("cv"), dtype=float)
            expected_g = np.asarray(
                [problem.evaluate_constraints(row) for row in x], dtype=float
            )
            from saealib.execution._violation_values import aggregate_violations

            expected_cv = np.asarray(
                aggregate_violations(None, problem.constraints, expected_g, x),
                dtype=float,
            )
            np.testing.assert_allclose(g, expected_g, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(cv, expected_cv, rtol=1e-12, atol=1e-12)


def test_direct_uses_engine_count_and_refuses_initial_size_mismatch_at_first_ask() -> (
    None
):
    problem = optional_constraint_sphere_problem()
    engine = PymooGA(pop_size=4)
    component = _pymoo(problem, engine)
    evaluator = ScriptedEvaluator()
    with strategy_runtime_context(
        problem,
        Direct(n_offspring=2, algorithm=component),
        evaluator,
        initializer=DrivenRandom(4, 4),
        termination=max_gen(2),
        seed=7,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        assert (obs.gen, obs.fe, obs.decision_count) == (2, 12, 2)
        assert [len(request.candidate_ids) for request in evaluator.submitted] == [
            4,
            4,
            4,
        ]
        _assert_mirrored(obs.population, component)
    mismatch_engine = _RecordingPymooGA(pop_size=6)
    mismatch = _pymoo(problem, mismatch_engine)
    with strategy_runtime_context(
        problem,
        Direct(n_offspring=4, algorithm=mismatch),
        initializer=DrivenRandom(4, 4),
        termination=max_gen(2),
        seed=7,
    ) as run:
        position = run.tree.position_of(mismatch)
        assert run.step() is StepStatus.ADVANCED
        with pytest.raises(ConfigurationError) as raised:
            run.step()
        assert raised.value.code == "pymoo_pop_size_mismatch"
        assert raised.value.diagnostics[0].code == "pymoo_pop_size_mismatch"
        assert raised.value.diagnostics[0].path == position
        assert run.ledger.charged == 4
        assert mismatch._working_engine is None
        assert mismatch._initialized is False
        assert mismatch_engine.setup_seeds == []
        assert mismatch_engine.pop is None


def test_driven_component_rejects_tell_before_ask_and_invalid_indices() -> None:
    problem = optional_constraint_sphere_problem()
    engine = PymooGA(pop_size=4)
    component = _pymoo(problem, engine)
    population = _initial_population(problem, SAMPLE_GENOMES[:4])
    with _standalone(component, problem, seed=5):
        with pytest.raises(ConfigurationError, match="called before ask"):
            component.tell(
                population,
                population,
                _unused_feedback(),
                comparator=_unused_comparator(),
            )
        candidates = component.ask(
            population,
            _unused_archive(),
            n_offspring=4,
            comparator=_unused_comparator(),
        )
        evaluated = candidates.extract(np.arange(len(candidates)))
        evaluated.update_array(
            "f", np.asarray([problem.func(row) for row in evaluated.x], dtype=float)
        )
        bad = evaluated.extract(np.arange(len(evaluated)))
        bad.update_array("pymoo_idx", np.array([0, 1, 2, 9], dtype=np.int64))
        with pytest.raises(ConfigurationError, match="outside the infill"):
            component.tell(
                population, bad, _unused_feedback(), comparator=_unused_comparator()
            )
        duplicate = evaluated.extract(np.arange(len(evaluated)))
        duplicate.update_array("pymoo_idx", np.array([0, 1, 1, 2], dtype=np.int64))
        with pytest.raises(ConfigurationError, match="duplicate positions"):
            component.tell(
                population,
                duplicate,
                _unused_feedback(),
                comparator=_unused_comparator(),
            )


def test_driven_full_tell_scatters_reordered_offspring_and_ids() -> None:
    problem = optional_constraint_sphere_problem()
    engine = PymooGA(pop_size=4)
    component = _pymoo(problem, engine)
    population = _initial_population(problem, SAMPLE_GENOMES[:4])
    with _standalone(component, problem, seed=5):
        candidates = component.ask(
            population,
            _unused_archive(),
            n_offspring=4,
            comparator=_unused_comparator(),
        )
        evaluated = candidates.extract(np.arange(len(candidates)))
        evaluated.update_array(
            "f", np.asarray([problem.func(row) for row in evaluated.x], dtype=float)
        )
        evaluated.update_array("g", np.zeros((4, problem.n_constraints)))
        evaluated.update_array("cv", np.zeros(4))
        reordered = evaluated.extract(np.arange(len(evaluated))[::-1])
        assert not np.array_equal(
            reordered.get_array("pymoo_idx"), np.arange(len(reordered))
        )
        population = component.tell(
            population, reordered, _unused_feedback(), comparator=_unused_comparator()
        )
        idx = np.asarray(reordered.get_array("pymoo_idx"), dtype=np.int64)
        expected_f = np.empty((len(reordered), problem.n_obj), dtype=float)
        expected_f[idx] = -problem.direction * reordered.get_array("f")
        np.testing.assert_allclose(component._infills.get("F"), expected_f)
        expected_ids = np.empty(len(reordered), dtype=np.int64)
        expected_ids[idx] = reordered.get_array("id")
        np.testing.assert_array_equal(
            np.asarray(component._infills.get("saealib_candidate_id"), dtype=np.int64),
            expected_ids,
        )
        _assert_mirrored(population, component)
        _assert_rows(problem, population)


def test_driven_ask_repairs_candidates_with_repair_part_and_problem() -> None:
    from _support.driven_runtimes import strategy_runtime_context as _live_runtime

    class _Capture(Serial):
        def __init__(self) -> None:
            super().__init__()
            self.rows: list[np.ndarray] = []

        def evaluate_request(self, request: Any, problem: Any) -> Any:
            self.rows.append(np.asarray(request.x, dtype=float).copy())
            return super().evaluate_request(request, problem)

    handler = ClampRepair()
    problem = Problem(
        func=lambda x: np.asarray([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[IntegerVariable(-3, 3), ContinuousVariable(-2.0, 2.0)],
    )
    component = _pymoo(problem)
    evaluator = _Capture()
    with _live_runtime(
        problem,
        Direct(n_offspring=4, algorithm=component),
        evaluator=evaluator,
        initializer=DrivenRandom(4, 4),
        termination=max_gen(2),
        seed=5,
        repair=handler,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert handler.repairs == 4
        assert run.step() is StepStatus.ADVANCED
    x = evaluator.rows[-1]
    assert handler.repairs == 8
    assert (x <= 0.5).all()
    np.testing.assert_array_equal(x[:, 0], np.round(x[:, 0]))
    assert np.all(x >= problem.lb) and np.all(x <= problem.ub)


def test_partial_tell_is_refused_by_default_and_allowed_when_opted_in() -> None:
    problem = optional_constraint_sphere_problem()
    evaluator = ScriptedEvaluator()
    refused_engine = PymooGA(pop_size=4)
    with strategy_runtime_context(
        problem,
        _ps(problem, _pymoo(problem, refused_engine), n_candidates=4, n_select=2),
        evaluator,
        initializer=DrivenRandom(4, 4),
        termination=max_gen(1),
        seed=11,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.ledger.charged == 4
        with pytest.raises(ConfigurationError, match="received 2 of 4"):
            run.step()
        assert (run.ledger.charged, len(evaluator.submitted)) == (6, 2)

    allowed_engine = PymooGA(pop_size=4)
    allowed_component = _pymoo(problem, allowed_engine, allow_partial_tell=True)
    evaluator = ScriptedEvaluator()
    manager = rbf_surrogate_manager(recording=True)
    with strategy_runtime_context(
        problem,
        _ps(
            problem,
            allowed_component,
            n_candidates=4,
            n_select=2,
            manager=manager,
        ),
        evaluator,
        initializer=DrivenRandom(4, 4),
        termination=max_gen(1),
        seed=11,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        assert (obs.gen, obs.fe, obs.decision_count) == (1, 6, 1)
        initial_ids = evaluator.submitted[0].candidate_ids.tolist()
        selected_ids = evaluator.submitted[1].candidate_ids.tolist()
        assert len(selected_ids) == 2
        assert selected_ids != sorted(selected_ids)
        assert set(collection_ids(obs.population)) <= set(initial_ids) | set(
            selected_ids
        )
        _assert_mirrored(obs.population, allowed_component)
        assert all(
            source == TRUE_SOURCE_CODE
            for source in objective_source_codes(obs.population)
        )
        assert len(obs.archive) == 6
        assert all(
            source == TRUE_SOURCE_CODE for source in objective_source_codes(obs.archive)
        )
        assert manager.ends == [(1, 6)]
        _assert_rows(problem, obs.population)

    engine = PymooGA(pop_size=4)
    component = _pymoo(problem, engine)
    with strategy_runtime_context(
        problem,
        _ps(problem, component, n_candidates=4, n_select=4),
        initializer=DrivenRandom(4, 4),
        termination=max_gen(1),
        seed=11,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        assert (obs.gen, obs.fe, obs.decision_count) == (1, 8, 1)
        _assert_mirrored(obs.population, component)


def test_mixed_feedback_carries_pymoo_survivor_objective_sources() -> None:
    problem = optional_constraint_sphere_problem()
    # Fixed rows keep the survivor mix independent of pymoo's mating draws:
    # the origin is the best initial row and the fixed infills sit close to it.
    initial = np.array([[0.0, 0.0], [5.0, 0.0], [0.0, 5.0], [5.0, 5.0]])
    candidates = np.array([[0.1, 0.1], [-0.1, 0.1], [0.1, -0.1], [-0.1, -0.1]])
    engine = _FixedCandidatesGA(candidates, pop_size=4)
    component = _pymoo(problem, engine)
    with strategy_runtime_context(
        problem,
        _ps(
            problem,
            component,
            n_candidates=4,
            n_select=2,
            feedback=Mixed(),
        ),
        initializer=FixedInitializer(initial),
        termination=max_gen(1),
        seed=11,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        sources = objective_source_codes(obs.population)
        assert TRUE_SOURCE_CODE in sources and SURROGATE_SOURCE_CODE in sources
        assert all(
            source == TRUE_SOURCE_CODE for source in objective_source_codes(obs.archive)
        )
        assert len(obs.archive) == 6
        _assert_mirrored(obs.population, component)


def test_hard_budget_is_refused_or_partial_told_before_overspending() -> None:
    problem = optional_constraint_sphere_problem()
    evaluator = ScriptedEvaluator()
    with strategy_runtime_context(
        problem,
        Direct(n_offspring=4, algorithm=_pymoo(problem)),
        evaluator,
        initializer=DrivenRandom(4, 4),
        termination=max_gen(2),
        seed=5,
        hard_max_fe=5,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.FINISHED
        assert run.optimization.finish_reason == "hard_max_fe"
        assert (run.ledger.charged, len(evaluator.submitted)) == (4, 1)

    engine = PymooGA(pop_size=4)
    component = _pymoo(problem, engine, allow_partial_tell=True)
    evaluator = ScriptedEvaluator()
    with strategy_runtime_context(
        problem,
        _ps(
            problem,
            component,
            n_candidates=4,
            n_select=2,
        ),
        evaluator,
        initializer=DrivenRandom(4, 4),
        termination=max_gen(2),
        seed=11,
        hard_max_fe=5,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        assert obs.finish_reason == "hard_max_fe"
        assert (obs.fe, obs.decision_count) == (4, 0)
        assert [len(request.candidate_ids) for request in evaluator.submitted] == [4]

    evaluator = ScriptedEvaluator()
    with strategy_runtime_context(
        problem,
        _ps(problem, _pymoo(problem), n_candidates=4, n_select=2),
        evaluator,
        initializer=DrivenRandom(4, 4),
        termination=max_gen(2),
        seed=11,
        hard_max_fe=5,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.FINISHED
        assert run.optimization.finish_reason == "hard_max_fe"
        assert (run.ledger.charged, len(evaluator.submitted)) == (4, 1)


def test_engine_seed_is_drawn_once_into_the_working_engine() -> None:
    problem = optional_constraint_sphere_problem()
    engine = _RecordingPymooGA(pop_size=4)
    component = _pymoo(problem, engine)
    population = _initial_population(problem, SAMPLE_GENOMES[:4])
    with _standalone(component, problem, seed=5):
        probe = copy.deepcopy(component.rng)
        expected = int(probe.integers(0, 2**31 - 1))
        expected_next = int(probe.integers(0, 2**31 - 1))
        first = component.ask(
            population,
            _unused_archive(),
            n_offspring=4,
            comparator=_unused_comparator(),
        )
        second = component.ask(
            population,
            _unused_archive(),
            n_offspring=4,
            comparator=_unused_comparator(),
        )
        assert len(first) == 4 and len(second) == 4
        assert component._working_engine.setup_seeds == [expected]
        assert engine.setup_seeds == []
        assert int(component.rng.integers(0, 2**31 - 1)) == expected_next


@pytest.mark.parametrize("configured_seed", [1, 999])
def test_configured_engine_seed_is_ignored_on_standalone_binding(
    configured_seed: int,
) -> None:
    from pymoo.core.problem import Problem as PymooCoreProblem

    class _Sphere(PymooCoreProblem):
        def __init__(self) -> None:
            super().__init__(
                n_var=_DIM, n_obj=1, xl=np.array(_LOWER), xu=np.array(_UPPER)
            )

        def _evaluate(self, x: Any, out: Any, *args: Any, **kwargs: Any) -> None:
            out["F"] = np.sum(np.asarray(x) ** 2, axis=1, keepdims=True)

    problem = optional_constraint_sphere_problem()
    engine = _RecordingPymooGA(pop_size=4, seed=configured_seed)
    component = _pymoo(problem, engine)
    population = _initial_population(problem, SAMPLE_GENOMES[:4])
    with _standalone(component, problem, seed=5):
        probe = copy.deepcopy(component.rng)
        expected = int(probe.integers(0, 2**31 - 1))
        result = component.ask(
            population,
            _unused_archive(),
            n_offspring=4,
            comparator=_unused_comparator(),
        )
        assert len(result) == 4
        working = component._working_engine
        assert isinstance(working, _RecordingPymooGA)
        assert working.setup_seeds == [expected]
    assert engine.setup_seeds == []
    assert engine.seed == configured_seed
    assert engine.pop is None

    direct = _RecordingPymooGA(pop_size=4, seed=configured_seed)
    direct.setup(_Sphere(), verbose=False)
    assert direct.seed == configured_seed
    assert direct.random_state is not None
    expected_state = np.random.default_rng(configured_seed).bit_generator.state
    assert direct.random_state.bit_generator.state == expected_state


def test_configured_engine_seed_is_ignored_in_runtime() -> None:
    observations = []
    for configured_seed in (1, 999):
        problem = optional_constraint_sphere_problem()
        engine = _RecordingPymooGA(pop_size=4, seed=configured_seed)
        component = _pymoo(problem, engine)
        with strategy_runtime_context(
            problem,
            Direct(n_offspring=4, algorithm=component),
            initializer=FixedRows(SAMPLE_GENOMES[:4].tolist()),
            termination=max_gen(2),
            seed=11,
        ) as run:
            assert drive_limited(run)[-1] is StepStatus.FINISHED
            observation = run.optimization.observation
            population = observation.population
            working = component._working_engine
            assert isinstance(working, _RecordingPymooGA)
            observations.append(
                (
                    list(working.setup_seeds),
                    np.asarray(
                        population.get_array("x")[: len(population)], dtype=float
                    ).copy(),
                )
            )
        assert engine.setup_seeds == []
        assert engine.seed == configured_seed
        assert engine.pop is None
    assert observations[0][0] == observations[1][0]
    np.testing.assert_array_equal(observations[0][1], observations[1][1])


def test_columns_follow_pymoo_replacement_and_reinsertion_rebuilds_engine() -> None:
    problem = optional_constraint_sphere_problem()
    strategy = Direct(n_offspring=4, algorithm=baseline_ga(problem))
    with strategy_runtime_context(
        problem,
        strategy,
        initializer=DrivenRandom(4, 4),
        termination=max_gen(5),
        seed=5,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert "pymoo_idx" not in run.optimization.published.population.schema
        engine = _RecordingPymooGA(pop_size=4)
        pymoo = _pymoo(problem, engine)
        position = run.tree.position_of(strategy.algorithm)
        run.request(ReplaceComponent(position, pymoo))
        assert run.step() is StepStatus.ADVANCED
        assert "pymoo_idx" in run.optimization.published.population.schema
        assert "pymoo_idx" in run.optimization.published.archive.schema
        first = run_copy(run, pymoo)
        _assert_mirrored(run.optimization.observation.population, first)
        assert pymoo._working_engine is None
        assert engine.setup_seeds == []
        run.request(ReplaceComponent(position, baseline_ga(problem)))
        assert run.step() is StepStatus.ADVANCED
        assert "pymoo_idx" not in run.optimization.published.population.schema
        assert "pymoo_idx" not in run.optimization.published.archive.schema
        run.request(ReplaceComponent(position, pymoo))
        assert run.step() is StepStatus.ADVANCED
        original, pymoo = pymoo, run_copy(run, pymoo)
        assert original._working_engine is None
        assert pymoo._initialized is True
        assert pymoo._working_engine is not None
        assert engine.setup_seeds == []
        expected = _derive_stream(
            run.streams._entropy,
            run.tree.position_of(pymoo),
            None,
            run.streams._numbers,
        )
        assert pymoo._working_engine.setup_seeds == [
            int(expected.integers(0, 2**31 - 1))
        ]


def test_mismatched_replacement_is_rejected_before_publication() -> None:
    problem = optional_constraint_sphere_problem()
    strategy = Direct(n_offspring=4, algorithm=baseline_ga(problem))
    with strategy_runtime_context(
        problem,
        strategy,
        initializer=DrivenRandom(4, 4),
        termination=max_gen(4),
        seed=5,
        on_rejection="stop",
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        assert run.ledger.charged == 8
        original = strategy.algorithm
        position = run.tree.position_of(original)
        version = run.configuration_version
        published = run.optimization.published
        population_rows = len(published.population)
        archive_rows = len(published.archive)
        columns = list(published.population.schema)
        mismatch = _pymoo(problem, PymooGA(pop_size=6))
        run.request(ReplaceComponent(position, mismatch))
        with pytest.raises(ReplacementRejectedError) as raised:
            run.step()
        error = raised.value
        assert error.recoverable is True
        assert [item.code for item in error.diagnostics] == ["pymoo_pop_size_mismatch"]
        assert error.diagnostics[0].path == position
        assert error.version == version
        assert run.configuration_version == version
        assert run.optimization.published is published
        assert strategy.algorithm is original
        assert len(run.optimization.published.population) == population_rows
        assert len(run.optimization.published.archive) == archive_rows
        assert list(run.optimization.published.population.schema) == columns
        assert run.ledger.charged == 8


def test_non_final_delivery_does_not_initialize_pymoo_engine() -> None:
    problem = optional_constraint_sphere_problem()
    manager = rbf_surrogate_manager(recording=True)
    component = _pymoo(problem)
    strategy = _ps(problem, component, manager=manager, n_candidates=4, n_select=2)
    results = ProposalResults(
        candidates=_initial_population(problem, SAMPLE_GENOMES[:4]),
        predictions=None,
        plan_state=None,
        evaluated=None,
        arrived=None,
        final=False,
    )
    assert (
        strategy.apply_results(results, results.candidates, None, comparator=object())
        is results.candidates
    )
    assert manager.ends == []
    assert component._working_engine is None
    assert component.pymoo_algorithm.pop is None


def test_pymoo_partial_tell_matches_across_sync_reversed_and_partial_arrivals() -> None:
    observations = []
    for mode in ("sync", "reversed", "partial"):
        problem = optional_constraint_sphere_problem()
        engine = PymooGA(pop_size=4)
        evaluator = {
            "sync": Serial(),
            "reversed": ReversedDelivery(),
            "partial": PartialScriptedEvaluator(),
        }[mode]
        with strategy_runtime_context(
            problem,
            _ps(
                problem,
                _pymoo(problem, engine, allow_partial_tell=True),
                n_candidates=4,
                n_select=2,
            ),
            evaluator,
            initializer=DrivenRandom(4, 4),
            termination=max_gen(1),
            seed=23,
            **({"max_pending": 2} if mode == "reversed" else {}),
        ) as run:
            if mode == "reversed":
                assert isinstance(evaluator, ReversedDelivery)
                assert run.step() is StepStatus.ADVANCED
                evaluator.reverse = True
                assert drive_limited(run)[-1] is StepStatus.FINISHED
                assert evaluator.delivered == [1, 2, 4, 3]
            else:
                assert drive_limited(run)[-1] is StepStatus.FINISHED
            obs = run.optimization.observation
            assert (obs.fe, obs.decision_count) == (6, 1)
            observations.append(obs)
    for other in observations[1:]:
        for name in ("population", "archive", "pareto_archive"):
            assert_same_collection_rows(
                getattr(observations[0], name),
                getattr(other, name),
                ("x", "f", "g", "cv", "objective_source", "id", "pymoo_idx"),
            )


def test_pymoo_operators_run_in_driven_ga_and_crossover_prob_is_settable() -> None:
    problem = optional_constraint_sphere_problem()
    crossover = _sl_crossover.Pymoo(SBX(eta=15))
    mutation = _sl_mutation.Pymoo(PM(eta=20))
    algorithm = GA(
        crossover=crossover,
        mutation=mutation,
        parent_selection=Sequential(),
        survivor_selection=Truncation(),
    )
    strategy = Direct(n_offspring=4, algorithm=algorithm)
    with strategy_runtime_context(
        problem,
        strategy,
        initializer=DrivenRandom(4, 4),
        termination=max_gen(2),
        seed=5,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        run.request(SetParameter(run.tree.position_of(crossover), "prob", 0.25))
        assert run.step() is StepStatus.ADVANCED
        assert crossover.prob == 0.25
        old_mutation = algorithm.mutation
        run.request(SetParameter(run.tree.position_of(old_mutation), "prob", 0.5))
        assert run.step() is StepStatus.ADVANCED
        assert algorithm.mutation is not old_mutation
        assert algorithm.mutation.prob == 0.5
        assert algorithm.mutation.prob_var is None
        assert old_mutation.prob == 1.0
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        assert (obs.gen, obs.fe) == (2, 12)
        _assert_rows(problem, obs.population)


def test_failed_trial_after_tell_and_retry_match_a_clean_run() -> None:
    def run(failing: bool) -> Any:
        problem = optional_constraint_sphere_problem()
        engine = _FailTellGA(pop_size=4)
        component = _pymoo(problem, engine)
        _FAIL_TELL["remaining"] = 0
        try:
            with strategy_runtime_context(
                problem,
                Direct(n_offspring=4, algorithm=component),
                initializer=FixedRows(SAMPLE_GENOMES[:4].tolist()),
                termination=max_gen(3),
                seed=5,
            ) as runtime:
                assert runtime.step() is StepStatus.ADVANCED
                if failing:
                    _FAIL_TELL["remaining"] = 1
                while True:
                    try:
                        status = runtime.step()
                        break
                    except RuntimeError as error:
                        assert "tell failed" in str(error)
                assert status is StepStatus.ADVANCED
                assert drive_limited(runtime)[-1] is StepStatus.FINISHED
                observation = runtime.optimization.observation
                return (
                    observation,
                    observation.population.extract(
                        np.arange(len(observation.population))
                    ),
                    observation.archive.extract(np.arange(len(observation.archive))),
                )
        finally:
            _FAIL_TELL["remaining"] = 0

    clean, clean_population, clean_archive = run(False)
    retried, retried_population, retried_archive = run(True)
    assert (retried.gen, retried.fe, retried.decision_count) == (
        clean.gen,
        clean.fe,
        clean.decision_count,
    )
    assert_same_collections(
        clean_population,
        retried_population,
        ("x", "f", "g", "cv", "id"),
    )
    assert_same_collections(
        clean_archive,
        retried_archive,
        ("x", "f", "g", "cv", "id"),
    )


def _drive_pymoo_tell_in_later_trial(
    failing: bool,
) -> tuple[tuple[int, int, int, int], dict[str, np.ndarray]]:
    problem = optional_constraint_sphere_problem()
    public = _sl_algorithm.Pymoo(_StoringFailTellGA(pop_size=4))
    component = _RefillablePymooComponent(
        pymoo_algorithm=public.pymoo_algorithm,
        allow_partial_tell=public.allow_partial_tell,
    )
    _FAIL_TELL["remaining"] = 0
    try:
        with strategy_runtime_context(
            problem,
            SteadyState(algorithm=component, evaluation_planner=SplitPlanner()),
            ScriptedEvaluator(),
            initializer=FixedRows(SAMPLE_GENOMES[:4].tolist()),
            termination=max_gen(3),
            seed=5,
            max_pending=2,
        ) as run:
            assert run.step() is StepStatus.ADVANCED
            assert run.step() is StepStatus.ADVANCED
            engine = component._working_engine
            infills = component._infills
            assert engine is not None and infills is not None
            assert engine.asked is infills
            infills_state = _pymoo_pop_state(infills)
            observation = run.optimization.observation
            counts = (
                observation.gen,
                observation.fe,
                run.optimization.decision_count,
                run.ledger.charged,
            )
            population = {
                name: np.array(observation.population.get_array(name), copy=True)
                for name in ("x", "f", "id", "pymoo_idx")
            }
            if failing:
                _FAIL_TELL["remaining"] = 1
                with pytest.raises(RuntimeError, match="tell failed"):
                    run.step()
                _FAIL_TELL["remaining"] = 0
                assert component._working_engine is engine
                assert component._infills is infills
                assert engine.asked is infills
                assert _pymoo_pop_state(infills) == infills_state
                after = run.optimization.observation
                assert (
                    after.gen,
                    after.fe,
                    run.optimization.decision_count,
                    run.ledger.charged,
                ) == counts
                for name, expected in population.items():
                    np.testing.assert_array_equal(
                        after.population.get_array(name), expected
                    )
            assert drive_limited(run)[-1] is StepStatus.FINISHED
            assert component._working_engine is not None
            assert all(component._working_engine.told_asked)
            observation = run.optimization.observation
            arrays = {}
            for prefix, collection in (
                ("population", observation.population),
                ("archive", observation.archive),
            ):
                for name in ("x", "f", "g", "cv", "id", "pymoo_idx"):
                    arrays[f"{prefix}.{name}"] = np.array(
                        collection.get_array(name), copy=True
                    )
            return (
                (
                    observation.gen,
                    observation.fe,
                    run.optimization.decision_count,
                    run.ledger.charged,
                ),
                arrays,
            )
    finally:
        _FAIL_TELL["remaining"] = 0


def test_tell_failure_after_published_pymoo_ask_retries_like_a_clean_run() -> None:
    clean_counts, clean_arrays = _drive_pymoo_tell_in_later_trial(False)
    retried_counts, retried_arrays = _drive_pymoo_tell_in_later_trial(True)

    assert retried_counts == clean_counts
    for name, expected in clean_arrays.items():
        np.testing.assert_array_equal(retried_arrays[name], expected)


def test_user_engine_is_unchanged_after_a_driven_run() -> None:
    problem = optional_constraint_sphere_problem()
    engine = _RecordingPymooGA(pop_size=4)
    component = _pymoo(problem, engine)
    with strategy_runtime_context(
        problem,
        Direct(n_offspring=4, algorithm=component),
        initializer=FixedRows(SAMPLE_GENOMES[:4].tolist()),
        termination=max_gen(2),
        seed=5,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
    assert component.pymoo_algorithm is engine
    assert component._working_engine is not None
    assert component._working_engine is not engine
    assert engine.setup_seeds == []
    assert engine.pop is None
    assert engine.problem is None
    assert engine.seed is None
    assert engine.random_state is None
    assert engine.is_initialized is False


def test_restoring_a_never_used_component_leaves_it_untouched() -> None:
    problem = optional_constraint_sphere_problem()
    engine = _RecordingPymooGA(pop_size=4)
    component = _pymoo(problem, engine)
    component._restore_construction_state()
    assert component._working_engine is None
    assert component._initialized is False
    assert component._infills is None
    assert component.pymoo_algorithm is engine
    assert engine.setup_seeds == []
    assert engine.pop is None


def test_noncopyable_engine_is_refused_at_construction_with_position() -> None:
    problem = optional_constraint_sphere_problem()
    component = _pymoo(problem, _NonCopyableGA(pop_size=4))
    evaluator = ScriptedEvaluator()
    with (
        pytest.raises(ConfigurationError) as raised,
        strategy_runtime_context(
            problem,
            Direct(n_offspring=4, algorithm=component),
            evaluator,
            initializer=DrivenRandom(4, 4),
            termination=max_gen(2),
            seed=7,
        ),
    ):
        pass
    assert raised.value.code == "pristine_copy_unavailable"
    diagnostic = raised.value.diagnostics[0]
    assert diagnostic.code == "pristine_copy_unavailable"
    assert diagnostic.path == Position.parse("strategy.algorithm")
    assert "cannot deep-copy its wrapped engine" in diagnostic.message
    assert "private working copy" in diagnostic.message
    assert "construction-time" not in diagnostic.message
    assert "fresh instance" not in diagnostic.message
    assert "engine that can be copied" in diagnostic.resolutions[0]
    assert evaluator.submitted == []
    assert component._working_engine is None


def test_noncopyable_engine_is_reported_by_preparation_with_position() -> None:
    problem = optional_constraint_sphere_problem()
    component = _pymoo(problem, _NonCopyableGA(pop_size=4))
    root = DrivenOptimizer(
        strategy=Direct(n_offspring=4, algorithm=component),
        initializer=DrivenRandom(4, 4),
        termination=max_gen(2),
    )
    tree, diagnostics = preparation_diagnostics(root, problem)
    found = [item for item in diagnostics if item.code == "pristine_copy_unavailable"]
    assert len(found) == 1
    assert found[0].severity is Severity.ERROR
    assert found[0].path == tree.position_of(component)
    assert validate_preparation(root, problem) == [str(found[0])]


def test_noncopyable_engine_is_refused_as_replacement_before_publication() -> None:
    problem = optional_constraint_sphere_problem()
    strategy = Direct(n_offspring=4, algorithm=baseline_ga(problem))
    replacement = _pymoo(problem, _NonCopyableGA(pop_size=4))
    with strategy_runtime_context(
        problem,
        strategy,
        initializer=DrivenRandom(4, 4),
        termination=max_gen(4),
        seed=5,
        on_rejection="stop",
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        original = strategy.algorithm
        position = run.tree.position_of(original)
        version = run.configuration_version
        published = run.optimization.published
        population_rows = len(published.population)
        archive_rows = len(published.archive)
        columns = list(published.population.schema)
        charged = run.ledger.charged
        run.request(ReplaceComponent(position, replacement))
        with pytest.raises(ReplacementRejectedError) as raised:
            run.step()
        error = raised.value
        assert error.recoverable is True
        assert [item.code for item in error.diagnostics] == [
            "component_protocol_mismatch"
        ]
        assert "cannot be copied" in error.diagnostics[0].message
        assert error.diagnostics[0].path == position
        assert error.version == version
        assert run.configuration_version == version
        assert run.optimization.published is published
        assert strategy.algorithm is original
        assert len(run.optimization.published.population) == population_rows
        assert len(run.optimization.published.archive) == archive_rows
        assert list(run.optimization.published.population.schema) == columns
        assert run.ledger.charged == charged


def test_initial_mismatch_is_refused_at_first_ask_before_rng_draw_and_setup() -> None:
    problem = optional_constraint_sphere_problem()
    engine = _RecordingPymooGA(pop_size=6)
    component = _pymoo(problem, engine)
    population = _initial_population(problem, SAMPLE_GENOMES[:4])
    with _standalone(component, problem, seed=5):
        before = copy.deepcopy(component.rng.bit_generator.state)
        with pytest.raises(ConfigurationError) as raised:
            component.ask(
                population,
                _unused_archive(),
                n_offspring=4,
                comparator=_unused_comparator(),
            )
        assert raised.value.code == "pymoo_pop_size_mismatch"
        assert component.rng.bit_generator.state == before
    assert component._working_engine is None
    assert component._initialized is False
    assert engine.setup_seeds == []
    assert engine.pop is None


def test_unverified_population_size_is_reported_by_preparation_at_engine_position() -> (
    None
):
    problem = optional_constraint_sphere_problem()
    component = _pymoo(problem, _UnverifiableEngine())
    root = DrivenOptimizer(
        strategy=Direct(n_offspring=4, algorithm=component),
        initializer=DrivenRandom(4, 4),
        termination=max_gen(2),
    )
    tree, diagnostics = preparation_diagnostics(root, problem)
    found = [item for item in diagnostics if item.code == "pymoo_pop_size_unverified"]
    assert len(found) == 1
    assert found[0].severity is Severity.WARNING
    assert found[0].path == tree.position_of(component)
    assert validate_preparation(root, problem) == []


def test_engine_without_pop_size_is_checked_through_the_simulated_size() -> None:
    from pymoo.algorithms.soo.nonconvex.nelder import NelderMead

    problem = optional_constraint_sphere_problem()
    component = _pymoo(problem, _SimulatedSizeEngine(4))
    view = ProblemView(problem)
    assert component.check_problem(view, 4) == ()
    mismatch = component.check_problem(view, 5)
    assert [item.code for item in mismatch] == ["pymoo_pop_size_mismatch"]
    root = DrivenOptimizer(
        strategy=Direct(n_offspring=4, algorithm=component),
        initializer=DrivenRandom(4, 4),
        termination=max_gen(2),
    )
    _, diagnostics = preparation_diagnostics(root, problem)
    assert all(item.code != "pymoo_pop_size_unverified" for item in diagnostics)

    strategy = Direct(n_offspring=4, algorithm=baseline_ga(problem))
    with strategy_runtime_context(
        problem,
        strategy,
        initializer=DrivenRandom(4, 4),
        termination=max_gen(4),
        seed=5,
        on_rejection="stop",
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        position = run.tree.position_of(strategy.algorithm)
        replacement = _pymoo(problem, NelderMead())
        run.request(ReplaceComponent(position, replacement))
        with pytest.raises(ReplacementRejectedError) as raised:
            run.step()
        assert [item.code for item in raised.value.diagnostics] == [
            "pymoo_pop_size_mismatch"
        ]
        assert raised.value.diagnostics[0].path == position


def test_initial_mismatch_with_simulated_size_reports_message_and_position() -> None:
    problem = optional_constraint_sphere_problem()
    component = _pymoo(problem, _SimulatedSizeEngine(2))
    with strategy_runtime_context(
        problem,
        Direct(n_offspring=4, algorithm=component),
        initializer=FixedRows(SAMPLE_GENOMES[:4].tolist()),
        termination=max_gen(2),
        seed=7,
    ) as run:
        position = run.tree.position_of(component)
        assert run.step() is StepStatus.ADVANCED
        with pytest.raises(ConfigurationError) as raised:
            run.step()
        error = raised.value
        assert error.code == "pymoo_pop_size_mismatch"
        diagnostic = error.diagnostics[0]
        assert diagnostic.code == "pymoo_pop_size_mismatch"
        assert diagnostic.path == position
        assert "(2, from its first population)" in diagnostic.message
        assert "from its own pop_size" not in diagnostic.message
        assert run.ledger.charged == 4
        assert component._working_engine is None


def test_size_simulation_leaves_global_random_states_unchanged() -> None:
    problem = optional_constraint_sphere_problem()
    component = _pymoo(problem, _SimulatedSizeEngine(4))
    root = DrivenOptimizer(
        strategy=Direct(n_offspring=4, algorithm=component),
        initializer=DrivenRandom(4, 4),
        termination=max_gen(2),
    )
    np.random.seed(123)  # noqa: NPY002
    random.seed(123)
    np_before = random_state_tuple(np.random.get_state())  # noqa: NPY002
    py_before = random.getstate()
    _, diagnostics = preparation_diagnostics(root, problem)
    np_after = random_state_tuple(np.random.get_state())  # noqa: NPY002
    assert np_after[0] == np_before[0]
    np.testing.assert_array_equal(np_after[1], np_before[1])
    assert tuple(np_after[2:]) == tuple(np_before[2:])
    assert random.getstate() == py_before
    assert all(item.code != "pymoo_pop_size_unverified" for item in diagnostics)


def test_pymoo_population_rows_are_refused_at_acceptance() -> None:
    problem = optional_constraint_sphere_problem()
    component = _pymoo(problem)
    with strategy_runtime_context(
        problem,
        Direct(n_offspring=4, algorithm=component),
        initializer=DrivenRandom(4, 4),
        termination=max_gen(2),
        seed=7,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        position = run.tree.position_of(component)
        version = run.configuration_version
        published = run.optimization.published
        population_rows = len(published.population)
        archive_rows = len(published.archive)
        columns = list(published.population.schema)
        charged = run.ledger.charged
        commands = (
            _AppendEvaluatedRows(
                DenseVectorBatch(np.array([[0.1, 0.2]])),
                np.array([[-999.0]]),
                target="population",
            ),
            _AppendUnevaluatedRows(
                DenseVectorBatch(np.array([[0.1, 0.2]])),
                target="population",
            ),
        )
        for command in commands:
            with pytest.raises(ConfigurationError) as raised:
                run.request(command)
            assert str(position) in str(raised.value)
            assert "population.accepts_injected_rows=False" in str(raised.value)
            assert run._rows == []
        assert run.configuration_version == version
        assert run.optimization.published is published
        assert len(run.optimization.published.population) == population_rows
        assert len(run.optimization.published.archive) == archive_rows
        assert list(run.optimization.published.population.schema) == columns
        assert run.ledger.charged == charged


def test_pymoo_portable_checkpointing_refuses_initial_and_replacement() -> None:
    problem = optional_constraint_sphere_problem()
    initial = Direct(n_offspring=4, algorithm=_pymoo(problem))
    evaluator = ScriptedEvaluator()
    with (
        pytest.raises(ConfigurationError) as raised,
        strategy_runtime_context(
            problem,
            initial,
            evaluator,
            initializer=DrivenRandom(4, 4),
            termination=max_gen(2),
            seed=7,
            portable_checkpointing=True,
        ),
    ):
        pass
    assert raised.value.code == "state_not_checkpointable"
    assert raised.value.diagnostics[0].code == "state_not_checkpointable"
    assert raised.value.diagnostics[0].path == Position.parse("strategy.algorithm")
    assert evaluator.submitted == []

    strategy = Direct(n_offspring=4, algorithm=baseline_ga(problem))
    replacement = _pymoo(problem)
    with strategy_runtime_context(
        problem,
        strategy,
        initializer=DrivenRandom(4, 4),
        termination=max_gen(4),
        seed=5,
        on_rejection="stop",
        portable_checkpointing=True,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        original = strategy.algorithm
        position = run.tree.position_of(original)
        version = run.configuration_version
        published = run.optimization.published
        population_rows = len(published.population)
        archive_rows = len(published.archive)
        columns = list(published.population.schema)
        charged = run.ledger.charged
        run.request(ReplaceComponent(position, replacement))
        with pytest.raises(ReplacementRejectedError) as rejected:
            run.step()
        error = rejected.value
        assert error.recoverable is True
        assert [item.code for item in error.diagnostics] == ["state_not_checkpointable"]
        assert error.diagnostics[0].path == position
        assert error.version == version
        assert run.configuration_version == version
        assert run.optimization.published is published
        assert strategy.algorithm is original
        assert len(run.optimization.published.population) == population_rows
        assert len(run.optimization.published.archive) == archive_rows
        assert list(run.optimization.published.population.schema) == columns
        assert run.ledger.charged == charged


def test_penalty_run_mirrors_raw_values_not_penalized_channels() -> None:
    from saealib.comparator import SingleObjective

    problem = _threshold_constrained_problem()
    component = _pymoo(problem, PymooGA(pop_size=4))
    root = DrivenOptimizer(
        strategy=Direct(n_offspring=4, algorithm=component),
        initializer=DrivenRandom(4, 4),
        termination=max_gen(2),
        comparator=SingleObjective(constraint_rule=Penalty(10.0)),
    )
    with closing(_runtime_configured(root, problem, Serial(), seed=19)) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        observation = run.optimization.observation
        engine = component._working_engine
        assert engine is not None
        engine_pop = engine.pop
        assert engine_pop is not None
        engine_f = np.asarray(engine_pop.get("F"), dtype=float)
        for collection in (observation.population, observation.archive):
            x = np.asarray(collection.get_array("x"), dtype=float)
            f = np.asarray(collection.get_array("f"), dtype=float)
            g = np.asarray(collection.get_array("g"), dtype=float)
            cv = np.asarray(collection.get_array("cv"), dtype=float)
            expected_f = np.asarray([problem.func(row) for row in x]).reshape(-1, 1)
            expected_g = np.asarray(
                [problem.evaluate_constraints(row) for row in x], dtype=float
            )
            from saealib.execution._violation_values import aggregate_violations

            expected_cv = np.asarray(
                aggregate_violations(None, problem.constraints, expected_g, x),
                dtype=float,
            )
            np.testing.assert_allclose(f, expected_f, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(g, expected_g, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(cv, expected_cv, rtol=1e-12, atol=1e-12)
        assert not np.allclose(
            engine_f,
            -problem.direction
            * np.asarray(observation.population.get_array("f"), dtype=float),
        ) or np.all(
            np.asarray(observation.population.get_array("cv"), dtype=float) == 0.0
        )


def test_pymoo_refuses_constraint_rule_or_parameter_change_at_commit() -> None:
    problem = _threshold_constrained_problem()
    component = _pymoo(problem, PymooGA(pop_size=4))
    root = DrivenOptimizer(
        strategy=Direct(n_offspring=4, algorithm=component),
        initializer=DrivenRandom(4, 4),
        termination=max_gen(4),
    )
    with closing(
        _runtime_configured(root, problem, Serial(), seed=7, on_rejection="stop")
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        rule = run.optimization.root.comparator.constraint_rule
        rule_position = run.tree.position_of(rule)
        version = run.configuration_version
        published = run.optimization.published
        run.request(SetParameter(rule_position, "eps_cv", 0.25))
        with pytest.raises(ReplacementRejectedError) as raised:
            run.step()
        assert raised.value.diagnostics[0].code == "pymoo_constraint_rule_locked"
        assert run.configuration_version == version
        assert run.optimization.published is published
        run.request(ReplaceComponent(rule_position, Penalty(5.0)))
        with pytest.raises(ReplacementRejectedError) as raised:
            run.step()
        assert raised.value.diagnostics[0].code == "pymoo_constraint_rule_locked"
        assert run.configuration_version == version
        assert rule.eps_cv == pytest.approx(0.0)


@runtime_parameters("scale")
class _ScaledSum(ViolationAggregator):
    def __init__(self, scale: float) -> None:
        self.scale = scale

    def aggregate(self, violations, x, g):
        del x, g
        return self.scale * violations.sum(axis=1)


@pytest.mark.parametrize(
    ("change", "code", "message"),
    [
        (
            SetParameter("violation_aggregator", "scale", 2.0),
            "external_engine_ranking_fixed",
            "violation aggregation",
        ),
        (
            ReplaceComponent("violation_aggregator", _ScaledSum(3.0)),
            "external_engine_ranking_fixed",
            "violation aggregation",
        ),
        (
            ReplaceComponent(
                "comparator",
                SingleObjective(constraint_rule=StochasticRanking()),
            ),
            "pymoo_constraint_rule_locked",
            "not comparator.constraint_rule.StochasticRanking",
        ),
        (
            ReplaceComponent(
                "comparator",
                SingleObjective(constraint_rule=Penalty(5.0)),
            ),
            "pymoo_constraint_rule_locked",
            "cannot change the constraint rule",
        ),
    ],
)
def test_pymoo_run_keeps_its_ranking_when_a_change_is_requested(
    change, code, message
) -> None:
    problem = _threshold_constrained_problem()
    aggregator = _ScaledSum(1.0)
    root = DrivenOptimizer(
        strategy=Direct(n_offspring=4, algorithm=_pymoo(problem, PymooGA(pop_size=4))),
        initializer=DrivenRandom(4, 4),
        termination=max_gen(4),
        violation_aggregator=aggregator,
    )
    with closing(
        _runtime_configured(root, problem, Serial(), seed=7, on_rejection="stop")
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        published = run.optimization.published
        run.request(change)
        with pytest.raises(ReplacementRejectedError, match=message) as raised:
            run.step()
        assert raised.value.diagnostics[0].code == code
        assert run.optimization.published is published
        assert run.optimization.root.violation_aggregator.scale == pytest.approx(1.0)


def test_pymoo_run_accepts_an_equal_aggregator() -> None:
    problem = _threshold_constrained_problem()
    root = DrivenOptimizer(
        strategy=Direct(n_offspring=4, algorithm=_pymoo(problem, PymooGA(pop_size=4))),
        initializer=DrivenRandom(4, 4),
        termination=max_gen(4),
        violation_aggregator=_ScaledSum(1.0),
    )
    with closing(_runtime_configured(root, problem, Serial(), seed=7)) as run:
        assert run.step() is StepStatus.ADVANCED
        run.request(ReplaceComponent("violation_aggregator", _ScaledSum(1.0)))
        assert run.step() is StepStatus.ADVANCED


def test_pymoo_allows_unchanged_rule_and_unrelated_island_changes() -> None:
    from saealib import Islands
    from saealib.comparator import SingleObjective
    from saealib.comparator.constraint_rule import FeasibilityFirst

    problem = _threshold_constrained_problem()
    component = _pymoo(problem, PymooGA(pop_size=4))
    root = DrivenOptimizer(
        strategy=Direct(n_offspring=4, algorithm=component),
        initializer=DrivenRandom(4, 4),
        termination=max_gen(6),
    )
    with closing(_runtime_configured(root, problem, Serial(), seed=7)) as run:
        assert run.step() is StepStatus.ADVANCED
        comparator = run.optimization.root.comparator
        comparator_position = run.tree.position_of(comparator)
        run.request(
            ReplaceComponent(
                comparator_position,
                SingleObjective(
                    eps_obj=1e-9,
                    constraint_rule=FeasibilityFirst(),
                ),
            )
        )
        assert run.step() is StepStatus.ADVANCED
        rule_position = run.tree.position_of(
            run.optimization.root.comparator.constraint_rule
        )
        run.request(SetParameter(rule_position, "eps_cv", 0.0))
        run.step()

    from saealib.algorithm import GA
    from saealib.crossover import BLXAlpha
    from saealib.mutation import Uniform
    from saealib.parent_selection import Sequential
    from saealib.survivor_selection import Truncation

    def island(algorithm=None):
        if algorithm is None:
            algorithm = GA(
                BLXAlpha(prob=0.7, alpha=0.4),
                Uniform(prob=0.3),
                Sequential(),
                Truncation(),
            )
        return DrivenOptimizer(
            strategy=Direct(n_offspring=4, algorithm=algorithm),
            initializer=DrivenRandom(4, 4),
            termination=max_gen(2),
        )

    islands_root = Islands(
        [island(_pymoo(problem, PymooGA(pop_size=4))), island()],
        problem=problem,
        migration_interval=0,
    )
    with closing(_runtime_configured(islands_root, problem, Serial(), seed=7)) as run:
        assert run.step() is StepStatus.ADVANCED
        run.request(
            ReplaceComponent("islands[1].comparator.constraint_rule", Penalty(5.0))
        )
        run.request(
            ReplaceComponent(
                "islands[1].violation_aggregator",
                lambda violations, x, g: 2.0 * np.sum(violations, axis=1),
            )
        )
        run.step()


def test_pymoo_refuses_a_constraint_rule_subclass() -> None:
    from saealib.comparator.constraint_rule import FeasibilityFirst

    class Derived(FeasibilityFirst):
        pass

    problem = _threshold_constrained_problem()
    component = _pymoo(problem, PymooGA(pop_size=4))
    root = DrivenOptimizer(
        problem,
        strategy=Direct(n_offspring=4, algorithm=component),
        initializer=DrivenRandom(4, 4),
        termination=max_gen(2),
        comparator=SingleObjective(constraint_rule=Derived()),
    )
    _, diagnostics = preparation_diagnostics(root, problem)
    assert [
        item
        for item in diagnostics
        if item.code == "pymoo_unsupported_constraint_rule"
        and "Derived" in item.message
    ]


def test_pymoo_full_and_partial_tell_receive_repaired_variables(
    checked_runtime,
) -> None:
    from _support.problems import sphere_problem_bounded_by_five

    from saealib import max_gen
    from saealib.acquisition import MeanPrediction
    from saealib.initializer import Random
    from saealib.repair import Repair
    from saealib.strategy import PreSelection
    from saealib.surrogate import RBF
    from saealib.surrogate.manager import Global
    from saealib.surrogate.rbf_kernel import Gaussian
    from saealib.surrogate.training_set import ArchiveObjective

    class RecordingEngine(PymooGA):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.told_x = []

        def tell(self, infills=None, **kwargs):
            if infills is not None:
                self.told_x.append(np.asarray(infills.get("X"), dtype=float).copy())
            return super().tell(infills=infills, **kwargs)

    inputs: list[np.ndarray] = []

    class HalfRepair(Repair):
        def repair(self, x, *, constraints, lb, ub):
            del constraints, lb, ub
            values = np.asarray(x, dtype=float)
            inputs.append(values.copy())
            return 0.5 * values

    problem = sphere_problem_bounded_by_five()
    full = DrivenOptimizer(
        problem,
        strategy=Direct(
            n_offspring=4,
            algorithm=_sl_algorithm.Pymoo(RecordingEngine(pop_size=4)),
        ),
        initializer=Random(4, 4),
        termination=max_gen(2),
        repair=HalfRepair(),
    )
    with checked_runtime(full, seed=43) as runtime:
        runtime.step()
        inputs.clear()
        runtime.step()
        component = runtime.optimizer.strategy.algorithm
        engine = component._working_engine
        assert engine.told_x
        assert engine.told_x[-1].shape == (4, 2)
        for row in engine.told_x[-1]:
            assert any(np.array_equal(2.0 * row, source) for source in inputs)

    partial = DrivenOptimizer(
        problem,
        strategy=PreSelection(
            4,
            2,
            algorithm=_sl_algorithm.Pymoo(
                RecordingEngine(pop_size=4), allow_partial_tell=True
            ),
            surrogate_manager=Global(RBF(Gaussian()), ArchiveObjective()),
            acquisition=MeanPrediction(),
        ),
        initializer=Random(4, 4),
        termination=max_gen(2),
        repair=HalfRepair(),
    )
    with checked_runtime(partial, seed=45) as runtime:
        runtime.step()
        inputs.clear()
        runtime.step()
        component = runtime.optimizer.strategy.algorithm
        engine = component._working_engine
        assert engine.told_x
        assert engine.told_x[-1].shape == (2, 2)
        for row in engine.told_x[-1]:
            assert any(np.array_equal(2.0 * row, source) for source in inputs)
