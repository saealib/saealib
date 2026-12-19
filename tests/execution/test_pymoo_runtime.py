"""The pymoo algorithm adapter on the driven runtime."""

from __future__ import annotations

import copy
import random
from typing import Any

import numpy as np
import pytest
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.soo.nonconvex.ga import GA as PymooGA  # noqa: N811
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from test_direct_runtime import FixedRows, ReversedDelivery, SplitPlanner
from test_driver import ScriptedEvaluator
from test_generation_based_runtime import _gb
from test_genome_ga_pso_runtime import _ClampHandler
from test_individual_based_runtime import (
    _SURROGATE,
    _TRUE,
    _X,
    _drive,
    _fixed,
    _ga,
    _ids,
    _manager,
    _PartialEvaluator,
    _permutation_problem,
    _problem,
    _runtime,
    _same,
    _sources,
)
from test_steady_state_runtime import _settle

from saealib import (
    GA,
    DirectStrategy,
    PreSelectionStrategy,
    RandomInitializer,
    SequentialSelection,
    SerialEvaluator,
    SteadyStateStrategy,
    Termination,
    TruncationSelection,
    max_gen,
)
from saealib.acquisition import MeanPrediction
from saealib.algorithms.pymoo_algorithm import PymooAlgorithm, _PymooComponent
from saealib.component.position import Position
from saealib.component.roles import roles_of
from saealib.diagnostics import Severity
from saealib.exceptions import (
    ConfigurationError,
    ReplacementRejectedError,
    ValidationError,
)
from saealib.execution.commit import (
    ReplaceComponent,
    SetParameter,
    _AppendEvaluatedRows,
    _AppendUnevaluatedRows,
)
from saealib.execution.component_streams import _standalone
from saealib.execution.driving import (
    Optimizer as DrivenOptimizer,
)
from saealib.execution.driving import Progress, ProposalResults, StepStatus
from saealib.execution.initializer import RandomInitializer as DrivenRandom
from saealib.execution.preparation import preparation_diagnostics, validate_preparation
from saealib.execution.random_streams import _derive_stream
from saealib.operators import PymooCrossover, PymooMutation
from saealib.optimizer import Optimizer as PublicOptimizer
from saealib.policies.feedback import MixedFeedback
from saealib.population import Population, PopulationAttribute
from saealib.population.genome import DenseVectorBatch
from saealib.problem import Problem, ProblemView
from saealib.problem.constraint import (
    EqualityConstraint,
    InequalityConstraint,
    sum_violation,
)
from saealib.strategies.direct import _direct_component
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


def _multiobjective_problem() -> Problem:
    return Problem(
        func=_zdt1,
        dim=4,
        n_obj=2,
        direction=np.array([-1.0, -1.0]),
        lb=[0.0] * 4,
        ub=[1.0] * 4,
    )


class _FixedSeedGA(PymooGA):
    def setup(self, problem, **kwargs):
        kwargs["seed"] = 777
        return super().setup(problem, **kwargs)


class _RecordingPymooGA(PymooGA):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.setup_seeds: list[int | None] = []

    def setup(self, problem, **kwargs):
        self.setup_seeds.append(kwargs.get("seed"))
        return super().setup(problem, **kwargs)


def _pymoo(
    problem: Problem,
    engine: Any = None,
    *,
    allow_partial_tell: bool = False,
) -> _PymooComponent:
    engine = PymooGA(pop_size=4) if engine is None else engine
    return PymooAlgorithm(engine, allow_partial_tell=allow_partial_tell)._for_driver()


def _ps(
    problem: Problem,
    algorithm: Any,
    *,
    n_candidates: int = 4,
    n_select: int = 2,
    manager: Any = None,
    feedback_builder: Any = None,
) -> Any:
    return PreSelectionStrategy(n_candidates, n_select)._for_driver(
        algorithm=algorithm,
        surrogate_manager=_manager() if manager is None else manager,
        acquisition=MeanPrediction(),
        feedback_builder=feedback_builder,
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
    ids = _ids(population)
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


class _RefillablePymooComponent(_PymooComponent):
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
    problem = _problem()
    engine = PymooGA(pop_size=4)
    public = PymooAlgorithm(engine, allow_partial_tell=True)
    component = public._for_driver()
    assert isinstance(component, _PymooComponent)
    assert component.pymoo_algorithm is engine
    assert component._working_engine is None
    assert component.allow_partial_tell is True
    assert not hasattr(component, "bounds")
    assert {role.name for role in roles_of(type(component))} == {
        "algorithm",
        "column_declaration",
    }
    assert not hasattr(component, "contract")
    attrs = component.get_required_attrs(problem)
    assert [(attr.name, attr.dtype, attr.shape, attr.default) for attr in attrs] == [
        ("pymoo_idx", np.int64, (), -1)
    ]
    assert roles_of(PymooAlgorithm) == ()
    with pytest.raises(ConfigurationError, match="does not carry that role"):
        _direct_component(n_offspring=4, algorithm=public)

    class Derived(PymooAlgorithm):
        pass

    with pytest.raises(ConfigurationError, match="_for_driver"):
        Derived(PymooGA(pop_size=4))._for_driver()
    evaluator = ScriptedEvaluator()
    with (
        pytest.raises(ConfigurationError, match="BoundsService"),
        _runtime(
            _permutation_problem(),
            _direct_component(
                n_offspring=4,
                algorithm=PymooAlgorithm(PymooGA(pop_size=4))._for_driver(),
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
    problem = _problem()
    engine = PymooGA(pop_size=4)
    component = _pymoo(problem, engine)
    with _runtime(
        problem,
        _direct_component(n_offspring=4, algorithm=component),
        initializer=DrivenRandom(4, 4),
        termination=max_gen(3),
        seed=17,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        assert run.optimization.finish_reason == "termination"
        obs = run.optimization.observation
        assert (obs.gen, obs.fe, obs.decision_count) == (3, 16, 3)
        assert len(obs.population) == 4
        assert len(obs.archive) == 16
        _assert_mirrored(obs.population, component)
        _assert_rows(problem, obs.population)
        _assert_rows(problem, obs.archive)
        assert all(source == _TRUE for source in _sources(obs.population))
        assert all(source == _TRUE for source in _sources(obs.archive))
        assert all(source == _TRUE for source in _sources(obs.pareto_archive))


def test_refill_refuses_pymoo_algorithm_at_construction_and_replacement() -> None:
    problem = _problem()
    with pytest.raises(ConfigurationError, match="single pending ask"):
        SteadyStateStrategy()._for_driver(algorithm=_pymoo(problem))
    first = _ga(problem)
    strategy = SteadyStateStrategy()._for_driver(algorithm=first)
    evaluator = ScriptedEvaluator()
    with _runtime(
        problem,
        strategy,
        evaluator,
        initializer=DrivenRandom(4, 4),
        termination=max_gen(3),
        seed=7,
    ) as run:
        assert _settle(run) is StepStatus.ADVANCED
        replacement = _pymoo(problem)
        charged = run.ledger.charged
        submitted = len(evaluator.submitted)
        run.request(ReplaceComponent(run.tree.position_of(first), replacement))
        with pytest.warns(RuntimeWarning, match="refused a change"):
            assert _settle(run) is StepStatus.ADVANCED
        assert run.optimization.root.strategy.algorithm is first
        assert run.optimization.root.strategy.algorithm is not replacement
        assert (run.ledger.charged, len(evaluator.submitted)) == (
            charged + 1,
            submitted + 1,
        )


def test_generation_based_pymoo_run_completes() -> None:
    problem = _problem()
    engine = PymooGA(pop_size=4)
    strategy = _pymoo(problem, engine)
    with _runtime(
        problem,
        _gb(problem, gen_ctrl=2, algorithm=strategy),
        initializer=DrivenRandom(4, 4),
        termination=max_gen(2),
        seed=23,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        observation = run.optimization.observation
        assert (observation.gen, run.optimization.decision_count) == (3, 1)
        assert len(observation.population) == 4
        _assert_mirrored(observation.population, strategy)
        assert set(_sources(observation.population)) <= {_TRUE, _SURROGATE}
        _assert_rows(problem, observation.archive)
        assert all(source == _TRUE for source in _sources(observation.archive))


def test_builtin_pymoo_nsga2_multiobjective_run_completes() -> None:
    problem = _multiobjective_problem()
    engine = NSGA2(pop_size=4)
    component = _pymoo(problem, engine)
    with _runtime(
        problem,
        _direct_component(n_offspring=4, algorithm=component),
        initializer=DrivenRandom(4, 4),
        termination=max_gen(2),
        seed=13,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        assert (obs.gen, obs.fe, obs.decision_count) == (2, 12, 2)
        assert len(obs.archive) == 12 and len(obs.pareto_archive) > 0
        _assert_mirrored(obs.population, component)
        _assert_rows(problem, obs.population)
        _assert_rows(problem, obs.archive)
        _assert_rows(problem, obs.pareto_archive)
        assert all(source == _TRUE for source in _sources(obs.population))
        assert all(source == _TRUE for source in _sources(obs.archive))


def test_builtin_pymoo_constrained_run_round_trips_g_and_cv() -> None:
    problem = _constrained_problem()
    engine = PymooGA(pop_size=4)
    component = _pymoo(problem, engine)
    with _runtime(
        problem,
        _direct_component(n_offspring=4, algorithm=component),
        initializer=DrivenRandom(4, 4),
        termination=max_gen(1),
        seed=19,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        assert (obs.gen, obs.fe, obs.decision_count) == (1, 8, 1)
        _assert_mirrored(obs.population, component)
        for collection in (obs.population, obs.archive):
            x = np.asarray(collection.get_array("x"), dtype=float)
            g = np.asarray(collection.get_array("g"), dtype=float)
            cv = np.asarray(collection.get_array("cv"), dtype=float)
            expected_g = np.asarray(
                [problem.evaluate_constraints(row)[0] for row in x], dtype=float
            )
            expected_cv = np.asarray(
                [
                    sum_violation(problem.constraints, row, row_g)
                    for row, row_g in zip(x, expected_g, strict=True)
                ],
                dtype=float,
            )
            np.testing.assert_allclose(g, expected_g, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(cv, expected_cv, rtol=1e-12, atol=1e-12)


def test_direct_uses_engine_count_and_refuses_initial_size_mismatch_at_first_ask() -> (
    None
):
    problem = _problem()
    engine = PymooGA(pop_size=4)
    component = _pymoo(problem, engine)
    evaluator = ScriptedEvaluator()
    with _runtime(
        problem,
        _direct_component(n_offspring=2, algorithm=component),
        evaluator,
        initializer=DrivenRandom(4, 4),
        termination=max_gen(2),
        seed=7,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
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
    with _runtime(
        problem,
        _direct_component(n_offspring=4, algorithm=mismatch),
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
    problem = _problem()
    engine = PymooGA(pop_size=4)
    component = _pymoo(problem, engine)
    population = _initial_population(problem, _X[:4])
    with _standalone(component, problem, seed=5):
        with pytest.raises(ConfigurationError, match="called before ask"):
            component.tell(population, population, None, comparator=None)
        candidates = component.ask(population, None, n_offspring=4, comparator=None)
        evaluated = candidates.extract(np.arange(len(candidates)))
        evaluated.update_array(
            "f", np.asarray([problem.func(row) for row in evaluated.x], dtype=float)
        )
        bad = evaluated.extract(np.arange(len(evaluated)))
        bad.update_array("pymoo_idx", np.array([0, 1, 2, 9], dtype=np.int64))
        with pytest.raises(ConfigurationError, match="outside the infill"):
            component.tell(population, bad, None, comparator=None)
        duplicate = evaluated.extract(np.arange(len(evaluated)))
        duplicate.update_array("pymoo_idx", np.array([0, 1, 1, 2], dtype=np.int64))
        with pytest.raises(ConfigurationError, match="duplicate positions"):
            component.tell(population, duplicate, None, comparator=None)


def test_driven_full_tell_scatters_reordered_offspring_and_ids() -> None:
    problem = _problem()
    engine = PymooGA(pop_size=4)
    component = _pymoo(problem, engine)
    population = _initial_population(problem, _X[:4])
    with _standalone(component, problem, seed=5):
        candidates = component.ask(population, None, n_offspring=4, comparator=None)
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
        component.tell(population, reordered, None, comparator=None)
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


def test_driven_ask_repairs_candidates_with_handler_and_problem() -> None:
    handler = _ClampHandler()
    problem = Problem(
        func=lambda x: np.asarray([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[IntegerVariable(-3, 3), ContinuousVariable(-2.0, 2.0)],
        handler=handler,
    )
    component = _pymoo(problem)
    population = _initial_population(
        problem, np.asarray([[-1.0, 0.0], [1.0, -0.5], [2.0, 0.5], [-2.0, 1.0]])
    )
    with _standalone(component, problem, seed=5):
        candidates = component.ask(population, None, n_offspring=4, comparator=None)
    x = np.asarray(candidates.get_array("x"), dtype=float)
    assert handler.repairs == 4
    assert (x <= 0.5).all()
    np.testing.assert_array_equal(x[:, 0], np.round(x[:, 0]))
    assert np.all(x >= problem.lb) and np.all(x <= problem.ub)


def test_partial_tell_is_refused_by_default_and_allowed_when_opted_in() -> None:
    problem = _problem()
    evaluator = ScriptedEvaluator()
    refused_engine = PymooGA(pop_size=4)
    with _runtime(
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
    manager = _manager(recording=True)
    with _runtime(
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
        assert _drive(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        assert (obs.gen, obs.fe, obs.decision_count) == (1, 6, 1)
        initial_ids = evaluator.submitted[0].candidate_ids.tolist()
        selected_ids = evaluator.submitted[1].candidate_ids.tolist()
        assert len(selected_ids) == 2
        assert selected_ids != sorted(selected_ids)
        assert set(_ids(obs.population)) <= set(initial_ids) | set(selected_ids)
        _assert_mirrored(obs.population, allowed_component)
        assert all(source == _TRUE for source in _sources(obs.population))
        assert len(obs.archive) == 6
        assert all(source == _TRUE for source in _sources(obs.archive))
        assert manager.ends == [(1, 6)]
        _assert_rows(problem, obs.population)

    engine = PymooGA(pop_size=4)
    component = _pymoo(problem, engine)
    with _runtime(
        problem,
        _ps(problem, component, n_candidates=4, n_select=4),
        initializer=DrivenRandom(4, 4),
        termination=max_gen(1),
        seed=11,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        assert (obs.gen, obs.fe, obs.decision_count) == (1, 8, 1)
        _assert_mirrored(obs.population, component)


def test_mixed_feedback_carries_pymoo_survivor_objective_sources() -> None:
    problem = _problem()
    engine = _FixedSeedGA(pop_size=4)
    component = _pymoo(problem, engine)
    with _runtime(
        problem,
        _ps(
            problem,
            component,
            n_candidates=4,
            n_select=2,
            feedback_builder=MixedFeedback(),
        ),
        initializer=DrivenRandom(4, 4),
        termination=max_gen(1),
        seed=11,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        sources = _sources(obs.population)
        assert _TRUE in sources and _SURROGATE in sources
        assert all(source == _TRUE for source in _sources(obs.archive))
        assert len(obs.archive) == 6
        _assert_mirrored(obs.population, component)


def test_hard_budget_is_refused_or_partial_told_before_overspending() -> None:
    problem = _problem()
    evaluator = ScriptedEvaluator()
    with _runtime(
        problem,
        _direct_component(n_offspring=4, algorithm=_pymoo(problem)),
        evaluator,
        initializer=DrivenRandom(4, 4),
        termination=max_gen(2),
        seed=5,
        hard_max_fe=5,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        with pytest.raises(
            ValidationError, match="plan evaluates 4 rows and the trial may evaluate 1"
        ):
            run.step()
        assert (run.ledger.charged, len(evaluator.submitted)) == (4, 1)

    engine = PymooGA(pop_size=4)
    component = _pymoo(problem, engine, allow_partial_tell=True)
    evaluator = ScriptedEvaluator()
    with _runtime(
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
        assert _drive(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        assert obs.finish_reason == "hard_max_fe"
        assert (obs.fe, obs.decision_count) == (5, 1)
        assert [len(request.candidate_ids) for request in evaluator.submitted] == [
            4,
            1,
        ]
        _assert_mirrored(obs.population, component)

    evaluator = ScriptedEvaluator()
    with _runtime(
        problem,
        _ps(problem, _pymoo(problem), n_candidates=4, n_select=2),
        evaluator,
        initializer=DrivenRandom(4, 4),
        termination=max_gen(2),
        seed=11,
        hard_max_fe=5,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        with pytest.raises(ConfigurationError, match="received 1 of 4"):
            run.step()
        assert (run.ledger.charged, len(evaluator.submitted)) == (5, 2)


def test_driven_pymoo_matches_public_optimizer_on_fixed_inputs(monkeypatch) -> None:
    problem = _problem()
    _fixed(monkeypatch)
    public_evaluator = ScriptedEvaluator()
    public = (
        PublicOptimizer(problem, seed=11)
        .set_initializer(RandomInitializer(4, 4, seed=11))
        .set_algorithm(PymooAlgorithm(_FixedSeedGA(pop_size=4)))
        .set_strategy(DirectStrategy())
        .set_evaluator(public_evaluator)
        .set_termination(Termination(max_gen(2)))
    )
    public_state = public.run()
    evaluator = ScriptedEvaluator()
    with _runtime(
        problem,
        _direct_component(
            n_offspring=4,
            algorithm=_pymoo(problem, _FixedSeedGA(pop_size=4)),
        ),
        evaluator,
        initializer=FixedRows(_X[:4].tolist()),
        termination=max_gen(2),
        seed=11,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        assert (obs.gen, obs.fe, obs.decision_count) == (
            public_state.gen,
            public_state.fe,
            public_state.decision_count,
        )
        assert [
            request.candidate_ids.tolist() for request in evaluator.submitted[1:]
        ] == [request.candidate_ids.tolist() for request in public_evaluator.submitted]
        _same(
            obs.population,
            public_state.population,
            ("x", "f", "g", "cv", "id"),
        )
        for name in ("archive", "pareto_archive"):
            _same(
                getattr(obs, name),
                getattr(public_state, name),
                ("x", "f", "g", "cv", "id"),
            )


def test_engine_seed_is_drawn_once_into_the_working_engine() -> None:
    problem = _problem()
    engine = _RecordingPymooGA(pop_size=4)
    component = _pymoo(problem, engine)
    population = _initial_population(problem, _X[:4])
    with _standalone(component, problem, seed=5):
        probe = copy.deepcopy(component.rng)
        expected = int(probe.integers(0, 2**31 - 1))
        expected_next = int(probe.integers(0, 2**31 - 1))
        first = component.ask(population, None, n_offspring=4, comparator=None)
        second = component.ask(population, None, n_offspring=4, comparator=None)
        assert len(first) == 4 and len(second) == 4
        assert component._working_engine.setup_seeds == [expected]
        assert engine.setup_seeds == []
        assert int(component.rng.integers(0, 2**31 - 1)) == expected_next


def test_columns_follow_pymoo_replacement_and_reinsertion_rebuilds_engine() -> None:
    problem = _problem()
    strategy = _direct_component(n_offspring=4, algorithm=_ga(problem))
    with _runtime(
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
        _assert_mirrored(run.optimization.observation.population, pymoo)
        assert engine.setup_seeds == []
        run.request(ReplaceComponent(position, _ga(problem)))
        assert run.step() is StepStatus.ADVANCED
        assert "pymoo_idx" not in run.optimization.published.population.schema
        assert "pymoo_idx" not in run.optimization.published.archive.schema
        run.request(ReplaceComponent(position, pymoo))
        assert run.step() is StepStatus.ADVANCED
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
    problem = _problem()
    strategy = _direct_component(n_offspring=4, algorithm=_ga(problem))
    with _runtime(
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
    problem = _problem()
    manager = _manager(recording=True)
    component = _pymoo(problem)
    strategy = _ps(problem, component, manager=manager, n_candidates=4, n_select=2)
    results = ProposalResults(
        candidates=None,
        predictions=None,
        plan_state=None,
        evaluated=None,
        arrived=None,
        final=False,
    )
    progress = Progress(step=1, fe=4, decision_count=0, gen=0)
    strategy.apply_results(results, None, None, progress=progress, comparator=object())
    assert manager.ends == []
    assert component._working_engine is None
    assert component.pymoo_algorithm.pop is None


def test_pymoo_partial_tell_matches_across_sync_reversed_and_partial_arrivals() -> None:
    observations = []
    for mode in ("sync", "reversed", "partial"):
        problem = _problem()
        engine = PymooGA(pop_size=4)
        evaluator = {
            "sync": SerialEvaluator(),
            "reversed": ReversedDelivery(),
            "partial": _PartialEvaluator(),
        }[mode]
        with _runtime(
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
                assert run.step() is StepStatus.ADVANCED
                evaluator.reverse = True
                assert _drive(run)[-1] is StepStatus.FINISHED
                assert evaluator.delivered == [1, 2, 4, 3]
            else:
                assert _drive(run)[-1] is StepStatus.FINISHED
            obs = run.optimization.observation
            assert (obs.fe, obs.decision_count) == (6, 1)
            observations.append(obs)
    for other in observations[1:]:
        for name in ("population", "archive", "pareto_archive"):
            _same(
                getattr(observations[0], name),
                getattr(other, name),
                ("x", "f", "g", "cv", "objective_source", "id", "pymoo_idx"),
            )


def test_pymoo_operators_run_in_driven_ga_and_crossover_prob_is_settable() -> None:
    problem = _problem()
    crossover = PymooCrossover(SBX(eta=15))
    mutation = PymooMutation(PM(eta=20))
    algorithm = GA(
        crossover=crossover,
        mutation=mutation,
        parent_selection=SequentialSelection(),
        survivor_selection=TruncationSelection(),
    )._for_driver()
    strategy = _direct_component(n_offspring=4, algorithm=algorithm)
    with _runtime(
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
        with pytest.raises(ConfigurationError) as refused:
            run.request(SetParameter(run.tree.position_of(mutation), "prob", 0.5))
        assert refused.value.code == "parameter_not_settable"
        assert _drive(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        assert (obs.gen, obs.fe) == (2, 12)
        _assert_rows(problem, obs.population)


def test_failed_trial_after_tell_and_retry_match_a_clean_run() -> None:
    def run(failing: bool) -> Any:
        problem = _problem()
        engine = _FailTellGA(pop_size=4)
        component = _pymoo(problem, engine)
        _FAIL_TELL["remaining"] = 0
        try:
            with _runtime(
                problem,
                _direct_component(n_offspring=4, algorithm=component),
                initializer=FixedRows(_X[:4].tolist()),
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
                assert _drive(runtime)[-1] is StepStatus.FINISHED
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
    _same(
        clean_population,
        retried_population,
        ("x", "f", "g", "cv", "id"),
    )
    _same(
        clean_archive,
        retried_archive,
        ("x", "f", "g", "cv", "id"),
    )


def _drive_pymoo_tell_in_later_trial(
    failing: bool,
) -> tuple[tuple[int, int, int, int], dict[str, np.ndarray]]:
    problem = _problem()
    public = PymooAlgorithm(_StoringFailTellGA(pop_size=4))._for_driver()
    component = _RefillablePymooComponent(
        pymoo_algorithm=public.pymoo_algorithm,
        allow_partial_tell=public.allow_partial_tell,
    )
    _FAIL_TELL["remaining"] = 0
    try:
        with _runtime(
            problem,
            SteadyStateStrategy()._for_driver(
                algorithm=component, evaluation_planner=SplitPlanner()
            ),
            ScriptedEvaluator(),
            initializer=FixedRows(_X[:4].tolist()),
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
            assert _drive(run)[-1] is StepStatus.FINISHED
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
    problem = _problem()
    engine = _RecordingPymooGA(pop_size=4)
    component = _pymoo(problem, engine)
    with _runtime(
        problem,
        _direct_component(n_offspring=4, algorithm=component),
        initializer=FixedRows(_X[:4].tolist()),
        termination=max_gen(2),
        seed=5,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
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
    problem = _problem()
    engine = _RecordingPymooGA(pop_size=4)
    component = _pymoo(problem, engine)
    component._restore_construction_state()
    assert component._working_engine is None
    assert component._initialized is False
    assert component._infills is None
    assert component._ieq_idx.tolist() == []
    assert component._eq_idx.tolist() == []
    assert component.pymoo_algorithm is engine
    assert engine.setup_seeds == []
    assert engine.pop is None


def test_noncopyable_engine_is_refused_at_construction_with_position() -> None:
    problem = _problem()
    component = _pymoo(problem, _NonCopyableGA(pop_size=4))
    evaluator = ScriptedEvaluator()
    with (
        pytest.raises(ConfigurationError) as raised,
        _runtime(
            problem,
            _direct_component(n_offspring=4, algorithm=component),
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
    problem = _problem()
    component = _pymoo(problem, _NonCopyableGA(pop_size=4))
    root = DrivenOptimizer(
        strategy=_direct_component(n_offspring=4, algorithm=component),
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
    problem = _problem()
    strategy = _direct_component(n_offspring=4, algorithm=_ga(problem))
    replacement = _pymoo(problem, _NonCopyableGA(pop_size=4))
    with _runtime(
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
            "pristine_copy_unavailable"
        ]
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
    problem = _problem()
    engine = _RecordingPymooGA(pop_size=6)
    component = _pymoo(problem, engine)
    population = _initial_population(problem, _X[:4])
    with _standalone(component, problem, seed=5):
        before = copy.deepcopy(component.rng.bit_generator.state)
        with pytest.raises(ConfigurationError) as raised:
            component.ask(population, None, n_offspring=4, comparator=None)
        assert raised.value.code == "pymoo_pop_size_mismatch"
        assert component.rng.bit_generator.state == before
    assert component._working_engine is None
    assert component._initialized is False
    assert engine.setup_seeds == []
    assert engine.pop is None


def test_unverified_population_size_is_reported_by_preparation_at_engine_position() -> (
    None
):
    problem = _problem()
    component = _pymoo(problem, _UnverifiableEngine())
    root = DrivenOptimizer(
        strategy=_direct_component(n_offspring=4, algorithm=component),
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

    problem = _problem()
    component = _pymoo(problem, _SimulatedSizeEngine(4))
    view = ProblemView(problem)
    assert component.check_problem(view, 4) == ()
    mismatch = component.check_problem(view, 5)
    assert [item.code for item in mismatch] == ["pymoo_pop_size_mismatch"]
    root = DrivenOptimizer(
        strategy=_direct_component(n_offspring=4, algorithm=component),
        initializer=DrivenRandom(4, 4),
        termination=max_gen(2),
    )
    _, diagnostics = preparation_diagnostics(root, problem)
    assert all(item.code != "pymoo_pop_size_unverified" for item in diagnostics)

    strategy = _direct_component(n_offspring=4, algorithm=_ga(problem))
    with _runtime(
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
    problem = _problem()
    component = _pymoo(problem, _SimulatedSizeEngine(2))
    with _runtime(
        problem,
        _direct_component(n_offspring=4, algorithm=component),
        initializer=FixedRows(_X[:4].tolist()),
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
    problem = _problem()
    component = _pymoo(problem, _SimulatedSizeEngine(4))
    root = DrivenOptimizer(
        strategy=_direct_component(n_offspring=4, algorithm=component),
        initializer=DrivenRandom(4, 4),
        termination=max_gen(2),
    )
    np.random.seed(123)  # noqa: NPY002
    random.seed(123)
    np_before = np.random.get_state()  # noqa: NPY002
    py_before = random.getstate()
    _, diagnostics = preparation_diagnostics(root, problem)
    np_after = np.random.get_state()  # noqa: NPY002
    assert np_after[0] == np_before[0]
    np.testing.assert_array_equal(np_after[1], np_before[1])
    assert tuple(np_after[2:]) == tuple(np_before[2:])
    assert random.getstate() == py_before
    assert all(item.code != "pymoo_pop_size_unverified" for item in diagnostics)


def test_pymoo_population_rows_are_refused_at_acceptance() -> None:
    problem = _problem()
    component = _pymoo(problem)
    with _runtime(
        problem,
        _direct_component(n_offspring=4, algorithm=component),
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
    problem = _problem()
    initial = _direct_component(n_offspring=4, algorithm=_pymoo(problem))
    evaluator = ScriptedEvaluator()
    with (
        pytest.raises(ConfigurationError) as raised,
        _runtime(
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

    strategy = _direct_component(n_offspring=4, algorithm=_ga(problem))
    replacement = _pymoo(problem)
    with _runtime(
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
