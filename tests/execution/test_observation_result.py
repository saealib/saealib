"""Results built from a driven observation."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from _support.state_checks import observation_state
from _support.warnings import allows_skipped_evaluation

from saealib import (
    EqualityConstraint,
    LHSInitializer,
    MutationUniform,
    Optimizer,
    Problem,
    ReplaceComponent,
    SerialEvaluator,
    max_gen,
)
from saealib.callback import InitialEvaluationStartEvent
from saealib.comparator import (
    ParetoComparator,
    WeightedSumComparator,
)
from saealib.comparator.constraint_rule import FeasibilityFirst
from saealib.component.position import Position
from saealib.execution.history import History
from saealib.execution.observation import OptimizationState, _ReadOnlyCollection
from saealib.population import Archive, PopulationAttribute
from saealib.problem.constraint import _feasible_rows
from saealib.result import Result, _result_from_observation

_DIM = 2


def _raw_violation_sum(constraints, x, g) -> float:
    """Aggregate the raw constraint magnitudes without a tolerance."""
    return float(np.sum(np.abs(np.asarray(g, dtype=float))))


def _problem(
    n_obj: int = 1,
    constraints: list | None = None,
) -> Problem:
    return Problem(
        func=lambda x: np.sum(np.asarray(x, dtype=float) ** 2) * np.ones(n_obj),
        dim=_DIM,
        n_obj=n_obj,
        direction=np.full(n_obj, -1.0),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
        constraints=[] if constraints is None else list(constraints),
    )


def _archive(problem: Problem, rows: dict[str, np.ndarray]) -> Archive:
    attrs = [
        PopulationAttribute("x", np.float64, (_DIM,), np.nan),
        PopulationAttribute("f", np.float64, (problem.n_obj,), np.nan),
    ]
    if "g" in rows:
        attrs.append(PopulationAttribute("g", np.float64, (rows["g"].shape[1],), 0.0))
    attrs.append(PopulationAttribute("cv", np.float64, (), 0.0))
    archive = Archive(attrs, 1)
    archive.extend(rows)
    return archive


def _state(problem: Problem, collection, *, fe: int = 7, gen: int = 3):
    return SimpleNamespace(
        problem=problem,
        archive=collection,
        history=None,
        fe=fe,
        gen=gen,
    )


def _single_objective():
    problem = _problem(1)
    rows = {
        "x": np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        "f": np.array([[4.0], [1.0], [2.0]]),
        "cv": np.zeros(3),
    }
    return problem, _archive(problem, rows), np.array([1.0]), np.array([1.0, 0.0])


def _multi_objective():
    problem = _problem(2)
    rows = {
        "x": np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        "f": np.array([[1.0, 9.0], [9.0, 1.0], [5.0, 10.0]]),
        "cv": np.zeros(3),
    }
    return (
        problem,
        _archive(problem, rows),
        np.array([[1.0, 9.0], [9.0, 1.0]]),
        np.array([[0.0, 0.0], [1.0, 0.0]]),
    )


def _single_objective_equality_tolerance():
    problem = _problem(
        1,
        constraints=[EqualityConstraint(lambda x: 0.0)],
    )
    rows = {
        "x": np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        "f": np.array([[1.0], [5.0], [0.5]]),
        "g": np.array([[5e-5], [2e-5], [1e-3]]),
        "cv": np.array([5e-5, 2e-5, 1e-3]),
    }
    return problem, _archive(problem, rows), np.array([1.0]), np.array([0.0, 0.0])


def _multi_objective_equality_tolerance():
    problem = _problem(
        2,
        constraints=[EqualityConstraint(lambda x: 0.0)],
    )
    rows = {
        "x": np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        "f": np.array([[1.0, 9.0], [9.0, 1.0], [0.5, 0.5]]),
        "g": np.array([[5e-5], [2e-5], [1e-3]]),
        "cv": np.array([5e-5, 1e-3, 2e-5]),
    }
    return (
        problem,
        _archive(problem, rows),
        np.array([[1.0, 9.0], [9.0, 1.0]]),
        np.array([[0.0, 0.0], [1.0, 0.0]]),
    )


def _without_dense_x():
    problem = _problem(1)
    attrs = [
        PopulationAttribute("f", np.float64, (1,), np.nan),
        PopulationAttribute("cv", np.float64, (), 0.0),
        PopulationAttribute("id", np.int64, (), -1),
        PopulationAttribute("request_id", np.int64, (), 0),
    ]
    collection = Archive(attrs, 1, key_attr="id", duplicate_policy="append")
    collection.extend({"f": np.array([[4.0], [1.0]]), "cv": np.zeros(2)})
    return problem, collection, np.array([1.0]), None


_CASES = [
    pytest.param(_single_objective, id="single_objective"),
    pytest.param(_multi_objective, id="multi_objective"),
    pytest.param(
        _single_objective_equality_tolerance, id="single_objective_equality_tolerance"
    ),
    pytest.param(
        _multi_objective_equality_tolerance, id="multi_objective_equality_tolerance"
    ),
    pytest.param(_without_dense_x, id="without_dense_x"),
]


def test_observation_collection_schema_is_a_read_only_copy() -> None:
    problem, collection, _, _ = _single_objective_equality_tolerance()
    observation = observation_state(problem, collection)

    schema = observation.archive.schema

    assert isinstance(observation.archive, _ReadOnlyCollection)
    assert set(schema) == set(collection.schema)
    for name in schema:
        assert schema[name] is collection.schema[name]
    collection.add_columns([PopulationAttribute("extra", np.float64, (), 0.0)])
    assert "extra" not in schema
    with pytest.raises(AttributeError):
        observation.archive.schema = {}


@pytest.mark.parametrize("case", _CASES)
def test_result_from_observation_matches_expected_values(case) -> None:
    problem, collection, expected, expected_x = case()
    observation = observation_state(problem, collection)
    reference_state = _state(problem, collection)
    reference = Result(
        x=None,
        f=np.empty((0,), dtype=float),
        fe=7,
        gen=3,
        ctx=reference_state,
    )._with_default_view()

    result = _result_from_observation(observation)

    assert result.ctx is observation
    assert (result.fe, result.gen) == (7, 3)
    assert (reference.fe, reference.gen) == (7, 3)
    np.testing.assert_array_equal(
        _feasible_rows(observation.archive, problem.constraints),
        _feasible_rows(collection, problem.constraints),
    )
    np.testing.assert_array_equal(result.f, expected)
    if expected_x is None:
        assert result.x is None
    else:
        assert result.x is not None
        np.testing.assert_array_equal(result.x, expected_x)
    np.testing.assert_array_equal(result.f, reference.f)
    np.testing.assert_array_equal(result.x, reference.x)

    criteria = [
        None,
        ParetoComparator(
            constraint_rule=FeasibilityFirst(eps_cv=0.5),
        ),
        WeightedSumComparator(),
    ]
    for criterion in criteria:
        best = result.best(criterion)
        reference_best = reference.best(criterion)
        assert best is not None and reference_best is not None
        best_x, best_f = best
        reference_x, reference_f = reference_best
        np.testing.assert_array_equal(best_f, reference_f)
        np.testing.assert_array_equal(best_x, reference_x)
        front_x, front_f = result.front(criterion)
        reference_front_x, reference_front_f = reference.front(criterion)
        np.testing.assert_array_equal(front_f, reference_front_f)
        np.testing.assert_array_equal(front_x, reference_front_x)
        if criterion is None:
            np.testing.assert_array_equal(
                best_f, expected if problem.n_obj == 1 else expected[0]
            )


def test_optimization_state_defaults_random_stream_record() -> None:
    problem, collection, _, _ = _single_objective()
    observation = OptimizationState(
        step=0,
        gen=0,
        fe=0,
        remaining_fe=None,
        decision_count=0,
        population=collection,
        archive=collection,
        pareto_archive=collection,
        problem=problem,
        direction=problem.direction,
        n_obj=problem.n_obj,
        entropy=0,
        seed=0,
        data={},
        position=Position.root(),
    )

    assert observation.derivation_version == 1
    assert dict(observation.explicit_seeds) == {}
    raw_seeds: Any = observation.explicit_seeds
    with pytest.raises(TypeError):
        raw_seeds["initializer"] = 1


def test_result_from_observation_has_no_answer_for_an_empty_archive() -> None:
    problem = _problem(1)
    attrs = [
        PopulationAttribute("x", np.float64, (_DIM,), np.nan),
        PopulationAttribute("f", np.float64, (1,), np.nan),
        PopulationAttribute("cv", np.float64, (), 0.0),
    ]
    observation = observation_state(problem, Archive(attrs, 1))

    with pytest.warns(RuntimeWarning, match="no true answer") as recorded:
        result = _result_from_observation(observation)
    assert len(recorded) == 1
    assert result.x is None
    assert result.f is None
    assert result.feasible is False
    assert result.best() is None
    assert result.front() == (None, None)
    assert len(result.pareto_archive) == 0


def test_result_with_no_answer_reports_an_empty_pareto_archive() -> None:
    problem = _problem(1)
    attrs = [
        PopulationAttribute("x", np.float64, (_DIM,), np.nan),
        PopulationAttribute("f", np.float64, (1,), np.nan),
        PopulationAttribute("cv", np.float64, (), 0.0),
    ]
    main = Archive(attrs, 1)
    pareto = Archive(attrs, 1)
    pareto.extend(
        {
            "x": np.array([[2.0, 2.0]]),
            "f": np.array([[8.0]]),
            "cv": np.zeros(1),
        }
    )
    observation = observation_state(problem, main, archive=main, pareto_archive=pareto)
    assert len(observation.pareto_archive) == 1
    with pytest.warns(RuntimeWarning, match="no true answer"):
        result = _result_from_observation(observation)
    assert result.x is None
    assert result.f is None
    assert result.feasible is False
    assert len(result.pareto_archive) == 0
    assert len(result.ctx.pareto_archive) == 0


@allows_skipped_evaluation
def test_runtime_result_chains_the_skipped_failure_when_every_evaluation_failed(
    checked_runtime,
) -> None:
    failure = ValueError("bad row")

    def fail(x):
        raise failure

    problem = Problem(
        func=fail,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )
    optimizer = Optimizer(
        problem, initializer=LHSInitializer(4, 2), termination=max_gen(2)
    )
    with checked_runtime(
        optimizer, seed=0, evaluator=SerialEvaluator(on_failure="skip")
    ) as runtime:
        runtime.run()
        with pytest.warns(RuntimeWarning, match="no true answer") as recorded:
            result = runtime.result()

    assert len(recorded) == 1
    assert str(recorded[0].message) == (
        "the optimization has no true answer: result.x and result.f are None, "
        "feasible is False, and the Pareto archive is empty; the first skipped "
        "evaluation failed with ValueError: bad row"
    )
    assert result.x is None
    assert result.f is None
    assert result.feasible is False
    assert result.best() is None
    assert result.front() == (None, None)
    assert len(result.pareto_archive) == 0
    assert result.ctx.finish_reason == "empty_proposal"


@allows_skipped_evaluation
def test_runtime_result_keeps_partial_success_after_a_skipped_failure(
    checked_runtime,
) -> None:
    calls: list[tuple[float, ...]] = []
    failure = ValueError("later bad row")

    def sometimes(x):
        calls.append(tuple(np.asarray(x, dtype=float)))
        if len(calls) > 4:
            raise failure
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    problem = Problem(
        func=sometimes,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )
    optimizer = Optimizer(
        problem, initializer=LHSInitializer(4, 2), termination=max_gen(2)
    )
    with checked_runtime(
        optimizer, seed=0, evaluator=SerialEvaluator(on_failure="skip")
    ) as runtime:
        runtime.run()
        result = runtime.result()
        observation = runtime.optimizer.observation

    assert len(calls) > 4
    assert len(result.archive) == 4
    assert result.fe == observation.fe


def test_result_from_observation_carries_the_given_history() -> None:
    problem, collection, _, _ = _single_objective()
    observation = observation_state(problem, collection)
    history = History(["evaluation"])

    assert _result_from_observation(observation, history).history is history
    assert _result_from_observation(observation).history is None


def test_result_from_observation_reads_without_writing_the_observation() -> None:
    problem, collection, _, _ = _single_objective()
    observation = observation_state(problem, collection)
    f_before = collection.get_array("f").copy()
    versions_before = (
        collection.structure_version,
        collection.value_version,
        observation.archive.structure_version,
        observation.archive.value_version,
    )

    result = _result_from_observation(observation)

    assert (
        collection.structure_version,
        collection.value_version,
        observation.archive.structure_version,
        observation.archive.value_version,
    ) == versions_before
    np.testing.assert_array_equal(collection.get_array("f"), f_before)
    collection.update_rows(np.array([0]), {"f": np.array([[42.0]])})
    np.testing.assert_array_equal(result.f, [1.0])


def test_result_exposes_the_observation_random_stream_record() -> None:
    problem, collection, _, _ = _single_objective()
    observation = observation_state(
        problem,
        collection,
        entropy=(1, 2),
        seed=(3, 4),
        derivation_version=7,
        explicit_seeds=[
            {"position": "initializer", "seed": 11},
            {"position": "strategy.algorithm", "seed": (5, 6)},
        ],
    )

    result = _result_from_observation(observation)

    assert result.ctx is observation
    assert result.entropy == (1, 2)
    assert result.seed == (3, 4)
    assert result.derivation_version == 7
    assert dict(result.explicit_seeds) == {
        "initializer": 11,
        "strategy.algorithm": (5, 6),
    }


def test_observation_and_result_keep_the_random_stream_record_read_only() -> None:
    problem, collection, _, _ = _single_objective()
    observation = observation_state(
        problem,
        collection,
        entropy=11,
        seed=11,
        derivation_version=1,
        explicit_seeds=[{"position": "initializer", "seed": 7}],
    )
    result = _result_from_observation(observation)

    raw_observation: Any = observation
    raw_result: Any = result
    with pytest.raises(AttributeError):
        raw_observation.derivation_version = 2
    with pytest.raises(TypeError):
        raw_observation.explicit_seeds["initializer"] = 8
    with pytest.raises(AttributeError):
        raw_result.derivation_version = 2
    with pytest.raises(TypeError):
        raw_result.explicit_seeds["initializer"] = 8
    assert observation.derivation_version == result.derivation_version == 1
    assert dict(observation.explicit_seeds) == {"initializer": 7}
    assert dict(result.explicit_seeds) == {"initializer": 7}


def _random_record_problem() -> Problem:
    return Problem(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )


def _random_record_optimizer(initializer_seed: int | None = 7) -> Optimizer:
    return Optimizer(
        _random_record_problem(),
        initializer=LHSInitializer(4, 2, seed=initializer_seed),
        termination=max_gen(2),
    )


def test_observation_and_result_report_the_run_random_stream_record(
    checked_runtime,
) -> None:
    with checked_runtime(_random_record_optimizer(), seed=11) as runtime:
        runtime.run()
        observation = runtime.optimizer.observation
        result = runtime.result()
        record = runtime._runtime.streams.record()

    assert result.ctx is observation
    assert observation.entropy == result.entropy == record["entropy"] == 11
    assert observation.seed == result.seed == 11
    assert (
        observation.derivation_version
        == result.derivation_version
        == record["derivation_version"]
        == 1
    )
    assert (
        dict(observation.explicit_seeds)
        == dict(result.explicit_seeds)
        == {entry["position"]: entry["seed"] for entry in record["explicit_seeds"]}
        == {"initializer": 7}
    )


class _SeededMutation(MutationUniform):
    def __init__(self, prob_var: float = 0.5, seed: Any = None) -> None:
        super().__init__(prob_var=prob_var)
        self.seed = seed


def test_observation_and_result_keep_the_record_of_their_publication(
    checked_runtime,
) -> None:
    optimizer = _random_record_optimizer()
    with checked_runtime(optimizer, seed=11) as runtime:
        runtime.step()
        first = runtime.optimizer.observation
        first_result = runtime.result()
        runtime.request(
            ReplaceComponent("strategy.algorithm.mutation", _SeededMutation(seed=9))
        )
        runtime.run()
        final = runtime.optimizer.observation
        final_result = runtime.result()

    assert dict(first.explicit_seeds) == {"initializer": 7}
    assert dict(first_result.explicit_seeds) == {"initializer": 7}
    replaced = {"initializer": 7, "strategy.algorithm.mutation": 9}
    assert dict(final.explicit_seeds) == replaced
    assert dict(final_result.explicit_seeds) == replaced
    assert first.entropy == first_result.entropy == 11
    assert final.entropy == final_result.entropy == 11
    assert first.derivation_version == final.derivation_version == 1


def test_role_event_context_carries_the_run_random_stream_record(
    checked_runtime,
) -> None:
    events: list[InitialEvaluationStartEvent] = []
    with checked_runtime(_random_record_optimizer(), seed=11) as runtime:
        runtime.callbacks.register(InitialEvaluationStartEvent, events.append)
        runtime.run()
        result = runtime.result()

    assert events
    context = events[0].ctx
    assert context.entropy == result.entropy == 11
    assert context.seed == result.seed == 11
    assert context.derivation_version == result.derivation_version == 1
    assert (
        dict(context.explicit_seeds)
        == dict(result.explicit_seeds)
        == {"initializer": 7}
    )
