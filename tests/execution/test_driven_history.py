"""Recorder tests for publications and ledger arrivals."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from _support.driven_runtimes import strategy_runtime_context as _driven_runtime
from _support.narrowing import root_strategy
from _support.problems import optional_constraint_sphere_problem
from _support.state_checks import observation_state
from _support.strategy_builders import individual_strategy

from saealib import Problem
from saealib.evaluator import EvaluationStatus
from saealib.exceptions import ValidationError
from saealib.execution._driven_history import (
    record_commit_point,
    record_publication,
)
from saealib.execution._ledger import (
    EvaluationPlan,
    _Arrival,
    _ProblemRecord,
)
from saealib.execution.driving import StepStatus
from saealib.execution.history import History
from saealib.feedback import (
    OBJECTIVE_SOURCE_CODES,
    SURROGATE,
    TRUE,
)
from saealib.population import Archive, ParetoArchive, Population, PopulationAttribute
from saealib.population.population import OBJECTIVE_SOURCE_COLUMN
from saealib.space import ObjectSpace
from saealib.space.representation import RepresentationSpec
from saealib.strategy import IndividualBased
from saealib.surrogate import PredictionChannel, SurrogatePrediction


def _attrs(problem: Problem, *, with_source: bool = False) -> list[PopulationAttribute]:
    attrs = [
        PopulationAttribute("x", np.float64, (2,), np.nan),
        PopulationAttribute("f", np.float64, (problem.n_obj,), np.nan),
        PopulationAttribute("g", np.float64, (problem.n_constraints,), 0.0),
        PopulationAttribute("cv", np.float64, (), 0.0),
        PopulationAttribute("id", np.int64, (), -1),
    ]
    if with_source:
        attrs.append(
            PopulationAttribute(
                OBJECTIVE_SOURCE_COLUMN,
                np.uint8,
                (),
                int(OBJECTIVE_SOURCE_CODES[TRUE]),
            )
        )
    return attrs


def _collection(
    problem: Problem,
    rows: dict[str, np.ndarray],
    *,
    archive: bool = False,
) -> Any:
    attrs = _attrs(problem, with_source=OBJECTIVE_SOURCE_COLUMN in rows)
    collection = Archive(attrs, 1) if archive else Population(attrs, 1)
    collection._extend_internal(rows, preserve_ids=True)
    return collection


def _rows(
    x: Any,
    f: Any,
    *,
    g: Any | None = None,
    cv: Any | None = None,
    ids: Any | None = None,
    source: Any | None = None,
) -> dict[str, np.ndarray]:
    x_array = np.asarray(x, dtype=np.float64)
    f_array = np.asarray(f, dtype=np.float64)
    count = len(x_array)
    if f_array.ndim == 1:
        f_array = f_array.reshape((count, 1))
    n_constraints = 0 if g is None else np.asarray(g).shape[1]
    rows = {
        "x": x_array,
        "f": f_array,
        "g": (
            np.zeros((count, n_constraints), dtype=np.float64)
            if g is None
            else np.asarray(g, dtype=np.float64)
        ),
        "cv": (
            np.zeros(count, dtype=np.float64)
            if cv is None
            else np.asarray(cv, dtype=np.float64)
        ),
        "id": (
            np.arange(count, dtype=np.int64)
            if ids is None
            else np.asarray(ids, dtype=np.int64)
        ),
    }
    if source is not None:
        rows[OBJECTIVE_SOURCE_COLUMN] = np.asarray(source, dtype=np.uint8)
    return rows


def _non_dense_problem() -> Problem:
    return Problem(
        func=lambda x: np.array([float(np.sum(np.asarray(x) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        space=ObjectSpace(RepresentationSpec(kind="permutation")),
    )


def _arrival(
    problem: Problem,
    request_id: int,
    *,
    sequence: int = 0,
    attempt: int = 0,
    status: EvaluationStatus = EvaluationStatus.COMPLETED,
    ids: Any = (10, 11),
    f: Any = None,
    g: Any = None,
    cv: Any = None,
    cost: Any = None,
    noise: Any = None,
    valid: Any = None,
    charged_before: int = 0,
    charged_after: int = 2,
    rows_charged: bool = True,
    serial: int = 0,
    origin_kind: int | None = 0,
) -> _Arrival:
    candidate_ids = np.asarray(ids, dtype=np.int64)
    count = len(candidate_ids)
    valid_flags = (True,) * count if valid is None else tuple(valid)
    valid_mask = np.asarray(valid_flags, dtype=bool)

    def column(value: Any, shape: tuple[int, ...], default: float) -> np.ndarray:
        if value is None:
            array = np.full(shape, default, dtype=np.float64)
        else:
            array = np.asarray(value, dtype=np.float64).reshape(shape)
        array[~valid_mask] = np.nan
        return array

    f_array = column(f, (count, problem.n_obj), 0.0)
    g_array = column(g, (count, problem.n_constraints), 0.0)
    cv_array = column(cv, (count,), 0.0)
    cost_array = column(cost, (count,), np.nan)
    noise_array = column(noise, (count, problem.n_obj), np.nan)
    status_tuple = (status,) * count
    metadata = {} if origin_kind is None else {"origin_kind": origin_kind}
    return _Arrival(
        ticket=None,
        request_index=0,
        replicate=0,
        request_id=np.int64(request_id),
        external_id=f"external-{request_id}",
        attempt=attempt,
        identity=None,
        metadata=metadata,
        candidate_ids=candidate_ids,
        block_ids=candidate_ids,
        block_status=status,
        f=f_array,
        g=g_array,
        cv=cv_array,
        cost=cost_array,
        noise=noise_array,
        status=status_tuple,
        valid=valid_flags,
        size=sum(1 for flag in valid_flags if flag),
        final=True,
        budget_exhausted=False,
        sequence=sequence,
        poll_index=0,
        serial=serial,
        charged=charged_after,
        charged_before=charged_before,
        charged_after=charged_after,
        rows_charged=rows_charged,
        error=None,
        problem_record=_ProblemRecord(problem=problem, key=("", 0)),
    )


def _entry(
    candidates: Population,
    selected: Any,
    *,
    scores: Any = None,
    predictions: Any = None,
    decision_count: int = 1,
    decision_gen: int = 2,
    decision_fe: int = 8,
    step: int = 1,
) -> Any:
    return SimpleNamespace(
        candidates=candidates,
        plan=EvaluationPlan() if len(selected) == 0 else EvaluationPlan.of(selected),
        predictions=predictions,
        scores=scores,
        decision_count=decision_count,
        decision_gen=decision_gen,
        decision_fe=decision_fe,
        step=step,
    )


def test_publication_fills_generation_channels_from_read_only_views() -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    rows = _rows(
        [[0.35, 0.0], [0.2, 0.0], [0.9, 0.0]],
        [[2.0], [1.0], [5.0]],
        g=[[0.0], [0.0], [0.4]],
        cv=[0.0, 0.0, 0.4],
        ids=[1, 2, 3],
        source=[
            int(OBJECTIVE_SOURCE_CODES[TRUE]),
            int(OBJECTIVE_SOURCE_CODES[TRUE]),
            int(OBJECTIVE_SOURCE_CODES[SURROGATE]),
        ],
    )
    population = _collection(problem, rows)
    archive_rows = _rows(
        [[0.35, 0.0], [0.9, 0.0]],
        [[2.0], [1.0]],
        g=[[0.0], [0.4]],
        cv=[0.0, 0.4],
        ids=[1, 3],
    )
    archive = _collection(problem, archive_rows, archive=True)
    pareto = ParetoArchive(_attrs(problem), 2, direction=problem.direction)
    pareto._extend_internal(
        {
            "x": np.array([[0.35, 0.0], [0.2, 0.0]]),
            "f": np.array([[2.0], [1.0]]),
            "g": np.zeros((2, 1)),
            "cv": np.zeros(2),
            "id": np.array([1, 2]),
        },
        preserve_ids=True,
    )
    observation = observation_state(
        problem,
        population=population,
        archive=archive,
        pareto_archive=pareto,
        gen=3,
        fe=9,
        decision_count=2,
    )
    history = History(["summary", "front", "population"])

    record_publication(history, observation, advances=True)

    summary = history.channel("summary")
    assert summary["gen"].tolist() == [3]
    assert summary["fe"].tolist() == [9]
    assert summary["decision_count"].tolist() == [2]
    assert summary["front_size"].tolist() == [2]
    assert summary["best_f"].tolist() == pytest.approx([2.0])
    assert summary["f_min_0"].tolist() == pytest.approx([1.0])
    assert summary["f_max_0"].tolist() == pytest.approx([2.0])
    assert summary["feasible_ratio"].tolist() == pytest.approx([1.0])
    assert summary["min_cv"].tolist() == pytest.approx([0.0])
    np.testing.assert_array_equal(
        history.blocks("front", "f")[0], np.array([[2.0], [1.0]])
    )
    np.testing.assert_array_equal(
        history.blocks("population", "f")[0], np.array([[2.0], [1.0], [5.0]])
    )
    np.testing.assert_array_equal(
        history.blocks("population", "x")[0],
        np.array([[0.35, 0.0], [0.2, 0.0], [0.9, 0.0]]),
    )
    population.update_array("x", np.full((3, 2), 99.0))
    archive.update_array("f", np.full((2, 1), 99.0))
    np.testing.assert_array_equal(
        history.blocks("population", "x")[0],
        np.array([[0.35, 0.0], [0.2, 0.0], [0.9, 0.0]]),
    )
    np.testing.assert_array_equal(
        history.blocks("front", "f")[0], np.array([[2.0], [1.0]])
    )


def test_publication_omits_dense_blocks_without_a_dense_view() -> None:
    problem = _non_dense_problem()
    rows = _rows([[0.35, 0.2], [0.3, 0.4]], [[1.0], [2.0]])
    population = _collection(problem, rows)
    observation = observation_state(problem, population=population)
    history = History(["population"])

    record_publication(history, observation, advances=True)

    assert history.blocks("population", "f")[0].shape == (2, 1)
    with pytest.raises(ValidationError):
        history.blocks("population", "x")


def test_publication_summary_reports_nan_without_truly_evaluated_rows() -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    rows = _rows(
        [[0.35, 0.0], [0.2, 0.0]],
        [[2.0], [1.0]],
        g=[[0.0], [0.3]],
        cv=[0.0, 0.3],
        source=[
            int(OBJECTIVE_SOURCE_CODES[SURROGATE]),
            int(OBJECTIVE_SOURCE_CODES[SURROGATE]),
        ],
    )
    population = _collection(problem, rows)
    observation = observation_state(problem, population=population)
    history = History(["summary"])

    record_publication(history, observation, advances=True)

    summary = history.channel("summary")
    assert np.isnan(summary["feasible_ratio"][0])
    assert np.isnan(summary["min_cv"][0])


def test_decision_row_carries_plan_scores_predictions_and_selection() -> None:
    problem = Problem(
        func=lambda x: np.full(2, float(np.sum(np.asarray(x) ** 2))),
        dim=2,
        n_obj=2,
        direction=np.full(2, -1.0),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )
    rows = _rows(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
        ids=[10, 11, 12],
    )
    candidates = _collection(problem, rows)
    prediction = SurrogatePrediction(
        {
            "objective": PredictionChannel(
                np.array([[1.5, 2.5], [3.5, 4.5], [5.5, 6.5]]),
                std=np.array([[0.35, 0.2], [0.3, 0.4], [0.5, 0.6]]),
            )
        }
    )
    entry = _entry(
        candidates,
        [10, 12],
        scores=np.array([0.25, np.nan, 0.75]),
        predictions=prediction,
        decision_count=2,
        decision_gen=4,
        decision_fe=7,
    )
    observation = observation_state(
        problem, population=candidates, gen=4, fe=11, decision_count=2
    )
    history = History(["decision_candidates"])

    record_publication(history, observation, advances=True, decision=entry)

    channel = history.channel("decision_candidates")
    assert channel["decision_count"].tolist() == [2]
    assert channel["gen"].tolist() == [4]
    assert channel["fe"].tolist() == [7]
    assert channel["size"].tolist() == [3]
    np.testing.assert_array_equal(
        history.blocks("decision_candidates", "candidate_ids")[0][:, 0],
        [10, 11, 12],
    )
    np.testing.assert_array_equal(
        history.blocks("decision_candidates", "selected")[0],
        np.array([[True], [False], [True]]),
    )
    np.testing.assert_array_equal(
        history.blocks("decision_candidates", "acquisition_scores")[0][:, 0],
        np.array([0.25, np.nan, 0.75]),
    )
    np.testing.assert_array_equal(
        history.blocks("decision_candidates", "prediction_mean")[0],
        np.array([[1.5, 2.5], [3.5, 4.5], [5.5, 6.5]]),
    )
    np.testing.assert_array_equal(
        history.blocks("decision_candidates", "prediction_std")[0],
        np.array([[0.35, 0.2], [0.3, 0.4], [0.5, 0.6]]),
    )
    np.testing.assert_array_equal(
        history.blocks("decision_candidates", "candidates")[0],
        np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
    )
    for column in (
        "candidate_ids",
        "acquisition_scores",
        "prediction_mean",
        "prediction_std",
        "candidates",
    ):
        expected = np.int64 if column == "candidate_ids" else np.float64
        assert history.blocks("decision_candidates", column)[0].dtype == expected
    assert history.blocks("decision_candidates", "selected")[0].dtype == np.bool_


def test_decision_row_uses_nan_scores_and_predictions_when_absent() -> None:
    problem = optional_constraint_sphere_problem()
    candidates = _collection(
        problem, _rows([[0.0, 0.0], [1.0, 1.0]], [[1.0], [2.0]], ids=[4, 5])
    )
    entry = _entry(candidates, [5])
    observation = observation_state(problem, population=candidates, decision_count=1)
    history = History(["decision_candidates"])

    record_publication(history, observation, advances=True, decision=entry)

    assert np.all(
        np.isnan(history.blocks("decision_candidates", "acquisition_scores")[0])
    )
    assert np.all(np.isnan(history.blocks("decision_candidates", "prediction_mean")[0]))
    assert np.all(np.isnan(history.blocks("decision_candidates", "prediction_std")[0]))


@pytest.mark.parametrize("non_dense", [False, True])
def test_decision_blocks_preserve_values_for_each_representation(
    non_dense: bool,
) -> None:
    problem = (
        _non_dense_problem() if non_dense else optional_constraint_sphere_problem()
    )
    candidates = _collection(
        problem,
        _rows(
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            [[1.0], [2.0], [3.0]],
            ids=[10, 11, 12],
        ),
    )
    prediction = SurrogatePrediction(
        {
            "objective": PredictionChannel(
                np.array([[1.5], [3.5], [5.5]]),
                std=np.array([[0.05], [0.25], [0.35]]),
            )
        }
    )
    scores = np.array([0.25, np.nan, 0.75])
    selected = [10, 12]
    driven = History(["decision_candidates"])
    entry = _entry(
        candidates,
        selected,
        scores=scores,
        predictions=prediction,
        decision_count=2,
        decision_gen=4,
        decision_fe=7,
    )
    observation = observation_state(
        problem, population=candidates, gen=4, fe=11, decision_count=2
    )
    record_publication(driven, observation, advances=True, decision=entry)
    expected_columns = {
        "candidate_ids": np.array([[10], [11], [12]], dtype=np.int64),
        "selected": np.array([[True], [False], [True]]),
        "acquisition_scores": scores[:, None],
        "prediction_mean": np.array([[1.5], [3.5], [5.5]]),
        "prediction_std": np.array([[0.05], [0.25], [0.35]]),
    }
    for column, expected in expected_columns.items():
        actual = driven.blocks("decision_candidates", column)[0]
        np.testing.assert_array_equal(actual, expected, strict=True)
    if non_dense:
        with pytest.raises(ValidationError):
            driven.blocks("decision_candidates", "candidates")
    else:
        np.testing.assert_array_equal(
            driven.blocks("decision_candidates", "candidates")[0],
            np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
            strict=True,
        )


def test_non_advancing_publication_records_only_arrival_channels() -> None:
    problem = optional_constraint_sphere_problem()
    population = _collection(problem, _rows([[0.0, 0.0]], [[1.0]], ids=[10]))
    entry = _entry(population, [10])
    observation = observation_state(problem, population=population, gen=5, fe=8)
    history = History(
        ["summary", "front", "population", "decision_candidates", "evaluation"]
    )
    arrival = _arrival(problem, 7, ids=[10], f=[[1.0]], cost=[0.5], noise=[[0.35]])

    record_publication(
        history,
        observation,
        advances=False,
        decision=entry,
        arrivals=[(arrival, entry)],
    )

    for channel in ("summary", "front", "population", "decision_candidates"):
        assert history.channel(channel) == {}
    channel = history.channel("evaluation")
    assert channel["request_id"].tolist() == [7]
    assert channel["gen"].tolist() == [5]
    assert channel["decision_count"].tolist() == [1]


def test_evaluation_arrivals_preserve_blocks_accounting_and_origins() -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    population = _collection(
        problem, _rows([[0.0, 0.0]], [[1.0]], g=[[0.0]], cv=[0.0], ids=[10])
    )
    entry = _entry(
        population,
        [10, 11],
        decision_count=3,
        decision_gen=5,
        decision_fe=9,
    )
    observation = observation_state(
        problem, population=population, gen=5, fe=8, decision_count=3
    )
    history = History(["evaluation"])
    completed = _arrival(
        problem,
        21,
        ids=[10, 11],
        f=[[1.0], [2.0]],
        g=[[0.0], [0.0]],
        cv=[0.0, 0.0],
        cost=[0.5, 1.5],
        noise=[[0.35], [0.2]],
        charged_before=0,
        charged_after=2,
        origin_kind=0,
    )
    partial = _arrival(
        problem,
        21,
        sequence=1,
        ids=[12],
        f=[[3.0]],
        g=[[0.5]],
        cv=[0.5],
        cost=[2.5],
        noise=[[0.3]],
        charged_before=0,
        charged_after=2,
        origin_kind=0,
    )
    failed = _arrival(
        problem,
        22,
        attempt=1,
        status=EvaluationStatus.FAILED,
        ids=[13, 14],
        valid=(False, False),
        charged_before=2,
        charged_after=4,
        origin_kind=1,
    )
    cancelled = _arrival(
        problem,
        23,
        status=EvaluationStatus.CANCELLED,
        ids=[15],
        valid=(False,),
        charged_before=4,
        charged_after=6,
        rows_charged=False,
        origin_kind=2,
    )
    pairs = [
        (completed, entry),
        (partial, entry),
        (failed, None),
        (cancelled, None),
    ]

    record_publication(history, observation, advances=False, arrivals=pairs)
    record_publication(history, observation, advances=False, arrivals=pairs)

    channel = history.channel("evaluation")
    assert channel["request_id"].tolist() == [21, 21, 22, 23]
    assert channel["sequence"].tolist() == [0, 1, 0, 0]
    assert channel["status_code"].tolist() == [3, 3, 4, 5]
    assert channel["attempt"].tolist() == [0, 0, 1, 0]
    assert channel["gen"].tolist() == [5, 5, 5, 5]
    assert channel["fe_before"].tolist() == [0, 0, 2, 4]
    assert channel["fe_after"].tolist() == [2, 2, 4, 6]
    assert channel["decision_count"].tolist() == [3, 3, 3, 3]
    assert channel["origin_decision_count"].tolist() == [3, 3, -1, -1]
    assert channel["origin_gen"].tolist() == [5, 5, -1, -1]
    assert channel["origin_kind"].tolist() == [0, 0, 1, 2]
    assert channel["size"].tolist() == [2, 1, 2, 1]
    assert channel["charged"].tolist() == [2, 0, 2, 0]
    assert channel["confirmed"].tolist() == [2, 1, 0, 0]
    assert channel["charged"].dtype == np.dtype(np.int64)
    assert channel["confirmed"].dtype == np.dtype(np.int64)

    ids_blocks = history.blocks("evaluation", "candidate_ids")
    assert [block.dtype for block in ids_blocks] == [np.int64] * 4
    np.testing.assert_array_equal(ids_blocks[0][:, 0], [10, 11])
    np.testing.assert_array_equal(ids_blocks[2][:, 0], [13, 14])
    f_blocks = history.blocks("evaluation", "f")
    np.testing.assert_array_equal(f_blocks[0], [[1.0], [2.0]])
    np.testing.assert_array_equal(f_blocks[1], [[3.0]])
    assert np.all(np.isnan(f_blocks[2]))
    assert np.all(np.isnan(f_blocks[3]))
    np.testing.assert_array_equal(
        history.blocks("evaluation", "cost")[0], np.array([[0.5], [1.5]])
    )
    np.testing.assert_array_equal(
        history.blocks("evaluation", "noise")[0], np.array([[0.35], [0.2]])
    )
    g_blocks = history.blocks("evaluation", "g")
    np.testing.assert_array_equal(g_blocks[0], [[0.0], [0.0]])
    np.testing.assert_array_equal(g_blocks[1], [[0.5]])
    assert np.all(np.isnan(g_blocks[2]))
    assert np.all(np.isnan(g_blocks[3]))
    cv_blocks = history.blocks("evaluation", "cv")
    np.testing.assert_array_equal(cv_blocks[0], [[0.0], [0.0]])
    np.testing.assert_array_equal(cv_blocks[1], [[0.5]])
    assert np.all(np.isnan(cv_blocks[2]))
    assert np.all(np.isnan(cv_blocks[3]))
    assert np.all(np.isnan(history.blocks("evaluation", "cost")[3]))


def test_evaluation_history_keeps_distinct_failed_deliveries_and_drops_redelivery() -> (
    None
):
    problem = optional_constraint_sphere_problem()
    population = _collection(problem, _rows([[0.0, 0.0]], [[1.0]], ids=[10]))
    observation = observation_state(
        problem, population=population, gen=1, fe=2, decision_count=1
    )
    history = History(["evaluation"])
    first = _arrival(
        problem,
        51,
        ids=[10],
        status=EvaluationStatus.FAILED,
        valid=(False,),
        serial=1,
        charged_before=0,
        charged_after=1,
    )
    second = _arrival(
        problem,
        51,
        ids=[10],
        status=EvaluationStatus.FAILED,
        valid=(False,),
        serial=2,
        charged_before=1,
        charged_after=2,
    )

    record_publication(history, observation, advances=False, arrivals=[(first, None)])
    record_publication(history, observation, advances=False, arrivals=[(first, None)])
    record_publication(history, observation, advances=False, arrivals=[(second, None)])

    channel = history.channel("evaluation")
    assert channel["request_id"].tolist() == [51, 51]
    assert channel["status_code"].tolist() == [4, 4]
    assert channel["fe_before"].tolist() == [0, 1]
    assert channel["fe_after"].tolist() == [1, 2]


def test_surrogate_accuracy_pairs_valid_rows_and_records_empty_blocks() -> None:
    problem = optional_constraint_sphere_problem()
    rows = _rows(
        [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]],
        [[1.0], [2.0], [3.0]],
        ids=[10, 11, 12],
    )
    candidates = _collection(problem, rows)
    prediction = SurrogatePrediction(
        {"objective": PredictionChannel(np.array([[10.0], [20.0], [30.0]]))}
    )
    entry = _entry(candidates, [10, 11, 12], predictions=prediction, decision_count=1)
    observation = observation_state(
        problem, population=candidates, gen=2, fe=4, decision_count=1
    )
    history = History(["surrogate_accuracy"])
    arrival = _arrival(
        problem,
        31,
        sequence=2,
        ids=[11, 10, 12],
        f=[[2.0], [np.nan], [3.0]],
        valid=(True, False, True),
        charged_before=1,
        charged_after=4,
        origin_kind=0,
    )
    failed = _arrival(
        problem,
        32,
        status=EvaluationStatus.FAILED,
        ids=[10],
        valid=(False,),
        charged_before=4,
        charged_after=5,
        origin_kind=0,
    )

    record_publication(
        history, observation, advances=False, arrivals=[(arrival, entry)]
    )
    record_commit_point(history, observation, [failed])

    accuracy = history.channel("surrogate_accuracy")
    assert accuracy["request_id"].tolist() == [31, 32]
    assert accuracy["sequence"].tolist() == [2, 0]
    assert accuracy["status_code"].tolist() == [3, 4]
    assert accuracy["attempt"].tolist() == [0, 0]
    assert accuracy["gen"].tolist() == [2, 2]
    assert accuracy["fe_before"].tolist() == [1, 4]
    assert accuracy["fe_after"].tolist() == [4, 5]
    assert accuracy["decision_count"].tolist() == [1, 1]
    assert accuracy["size"].tolist() == [2, 0]
    predicted = history.blocks("surrogate_accuracy", "predicted")
    true = history.blocks("surrogate_accuracy", "true")
    np.testing.assert_array_equal(predicted[0], [[20.0], [30.0]])
    np.testing.assert_array_equal(true[0], [[2.0], [3.0]])
    assert predicted[1].shape == (0, 1)
    assert true[1].shape == (0, 1)
    assert predicted[1].dtype == np.float64


def test_commit_point_records_only_arrivals_and_deduplicates_publication() -> None:
    problem = optional_constraint_sphere_problem()
    population = _collection(problem, _rows([[0.0, 0.0]], [[1.0]], ids=[10]))
    observation = observation_state(problem, population=population, gen=1, fe=3)
    history = History(
        [
            "summary",
            "front",
            "population",
            "decision_candidates",
            "evaluation",
            "surrogate_accuracy",
        ]
    )
    arrival = _arrival(
        problem,
        41,
        ids=[10],
        f=[[1.0]],
        cost=[0.25],
        noise=[[0.05]],
        charged_before=0,
        charged_after=1,
        origin_kind=1,
    )

    record_commit_point(history, observation, [arrival])

    for channel in ("summary", "front", "population", "decision_candidates"):
        assert history.channel(channel) == {}
    assert history.channel("evaluation")["request_id"].tolist() == [41]
    assert history.channel("evaluation")["origin_kind"].tolist() == [1]
    assert history.channel("evaluation")["charged"].tolist() == [1]
    assert history.channel("surrogate_accuracy")["request_id"].tolist() == [41]
    assert history.channel("surrogate_accuracy")["size"].tolist() == [0]

    record_publication(history, observation, advances=True, arrivals=[(arrival, None)])

    assert history.channel("summary")["gen"].tolist() == [1]
    assert len(history.channel("evaluation")["request_id"]) == 1
    assert len(history.channel("surrogate_accuracy")["request_id"]) == 1


def test_summary_on_read_only_observation_without_source_column_is_all_true() -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    population = _collection(
        problem,
        _rows(
            [[0.2, 0.0], [0.9, 0.0]],
            [[2.0], [1.0]],
            g=[[0.0], [0.4]],
            cv=[0.0, 0.4],
            ids=[1, 2],
        ),
    )
    observation = observation_state(problem, population=population)
    history = History(["summary"])

    record_publication(history, observation, advances=True)

    summary = history.channel("summary")
    assert summary["feasible_ratio"].tolist() == pytest.approx([0.5])
    assert summary["min_cv"].tolist() == pytest.approx([0.0])


def test_decision_row_skips_repeated_decision_and_empty_plan() -> None:
    problem = optional_constraint_sphere_problem()
    candidates = _collection(
        problem, _rows([[0.0, 0.0], [1.0, 1.0]], [[1.0], [2.0]], ids=[4, 5])
    )
    entry = _entry(candidates, [5], decision_count=1)
    observation = observation_state(problem, population=candidates, decision_count=1)
    history = History(["decision_candidates"])

    record_publication(history, observation, advances=True, decision=entry)
    record_publication(history, observation, advances=True, decision=entry)

    assert len(history.channel("decision_candidates")["decision_count"]) == 1
    empty = _entry(
        candidates,
        np.array([], dtype=np.int64),
        decision_count=2,
        decision_gen=2,
        decision_fe=8,
    )
    record_publication(
        history,
        observation_state(problem, population=candidates, decision_count=2),
        advances=True,
        decision=empty,
    )
    assert len(history.channel("decision_candidates")["decision_count"]) == 1


def test_decision_row_omits_candidates_block_without_dense_view() -> None:
    problem = _non_dense_problem()
    candidates = _collection(
        problem, _rows([[0.35, 0.2], [0.3, 0.4]], [[1.0], [2.0]], ids=[4, 5])
    )
    entry = _entry(candidates, [5])
    observation = observation_state(problem, population=candidates)
    history = History(["decision_candidates"])

    record_publication(history, observation, advances=True, decision=entry)

    for column in (
        "candidate_ids",
        "selected",
        "acquisition_scores",
        "prediction_mean",
        "prediction_std",
    ):
        assert history.blocks("decision_candidates", column)[0].shape[0] == 2
    with pytest.raises(ValidationError):
        history.blocks("decision_candidates", "candidates")


def test_decision_proposal_carries_acquisition_scores() -> None:
    problem = optional_constraint_sphere_problem()
    with _driven_runtime(
        problem, individual_strategy(problem), termination=None
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        proposal = root_strategy(run, IndividualBased).propose(
            run.optimization.published.population,
            run.optimization.published.archive,
            limit=None,
            comparator=run.optimization.root.comparator,
        )
    assert proposal.scores is not None
    assert proposal.scores.shape == (len(proposal.candidates),)
    assert np.all(np.isfinite(proposal.scores))
