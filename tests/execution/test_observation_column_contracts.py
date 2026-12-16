"""Observation and feedback column ownership on the driven runtime."""

from __future__ import annotations

import numpy as np
import pytest
from test_direct_runtime import _driven_runtime, _driven_strategy, _problem
from test_individual_based_runtime import _problem as _individual_problem

from saealib.comparators import SingleObjectiveComparator
from saealib.core.contracts.observation import OK, TRUE
from saealib.core.contracts.observations import (
    ObservationBatch,
    ObservationRecord,
    ObservationRecords,
    ObservationSchema,
)
from saealib.exceptions import ValidationError
from saealib.execution.driving import StepStatus
from saealib.execution.evaluator import EvaluationResult, SerialEvaluator
from saealib.policies.feedback import (
    ComparatorWorstFallback,
    FallbackPolicy,
    FeedbackResult,
    MixedFeedback,
    PredictedFeedback,
    TrueOnlyFeedback,
    _feedback_batch_from_result,
)
from saealib.population import Population, PopulationAttribute
from saealib.surrogate import PredictionChannel, SurrogatePrediction


def _candidates(ids: list[int]) -> Population:
    population = Population(
        [
            PopulationAttribute("id", np.int64, (), default=-1),
            PopulationAttribute("f", np.float64, (1,), default=np.nan),
            PopulationAttribute("cv", np.float64, (), default=0.0),
        ],
        init_capacity=len(ids),
    )
    identity = np.asarray(ids, dtype=np.int64)
    population._extend_internal(
        {
            "id": identity,
            "f": identity.astype(np.float64)[:, None],
            "cv": np.zeros(len(ids)),
        },
        preserve_ids=True,
    )
    return population


class _RecordingFeedback(TrueOnlyFeedback):
    def __init__(self) -> None:
        super().__init__()
        self.results: list[FeedbackResult] = []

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
        result = super().build(
            candidates,
            prediction,
            evaluation,
            evaluated_indices,
            problem,
            population=population,
            comparator=comparator,
        )
        self.results.append(result)
        return result


def _record(candidate: int, kind: str, value: float) -> ObservationRecord:
    return ObservationRecord(
        subject=("candidate", np.array([candidate], dtype=np.int64)),
        quantity=(kind, 0),
        value=value,
        status=OK,
        source=TRUE,
    )


def test_unknown_feedback_source_round_trips_and_unknown_fallback_uses_255() -> None:
    result = FeedbackResult(
        np.array([10], dtype=np.int64),
        np.array([[1.0]]),
        np.array([[0.5]]),
        np.array([0.0]),
        np.array([True]),
        np.array([255], dtype=np.uint8),
    )
    batch = _feedback_batch_from_result(
        result, proposal_id=0, channel="true", final=True, sequence=0
    )
    observations = batch.observations
    assert np.unique(observations.records.column("source")).tolist() == ["unknown"]
    np.testing.assert_array_equal(observations.f, result.f)
    np.testing.assert_array_equal(observations.g, result.g)
    np.testing.assert_array_equal(observations.cv, result.cv)
    fallback = FallbackPolicy(source="unknown").initialize(2, 1)
    np.testing.assert_array_equal(fallback[1], [255, 255])
    default = FallbackPolicy().initialize(2, 1)
    np.testing.assert_array_equal(default[1], [2, 2])


@pytest.mark.parametrize(
    ("source", "expected", "worst_expected"),
    [
        ("human", 2, 2),
        ("simulator", 2, 2),
        ("bogus", 2, 2),
        ("unknown", 255, 255),
        ("true", 0, 2),
        ("surrogate", 1, 2),
    ],
)
def test_fallback_paths_keep_prior_codes_and_unknown_maps_to_255(
    source: str, expected: int, worst_expected: int
) -> None:
    population = _candidates([10, 11])
    evaluation = ObservationBatch.from_dense(
        ObservationSchema(objective_count=1),
        np.array([10], dtype=np.int64),
        np.array([[4.0]]),
        np.empty((1, 0), dtype=np.float64),
        source="human",
    )
    prediction = SurrogatePrediction(
        {"objective": PredictionChannel(np.array([[1.0], [np.nan]]))}
    )
    comparator = SingleObjectiveComparator(direction=-1.0)
    np.testing.assert_array_equal(
        FallbackPolicy(source=source).initialize(2, 1)[1], [expected, expected]
    )
    mixed = MixedFeedback()
    mixed.fallback_policy = FallbackPolicy(source=source)
    materialized = mixed.build(
        population,
        None,
        evaluation,
        np.array([10], dtype=np.int64),
        problem=_problem(),
        population=population,
        comparator=comparator,
    )
    assert materialized.source[0] == expected
    fallback = ComparatorWorstFallback(PredictedFeedback())
    fallback.inner.fallback_policy = FallbackPolicy(source=source)
    worst = fallback.build(
        population,
        prediction,
        None,
        [],
        problem=_problem(),
        population=population,
        comparator=comparator,
    )
    assert worst.source[1] == worst_expected


def test_materialized_unknown_observation_keeps_unknown_source() -> None:
    population = _candidates([10, 11])
    evaluation = ObservationBatch.from_dense(
        ObservationSchema(objective_count=1),
        np.array([10], dtype=np.int64),
        np.array([[4.0]]),
        np.empty((1, 0), dtype=np.float64),
        source="unknown",
    )
    result = MixedFeedback().build(
        population,
        None,
        evaluation,
        np.array([10], dtype=np.int64),
        problem=_problem(),
        population=population,
        comparator=SingleObjectiveComparator(direction=-1.0),
    )
    assert result.source.tolist() == [255, 1]
    assert result.f[0, 0] == pytest.approx(4.0)
    assert not np.any(result.evaluated_mask)


def test_feedback_constraint_channels_use_nan_for_missing_rows() -> None:
    population = _candidates([10, 11])
    records = ObservationRecords(
        [
            _record(10, "objective", 4.0),
            _record(10, "constraint", 0.5),
            _record(10, "cv", 0.2),
            _record(11, "objective", 6.0),
        ]
    )
    evaluation = ObservationBatch(
        schema=ObservationSchema(
            objective_count=1,
            constraint_count=1,
            quantities={"cv": (0,)},
        ),
        records=records,
    )
    result = MixedFeedback().build(
        population,
        None,
        evaluation,
        np.array([10, 11], dtype=np.int64),
        problem=_problem(),
        population=population,
        comparator=SingleObjectiveComparator(direction=-1.0),
    )
    np.testing.assert_array_equal(result.f, [[4.0], [6.0]])
    assert result.g is not None
    assert result.g[0, 0] == pytest.approx(0.5)
    assert np.isnan(result.g[1, 0])
    assert result.cv is not None
    assert result.cv[0] == pytest.approx(0.2)
    assert np.isnan(result.cv[1])


def test_driven_columns_own_g_without_cost_or_noise_and_keep_defaults() -> None:
    problem = _individual_problem(constrained=True)
    feedback = _RecordingFeedback()
    runtime = _driven_runtime(
        problem,
        SerialEvaluator(),
        _driven_strategy(problem, feedback_builder=feedback),
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        for name in ("population", "archive", "pareto_archive"):
            collection = getattr(runtime.optimization.published, name)
            assert "g" in collection.schema
            assert collection.schema["g"].dtype == np.dtype(np.float64)
            assert collection.schema["g"].shape == (1,)
            assert collection.get_array("g").shape == (len(collection), 1)
            assert "cost" not in collection.schema
            assert "noise" not in collection.schema
        result = feedback.results[-1]
        assert result.g is not None
        assert result.g.shape == (len(result.candidate_ids), 1)
        assert not hasattr(result, "cost")
        assert not hasattr(result, "noise")
        empty = runtime.optimization.published.population.empty_like(capacity=1)
        empty.append({})
        assert np.isnan(empty.get_array("f")).all()
        np.testing.assert_array_equal(empty.get_array("g"), np.zeros((1, 1)))
        np.testing.assert_array_equal(empty.get_array("cv"), np.zeros(1))
        np.testing.assert_array_equal(
            empty.get_array("id"), np.array([-1], dtype=np.int64)
        )
        np.testing.assert_array_equal(
            empty.get_array("objective_source"), np.array([255], dtype=np.uint8)
        )
    finally:
        runtime.close()
    evaluation = EvaluationResult(
        np.array([[1.0]]),
        np.zeros((1, 1)),
        np.zeros(1),
        candidate_ids=np.array([1], dtype=np.int64),
        cost=np.array([2.5]),
        noise=np.array([[0.25]]),
    )
    np.testing.assert_array_equal(evaluation.cost, [2.5])
    np.testing.assert_array_equal(evaluation.noise, [[0.25]])


def test_dense_view_accepts_unknown_and_rejects_failed_status() -> None:
    schema = ObservationSchema(objective_count=2)
    ids = np.array([1], dtype=np.int64)
    f = np.array([[1.0, 2.0]])
    g = np.empty((1, 0), dtype=np.float64)
    complete = ObservationBatch.from_dense(
        schema, ids, f, g, source="unknown", status=OK
    )
    assert complete.records.column("source").tolist() == ["unknown"] * 2
    np.testing.assert_array_equal(complete.f, f)
    failed = ObservationBatch.from_dense(
        schema, ids, f, g, source=TRUE, status="failed"
    )
    with pytest.raises(ValidationError, match="statuses"):
        _ = failed.f
