"""Tests for execution history recording."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from saealib import (
    Problem,
    maximize,
    minimize,
)
from saealib.context import EvaluationPlanState, OptimizationState
from saealib.exceptions import ValidationError
from saealib.execution import (
    EvaluationErrorInfo,
    EvaluationHandle,
    EvaluationRequest,
    EvaluationResult,
    EvaluationStatus,
    EvaluationUpdate,
    Evaluator,
    SerialEvaluator,
)
from saealib.execution.history import (
    History,
    record_evaluations,
    record_generation,
)
from saealib.policies.evaluation import EvaluateAll
from saealib.population import Archive, ParetoArchive, Population, PopulationAttribute
from saealib.population.population import OBJECTIVE_SOURCE_COLUMN
from saealib.problem import (
    InequalityConstraint,
)
from saealib.space import ObjectSpace
from saealib.space.representation import RepresentationSpec

TRUE_SOURCE = 0
SURROGATE_SOURCE = 1


def _problem(n_obj: int = 1) -> Problem:
    if n_obj == 1:

        def func(x: np.ndarray) -> np.ndarray:
            return np.array([np.sum(np.asarray(x) ** 2)])
    else:

        def func(x: np.ndarray) -> np.ndarray:
            values = np.asarray(x)
            return np.array([np.sum(values**2), np.sum((values - 0.5) ** 2)])

    return Problem(
        func=func,
        dim=2,
        n_obj=n_obj,
        direction=np.full(n_obj, -1.0),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
    )


def _constrained_problem() -> Problem:
    return Problem(
        func=lambda x: np.array([np.sum(np.asarray(x) ** 2)]),
        dim=2,
        n_obj=1,
        direction=np.full(1, -1.0),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
        constraints=[InequalityConstraint(lambda x: 0.5 - x[0])],
    )


def _observe(
    state: OptimizationState, update: EvaluationUpdate, attempt: int = 0
) -> None:
    """Mirror a stage/scheduler sink write against ``state.history``."""
    history = state.history
    assert history is not None
    history._observe_evaluation(update, attempt)


class _FailingEvaluator(Evaluator):
    """Fail every submitted batch for the failed-update history test."""

    def __init__(self) -> None:
        self._request_candidate_ids: dict[int, np.ndarray] = {}

    def evaluate_batch(self, x: Any, problem: Problem) -> EvaluationResult:
        raise RuntimeError("expected test evaluation failure")

    def submit(self, request: Any, problem: Problem) -> Any:
        self._request_candidate_ids[int(request.request_id)] = np.array(
            request.candidate_ids, dtype=np.int64, copy=True
        )
        return super().submit(request, problem)

    def collect(self, handle: Any, *, wait: bool = True) -> list[EvaluationUpdate]:
        updates = super().collect(handle, wait=wait)
        return [
            EvaluationUpdate(
                request_id=update.request_id,
                status=update.status,
                candidate_ids=self._request_candidate_ids[int(update.request_id)],
                result=update.result,
                error=update.error,
                sequence=update.sequence,
            )
            for update in updates
        ]


_ALL_HISTORY_CHANNELS = [
    "summary",
    "front",
    "population",
    "surrogate_accuracy",
    "decision_candidates",
    "evaluation",
]


def _empty_state(n_obj: int = 1, problem: Problem | None = None) -> OptimizationState:
    problem = _problem(n_obj) if problem is None else problem
    attrs = [
        PopulationAttribute("x", np.float64, (2,), np.nan),
        PopulationAttribute("f", np.float64, (n_obj,), np.nan),
        PopulationAttribute("g", np.float64, (0,), 0.0),
        PopulationAttribute("cv", np.float64, (), 0.0),
        PopulationAttribute("id", np.int64, (), -1),
    ]
    return OptimizationState(
        problem=problem,
        population=Population(attrs, 1),
        archive=Archive(attrs, 1),
        pareto_archive=ParetoArchive(attrs, 1, direction=problem.direction),
        rng=np.random.default_rng(0),
        history=History(),
    )


def test_summary_records_initial_state_and_one_row_per_generation() -> None:
    result = minimize(_problem(), max_fe=13, pop_size=3, seed=7, verbose=False)
    assert result.history is not None
    summary = result.history.channel("summary")

    np.testing.assert_array_equal(summary["gen"][0], 0)
    np.testing.assert_array_equal(summary["fe"][0], 10)
    assert np.all(np.diff(summary["fe"]) >= 0)
    assert len(summary["gen"]) == result.gen + 1


def test_evaluation_history_deduplicates_request_and_sequence() -> None:
    candidate_ids = np.array([101], dtype=np.int64)
    update = EvaluationUpdate(
        request_id=np.int64(17),
        status=EvaluationStatus.COMPLETED,
        candidate_ids=candidate_ids,
        result=EvaluationResult(
            f=np.array([[1.0]], dtype=np.float64),
            g=np.empty((1, 0), dtype=np.float64),
            cv=np.array([0.0], dtype=np.float64),
            candidate_ids=candidate_ids,
        ),
        sequence=3,
    )
    state = _empty_state().replace(history=History(["evaluation"]))
    _observe(state, update, 0)

    record_evaluations(state)
    record_evaluations(state)

    assert state.history is not None
    channel = state.history.channel("evaluation")
    assert len(channel["request_id"]) == 1
    assert list(zip(channel["request_id"], channel["sequence"], strict=True)) == [
        (17, 3)
    ]


def test_resumed_in_flight_evaluation_has_unknown_origin(tmp_path: Path) -> None:
    state = _empty_state().replace(
        history=History(["evaluation"]), decision_count=7, gen=3
    )
    state.population._extend_internal(
        {
            "x": np.zeros((1, 2)),
            "f": np.zeros((1, 1)),
            "g": np.zeros((1, 0)),
            "cv": np.zeros(1),
            "id": np.array([301], dtype=np.int64),
        },
        preserve_ids=True,
    )
    plan = EvaluateAll().plan(state.population, None, ctx=state)
    request = plan.requests[0]
    checkpoint_state = state.replace(
        evaluation_plan=plan,
        evaluation_plan_state=EvaluationPlanState(submitted=(int(request.request_id),)),
        evaluation_plan_updates={},
    )
    path = tmp_path / "in_flight_evaluation.npz"
    checkpoint_state.save(path)

    resumed = OptimizationState.load(path, state.problem)
    assert resumed.data["resumed"] is True
    candidate_ids = np.array(request.candidate_ids, dtype=np.int64, copy=True)
    update = EvaluationUpdate(
        request_id=request.request_id,
        status=EvaluationStatus.COMPLETED,
        candidate_ids=candidate_ids,
        result=EvaluationResult(
            f=np.zeros((1, 1), dtype=np.float64),
            g=np.empty((1, 0), dtype=np.float64),
            cv=np.zeros(1, dtype=np.float64),
            candidate_ids=candidate_ids,
        ),
        sequence=0,
    )
    _observe(resumed, update, 0)
    record_evaluations(resumed)

    assert resumed.history is not None
    channel = resumed.history.channel("evaluation")
    np.testing.assert_array_equal(channel["origin_decision_count"], [-1])


def test_failed_evaluator_keeps_nan_evaluation_record() -> None:
    state = _empty_state().replace(history=History(["evaluation"]))
    request = EvaluationRequest(
        request_id=np.int64(23),
        candidate_ids=np.array([201, 202], dtype=np.int64),
        payload=np.zeros((2, 2), dtype=np.float64),
    )
    evaluator = _FailingEvaluator()
    handle = evaluator.submit(request, state.problem)
    updates = evaluator.collect(handle)

    assert len(updates) == 1
    assert updates[0].status is EvaluationStatus.FAILED
    _observe(state, updates[0], 0)
    record_evaluations(state)

    assert state.history is not None
    channel = state.history.channel("evaluation")
    assert channel["status_code"].tolist() == [4]
    assert channel["size"].tolist() == [2]
    for column in ("f", "cv", "cost"):
        blocks = state.history.blocks("evaluation", column)
        assert len(blocks) == 1
        assert blocks[0].shape[0] == 2
        assert np.all(np.isnan(blocks[0]))


def test_failed_evaluation_records_nan_g_and_noise() -> None:
    state = _empty_state().replace(
        history=History(["evaluation"]), problem=_constrained_problem()
    )
    request = EvaluationRequest(
        request_id=np.int64(23),
        candidate_ids=np.array([201, 202], dtype=np.int64),
        payload=np.zeros((2, 2), dtype=np.float64),
    )
    evaluator = _FailingEvaluator()
    handle = evaluator.submit(request, state.problem)
    updates = evaluator.collect(handle)

    assert updates[0].status is EvaluationStatus.FAILED
    _observe(state, updates[0], 0)
    record_evaluations(state)

    assert state.history is not None
    g_blocks = state.history.blocks("evaluation", "g")
    noise_blocks = state.history.blocks("evaluation", "noise")
    assert len(g_blocks) == 1
    assert len(noise_blocks) == 1
    assert g_blocks[0].shape == (2, state.problem.n_constraints)
    assert noise_blocks[0].shape == (2, state.problem.n_obj)
    assert np.all(np.isnan(g_blocks[0]))
    assert np.all(np.isnan(noise_blocks[0]))


def test_history_views_are_read_only_and_column_dtypes_are_fixed() -> None:
    history = History()
    history.append(
        "summary",
        gen=0,
        fe=4,
        decision_count=1,
        front_size=2,
        f_min_0=1.0,
        f_max_0=2.0,
    )
    history.append(
        "summary",
        gen=1,
        fe=5,
        decision_count=2,
        front_size=2,
        f_min_0=0.5,
        f_max_0=1.5,
    )
    summary = history.channel("summary")

    for name, values in summary.items():
        assert not values.flags.writeable
        expected = (
            np.int64
            if name in {"gen", "fe", "decision_count", "front_size"}
            else np.float64
        )
        assert values.dtype == expected
    with pytest.raises(ValidationError):
        history.append("summary", gen=2)


def test_empty_archive_and_population_record_nan_summary_values() -> None:
    state = _empty_state()
    record_generation(state)
    assert state.history is not None
    summary = state.history.channel("summary")

    assert summary["front_size"][0] == 0
    assert np.isnan(summary["f_min_0"][0])
    assert np.isnan(summary["f_max_0"][0])
    assert np.isnan(summary["best_f"][0])
    assert np.isnan(summary["feasible_ratio"][0])
    assert np.isnan(summary["min_cv"][0])


def test_feasible_ratio_uses_the_constraint_definition() -> None:
    from saealib import EqualityConstraint

    problem = Problem(
        func=lambda x: np.array([np.sum(np.asarray(x) ** 2)]),
        dim=2,
        n_obj=2,
        direction=np.full(2, -1.0),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
        constraints=[
            InequalityConstraint(lambda x: float(x[0]) - 0.5),
            EqualityConstraint(lambda x: float(x[1]), tolerance=1e-4),
        ],
    )
    attrs = [
        PopulationAttribute("x", np.float64, (2,), np.nan),
        PopulationAttribute("f", np.float64, (2,), np.nan),
        PopulationAttribute("g", np.float64, (2,), 0.0),
        PopulationAttribute("cv", np.float64, (), 0.0),
        PopulationAttribute("id", np.int64, (), -1),
    ]
    state = OptimizationState(
        problem=problem,
        population=Population(attrs, 1),
        archive=Archive(attrs, 1),
        pareto_archive=ParetoArchive(attrs, 1, direction=problem.direction),
        rng=np.random.default_rng(0),
        history=History(),
    )
    state.population.extend(
        {
            "x": np.zeros((4, 2)),
            "f": np.zeros((4, 2)),
            "g": np.array(
                [
                    [0.0, 0.0],
                    [0.1, 1e-4],
                    [-0.2, 9e-5],
                    [-0.2, 2e-4],
                ]
            ),
            "cv": np.array([0.0, 0.0, 0.5, 0.0]),
            "id": np.array([-1, -1, -1, -1]),
        }
    )
    record_generation(state)
    assert state.history is not None
    summary = state.history.channel("summary")

    assert summary["feasible_ratio"][0] == pytest.approx(0.5)


def _state_with_objective_source(problem: Problem) -> OptimizationState:
    attrs = [
        PopulationAttribute("x", np.float64, (2,), np.nan),
        PopulationAttribute("f", np.float64, (1,), np.nan),
        PopulationAttribute("g", np.float64, (1,), 0.0),
        PopulationAttribute("cv", np.float64, (), 0.0),
        PopulationAttribute("id", np.int64, (), -1),
        PopulationAttribute(OBJECTIVE_SOURCE_COLUMN, np.uint8, (), TRUE_SOURCE),
    ]
    return OptimizationState(
        problem=problem,
        population=Population(attrs, 1),
        archive=Archive(attrs, 1),
        pareto_archive=ParetoArchive(attrs, 1, direction=problem.direction),
        rng=np.random.default_rng(0),
        history=History(),
    )


def test_feasible_ratio_ignores_predicted_population_rows() -> None:
    state = _state_with_objective_source(_constrained_problem())
    state.population.extend(
        {
            "x": np.array([[0.1, 0.0], [0.2, 0.0], [0.9, 0.0], [0.8, 0.0]]),
            "f": np.zeros((4, 1)),
            "g": np.array([[0.0], [0.0], [0.3], [0.1]]),
            "cv": np.array([0.0, 0.0, 0.3, 0.1]),
            "id": np.full(4, -1),
            OBJECTIVE_SOURCE_COLUMN: np.array(
                [SURROGATE_SOURCE, SURROGATE_SOURCE, TRUE_SOURCE, TRUE_SOURCE],
                dtype=np.uint8,
            ),
        }
    )

    record_generation(state)
    assert state.history is not None
    summary = state.history.channel("summary")

    assert summary["feasible_ratio"][0] == pytest.approx(0.0)
    assert summary["min_cv"][0] == pytest.approx(0.1)


def test_feasible_ratio_counts_every_population_row_marked_truly_evaluated() -> None:
    state = _state_with_objective_source(_constrained_problem())
    state.population.extend(
        {
            "x": np.array([[0.1, 0.0], [0.2, 0.0], [0.9, 0.0], [0.8, 0.0]]),
            "f": np.zeros((4, 1)),
            "g": np.array([[0.3], [0.1], [-0.4], [-0.3]]),
            "cv": np.array([0.3, 0.1, 0.0, 0.0]),
            "id": np.full(4, -1),
            OBJECTIVE_SOURCE_COLUMN: np.full(4, TRUE_SOURCE, dtype=np.uint8),
        }
    )

    record_generation(state)
    assert state.history is not None
    summary = state.history.channel("summary")

    assert summary["feasible_ratio"][0] == pytest.approx(0.5)
    assert summary["min_cv"][0] == pytest.approx(0.0)


def test_summary_reports_nan_when_no_population_row_is_truly_evaluated() -> None:
    state = _state_with_objective_source(_constrained_problem())
    state.population.extend(
        {
            "x": np.array([[0.1, 0.0], [0.2, 0.0]]),
            "f": np.zeros((2, 1)),
            "g": np.zeros((2, 1)),
            "cv": np.zeros(2),
            "id": np.full(2, -1),
            OBJECTIVE_SOURCE_COLUMN: np.full(2, SURROGATE_SOURCE, dtype=np.uint8),
        }
    )

    record_generation(state)
    assert state.history is not None
    summary = state.history.channel("summary")

    assert np.isnan(summary["feasible_ratio"][0])
    assert np.isnan(summary["min_cv"][0])


def test_multiobjective_summary_has_each_objective_column() -> None:
    result = minimize(_problem(2), max_fe=13, pop_size=3, seed=7, verbose=False)
    assert result.history is not None
    summary = result.history.channel("summary")

    for index in range(2):
        assert f"f_min_{index}" in summary
        assert f"f_max_{index}" in summary
    assert np.all(np.isnan(summary["best_f"]))


@pytest.mark.parametrize("run", [minimize, maximize], ids=["minimize", "maximize"])
def test_singleobjective_summary_best_f_matches_result(run) -> None:
    result = run(_problem(), max_fe=13, pop_size=3, seed=7, verbose=False)
    assert result.history is not None
    best_f = result.history.channel("summary")["best_f"]

    assert best_f.dtype == np.float64
    assert best_f[-1] == pytest.approx(float(result.f[0]))


def test_summary_best_f_uses_archive_selection_for_equal_infeasible_cv() -> None:
    state = _empty_state()
    state.archive.extend(
        {
            "x": np.zeros((2, 2)),
            "f": np.array([[1.0], [3.0]]),
            "g": np.zeros((2, 0)),
            "cv": np.array([1.0, 1.0]),
            "id": np.array([-1, -1]),
        }
    )
    state.pareto_archive.extend(
        {
            "x": np.zeros((1, 2)),
            "f": np.array([[2.0]]),
            "g": np.zeros((1, 0)),
            "cv": np.array([1.0]),
            "id": np.array([-1]),
        }
    )

    record_generation(state)

    assert state.history is not None
    summary = state.history.channel("summary")
    best_idx = state.comparator.sort_population(state.archive)[0]
    assert summary["best_f"][0] == pytest.approx(float(state.archive.f[best_idx, 0]))
    assert summary["best_f"][0] not in {
        summary["f_min_0"][0],
        summary["f_max_0"][0],
    }


def test_empty_front_is_recorded_with_objective_width() -> None:
    state = _empty_state(2)
    state.history = History(["summary", "front"])
    record_generation(state)

    assert state.history is not None
    blocks = state.history.blocks("front", "f")
    assert len(blocks) == 1
    assert blocks[0].shape == (0, 2)


def test_front_block_is_a_snapshot() -> None:
    state = _empty_state(2)
    state.history = History(["front"])
    state.pareto_archive.add(
        x=np.array([0.0, 0.0]),
        f=np.array([1.0, 2.0]),
        g=np.empty(0),
        cv=0.0,
        id=1,
    )
    record_generation(state)
    first = state.history.blocks("front", "f")[0].copy()

    state.pareto_archive.add(
        x=np.array([1.0, 1.0]),
        f=np.array([0.5, 2.5]),
        g=np.empty(0),
        cv=0.0,
        id=2,
    )
    record_generation(state)

    np.testing.assert_array_equal(state.history.blocks("front", "f")[0], first)


def test_typed_blocks_preserve_dtype_and_checkpoint_roundtrip(
    tmp_path: Path,
) -> None:
    history = History(["front"])
    history.append_block(
        "front",
        {
            "float_values": np.array([[1.5]], dtype=np.float32),
            "integer_values": np.array([[2]], dtype=np.int32),
            "boolean_values": np.array([[True]], dtype=bool),
        },
    )
    history.append_block(
        "front",
        {
            "float_values": np.array([[2.5]], dtype=np.float64),
            "integer_values": np.array([[7]], dtype=np.int64),
            "boolean_values": np.array([[False]], dtype=bool),
        },
    )

    assert history.blocks("front", "float_values")[0].dtype == np.float64
    assert history.blocks("front", "integer_values")[0].dtype == np.int64
    assert history.blocks("front", "boolean_values")[0].dtype == bool

    state = _empty_state().replace(history=history)
    path = tmp_path / "typed_blocks.npz"
    state.save(path)
    restored = OptimizationState.load(path, state.problem)

    assert state.history is not None
    assert restored.history is not None
    for column in ("float_values", "integer_values", "boolean_values"):
        expected = state.history.blocks("front", column)
        actual = restored.history.blocks("front", column)
        for expected_block, actual_block in zip(expected, actual):
            np.testing.assert_array_equal(actual_block, expected_block)
            assert actual_block.dtype == expected_block.dtype


def test_int64_block_above_float_precision_roundtrips_exactly(tmp_path: Path) -> None:
    value = 2**53 + 1
    history = History(["front"])
    history.append_block("front", {"f": np.array([[value]], dtype=np.int64)})
    state = _empty_state().replace(history=history)
    path = tmp_path / "int64_block.npz"
    state.save(path)
    restored = OptimizationState.load(path, state.problem)

    assert restored.history is not None
    block = restored.history.blocks("front", "f")[0]
    assert block.dtype == np.int64
    assert int(block[0, 0]) == value


def test_block_dtype_categories_are_fixed_and_object_arrays_rejected() -> None:
    history = History(["front"])
    history.append_block("front", {"values": np.array([[1]], dtype=np.int32)})
    history.append_block("front", {"values": np.array([[2]], dtype=np.uint64)})

    assert all(block.dtype == np.int64 for block in history.blocks("front", "values"))
    with pytest.raises(ValidationError):
        history.append_block("front", {"values": np.array([[1.0]], dtype=np.float64)})

    object_history = History(["front"])
    with pytest.raises(ValidationError):
        object_history.append_block("front", {"values": np.array([[1]], dtype=object)})


def test_population_without_dense_view_records_only_objectives() -> None:
    space = ObjectSpace(RepresentationSpec(kind="permutation"))
    problem = Problem(
        func=lambda _: np.array([0.0]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        space=space,
    )
    state = _empty_state().replace(problem=problem, history=History(["population"]))
    state.population.extend(
        {
            "x": np.array([[0.0, 1.0]]),
            "f": np.array([[2.0]]),
            "g": np.zeros((1, 0)),
            "cv": np.zeros(1),
        }
    )

    record_generation(state)

    assert state.history is not None
    assert state.history.blocks("population", "f")[0].shape == (1, 1)
    with pytest.raises(ValidationError):
        state.history.blocks("population", "x")


def test_population_block_is_a_snapshot() -> None:
    state = _empty_state()
    state.history = History(["population"])
    state.population.extend(
        {
            "x": np.array([[0.0, 1.0]]),
            "f": np.array([[2.0]]),
            "g": np.zeros((1, 0)),
            "cv": np.zeros(1),
        }
    )
    record_generation(state)
    assert state.history is not None
    first_f = state.history.blocks("population", "f")[0].copy()
    first_x = state.history.blocks("population", "x")[0].copy()

    state.population.update_rows(np.array([0]), {"f": np.array([[8.0]])})
    state.population.update_array("x", np.array([[1.0, 2.0]]))

    np.testing.assert_array_equal(state.history.blocks("population", "f")[0], first_f)
    np.testing.assert_array_equal(state.history.blocks("population", "x")[0], first_x)


def test_record_generation_does_not_record_surrogate_accuracy() -> None:
    state = _empty_state().replace(history=History(["surrogate_accuracy"]))

    record_generation(state)

    assert state.history is not None
    assert state.history.channel("surrogate_accuracy") == {}
    with pytest.raises(ValidationError):
        state.history.blocks("surrogate_accuracy", "predicted")
    with pytest.raises(ValidationError):
        state.history.blocks("surrogate_accuracy", "true")


def test_evaluation_history_records_distinct_status_for_same_request_sequence() -> None:
    candidate_ids = np.array([101], dtype=np.int64)

    def make_update(status: EvaluationStatus) -> EvaluationUpdate:
        return EvaluationUpdate(
            request_id=np.int64(17),
            status=status,
            candidate_ids=candidate_ids,
            result=(
                None
                if status is EvaluationStatus.FAILED
                else EvaluationResult(
                    f=np.array([[1.0]], dtype=np.float64),
                    g=np.empty((1, 0), dtype=np.float64),
                    cv=np.array([0.0], dtype=np.float64),
                    candidate_ids=candidate_ids,
                )
            ),
            sequence=0,
        )

    state = _empty_state().replace(history=History(["evaluation"]))
    _observe(state, make_update(EvaluationStatus.FAILED), 0)
    _observe(state, make_update(EvaluationStatus.COMPLETED), 0)
    record_evaluations(state)

    assert state.history is not None
    channel = state.history.channel("evaluation")
    assert len(channel["request_id"]) == 2
    recorded = set(
        zip(
            channel["request_id"],
            channel["sequence"],
            channel["status_code"],
            strict=True,
        )
    )
    assert recorded == {(17, 0, 4), (17, 0, 3)}


class _PartialRetryEvaluator(Evaluator):
    """Deliver a PARTIAL then fail on attempt 0, complete on retry.

    Mirrors the evaluator used by the async workflow integration tests so the
    PARTIAL-on-first-attempt behavior can be exercised through a full run.
    """

    def __init__(self) -> None:
        self.attempts = 0
        self.acks: list[tuple[int, int]] = []
        self.collected: list[tuple[int, list[int]]] = []

    def evaluate_batch(self, x: Any, problem: Problem) -> EvaluationResult:
        return SerialEvaluator().evaluate_batch(x, problem)

    def submit(self, request: Any, problem: Problem) -> EvaluationHandle:
        handle = EvaluationHandle(
            request.request_id,
            EvaluationStatus.PENDING,
            backend_token=(request, problem, self.attempts),
        )
        self.attempts += 1
        return handle

    def collect(
        self, handle: EvaluationHandle, *, wait: bool = True
    ) -> list[EvaluationUpdate]:
        request, problem, attempt = handle.backend_token
        self.collected.append((attempt, list(request.candidate_ids)))
        if handle._acknowledged_sequence >= 0:
            return []
        if attempt == 0:
            first = SerialEvaluator().evaluate_batch(request.x[:1], problem)
            first.candidate_ids = request.candidate_ids[:1]
            first.__post_init__()
            handle._delivered_sequence = 1
            return [
                EvaluationUpdate(
                    request.request_id,
                    EvaluationStatus.PARTIAL,
                    request.candidate_ids[:1],
                    first,
                    sequence=0,
                ),
                EvaluationUpdate(
                    request.request_id,
                    EvaluationStatus.FAILED,
                    np.empty(0, dtype=np.int64),
                    error=EvaluationErrorInfo("backend", "partial failure"),
                    sequence=1,
                ),
            ]
        result = SerialEvaluator().evaluate_batch(request.x, problem)
        result.candidate_ids = request.candidate_ids
        result.__post_init__()
        handle._delivered_sequence = 0
        return [
            EvaluationUpdate(
                request.request_id,
                EvaluationStatus.COMPLETED,
                request.candidate_ids,
                result,
                sequence=0,
            )
        ]

    def acknowledge(self, handle: EvaluationHandle, sequence: int) -> None:
        self.acks.append((handle.backend_token[2], sequence))
        handle._acknowledged_sequence = sequence


def test_partial_retry_records_partial_and_completed_rows() -> None:
    evaluator = _PartialRetryEvaluator()
    problem = _problem()
    request = EvaluationRequest(
        np.int64(0),
        np.array([10, 11], dtype=np.int64),
        np.array([[0.2, 0.1], [0.1, 0.2]], dtype=np.float64),
    )
    handle = evaluator.submit(request, problem)
    first_updates = list(evaluator.collect(handle, wait=True))
    handle2 = evaluator.submit(request, problem)
    second_updates = list(evaluator.collect(handle2, wait=True))
    updates = first_updates + second_updates
    state = _empty_state().replace(history=History(["evaluation"]))
    for _u in updates:
        _observe(state, _u, 0)
    record_evaluations(state)
    assert state.history is not None
    channel = state.history.channel("evaluation")
    recorded = set(
        zip(
            channel["request_id"],
            channel["sequence"],
            channel["status_code"],
            strict=True,
        )
    )
    assert (0, 0, 2) in recorded and (0, 0, 3) in recorded


def test_partial_update_without_result_is_not_recorded() -> None:
    candidate_ids = np.array([101], dtype=np.int64)
    update = EvaluationUpdate(
        request_id=np.int64(17),
        status=EvaluationStatus.PARTIAL,
        candidate_ids=candidate_ids,
        result=None,
        sequence=0,
    )
    state = _empty_state().replace(history=History(["evaluation"]))
    _observe(state, update, 0)
    record_evaluations(state)
    assert state.history is not None
    channel = state.history.channel("evaluation")
    assert len(channel.get("request_id", [])) == 0


def test_disabled_front_has_no_block_column() -> None:
    history = History()
    with pytest.raises(ValidationError):
        history.blocks("front", "f")


def test_retry_records_partial_attempts_as_distinct_rows() -> None:
    # A retry reuses the request ID and restarts the update sequence at 0, so
    # only the attempt separates the two PARTIALs.
    update_a0 = EvaluationUpdate(
        np.int64(0),
        EvaluationStatus.PARTIAL,
        np.array([10], dtype=np.int64),
        EvaluationResult(
            f=np.array([[1.0]]),
            g=np.empty((1, 0), dtype=np.float64),
            cv=np.zeros(1),
            candidate_ids=np.array([10], dtype=np.int64),
        ),
        sequence=0,
    )
    update_a1 = EvaluationUpdate(
        np.int64(0),
        EvaluationStatus.PARTIAL,
        np.array([11], dtype=np.int64),
        EvaluationResult(
            f=np.array([[2.0]]),
            g=np.empty((1, 0), dtype=np.float64),
            cv=np.zeros(1),
            candidate_ids=np.array([11], dtype=np.int64),
        ),
        sequence=0,
    )
    state = _empty_state().replace(history=History(["evaluation"]))
    _observe(state, update_a0, 0)
    _observe(state, update_a1, 1)
    record_evaluations(state)
    assert state.history is not None
    channel = state.history.channel("evaluation")
    partials = {
        (int(r), int(s), int(a))
        for r, s, st, a in zip(
            channel["request_id"],
            channel["sequence"],
            channel["status_code"],
            channel["attempt"],
        )
        if int(st) == 2
    }
    assert (0, 0, 0) in partials
    assert (0, 0, 1) in partials


def test_minimize_records_specified_history_channels() -> None:
    result = minimize(
        _problem(),
        max_fe=13,
        pop_size=3,
        seed=7,
        history_channels=["evaluation", "summary"],
        verbose=False,
    )
    assert result.history is not None
    assert "evaluation" in result.history.enabled
    assert "summary" in result.history.enabled
    assert result.history.channel("evaluation")["request_id"].shape[0] >= 1
