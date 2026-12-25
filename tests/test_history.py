"""Tests for execution history recording."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
from _algorithm_boundary import StandaloneState

from saealib import (
    Problem,
    maximize,
    minimize,
)
from saealib.exceptions import ValidationError
from saealib.execution.history import (
    History,
    _front_blocks,
    _generation_summary,
    _population_blocks,
)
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


_ALL_HISTORY_CHANNELS = [
    "summary",
    "front",
    "population",
    "surrogate_accuracy",
    "decision_candidates",
    "evaluation",
]


def _empty_state(n_obj: int = 1, problem: Problem | None = None) -> StandaloneState:
    problem = _problem(n_obj) if problem is None else problem
    attrs = [
        PopulationAttribute("x", np.float64, (2,), np.nan),
        PopulationAttribute("f", np.float64, (n_obj,), np.nan),
        PopulationAttribute("g", np.float64, (0,), 0.0),
        PopulationAttribute("cv", np.float64, (), 0.0),
        PopulationAttribute("id", np.int64, (), -1),
    ]
    return StandaloneState(
        problem=problem,
        population=Population(attrs, 1),
        archive=Archive(attrs, 1),
        pareto_archive=ParetoArchive(attrs, 1, direction=problem.direction),
        rng=np.random.default_rng(0),
        history=History(),
    )


def _summary(state: StandaloneState) -> dict[str, float | int]:
    return _generation_summary(
        state.problem,
        state.population,
        state.archive,
        state.pareto_archive,
    )


def test_summary_records_initial_state_and_one_row_per_generation() -> None:
    result = minimize(_problem(), max_fe=13, pop_size=3, seed=7, verbose=False)
    assert result.history is not None
    summary = result.history.channel("summary")

    np.testing.assert_array_equal(summary["gen"][0], 0)
    np.testing.assert_array_equal(summary["fe"][0], 10)
    assert np.all(np.diff(summary["fe"]) >= 0)
    assert len(summary["gen"]) == result.gen + 1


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
    summary = _summary(state)

    assert summary["front_size"] == 0
    assert np.isnan(summary["f_min_0"])
    assert np.isnan(summary["f_max_0"])
    assert np.isnan(summary["best_f"])
    assert np.isnan(summary["feasible_ratio"])
    assert np.isnan(summary["min_cv"])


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
    state = StandaloneState(
        problem=problem,
        population=Population(attrs, 1),
        archive=Archive(attrs, 1),
        pareto_archive=ParetoArchive(attrs, 1, direction=problem.direction),
        rng=np.random.default_rng(0),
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
    summary = _summary(state)

    assert summary["feasible_ratio"] == pytest.approx(0.5)


def _state_with_objective_source(problem: Problem) -> StandaloneState:
    attrs = [
        PopulationAttribute("x", np.float64, (2,), np.nan),
        PopulationAttribute("f", np.float64, (1,), np.nan),
        PopulationAttribute("g", np.float64, (1,), 0.0),
        PopulationAttribute("cv", np.float64, (), 0.0),
        PopulationAttribute("id", np.int64, (), -1),
        PopulationAttribute(OBJECTIVE_SOURCE_COLUMN, np.uint8, (), TRUE_SOURCE),
    ]
    return StandaloneState(
        problem=problem,
        population=Population(attrs, 1),
        archive=Archive(attrs, 1),
        pareto_archive=ParetoArchive(attrs, 1, direction=problem.direction),
        rng=np.random.default_rng(0),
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

    summary = _summary(state)

    assert summary["feasible_ratio"] == pytest.approx(0.0)
    assert summary["min_cv"] == pytest.approx(0.1)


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

    summary = _summary(state)

    assert summary["feasible_ratio"] == pytest.approx(0.5)
    assert summary["min_cv"] == pytest.approx(0.0)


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

    summary = _summary(state)

    assert np.isnan(summary["feasible_ratio"])
    assert np.isnan(summary["min_cv"])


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


def test_summary_best_f_uses_best_feasible_row_not_lower_infeasible_objective() -> None:
    problem = _constrained_problem()
    attrs = [
        PopulationAttribute("x", np.float64, (2,), np.nan),
        PopulationAttribute("f", np.float64, (1,), np.nan),
        PopulationAttribute("g", np.float64, (1,), 0.0),
        PopulationAttribute("cv", np.float64, (), 0.0),
        PopulationAttribute("id", np.int64, (), -1),
    ]
    state = StandaloneState(
        problem=problem,
        population=Population(attrs, 1),
        archive=Archive(attrs, 1),
        pareto_archive=ParetoArchive(attrs, 1, direction=problem.direction),
        rng=np.random.default_rng(0),
    )
    state.archive.extend(
        {
            "x": np.array([[0.1, 0.0], [0.8, 0.0], [0.9, 0.0]]),
            "f": np.array([[0.01], [0.5], [1.0]]),
            "g": np.array([[0.4], [-0.3], [-0.4]]),
            "cv": np.array([0.4, 0.0, 0.0]),
            "id": np.array([-1, -1, -1]),
        }
    )
    summary = _summary(state)
    assert summary["best_f"] == pytest.approx(0.5)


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

    summary = _summary(state)
    best_idx = state.comparator.sort_population(state.archive)[0]
    assert summary["best_f"] == pytest.approx(float(state.archive.f[best_idx, 0]))
    assert summary["best_f"] not in {
        summary["f_min_0"],
        summary["f_max_0"],
    }


def test_empty_front_blocks_have_objective_width() -> None:
    state = _empty_state(2)
    blocks = _front_blocks(state.pareto_archive)
    assert blocks["f"].shape == (0, 2)


def test_front_block_is_a_snapshot() -> None:
    state = _empty_state(2)
    state.pareto_archive.add(
        x=np.array([0.0, 0.0]),
        f=np.array([1.0, 2.0]),
        g=np.empty(0),
        cv=0.0,
        id=1,
    )
    first = _front_blocks(state.pareto_archive)["f"].copy()

    state.pareto_archive.add(
        x=np.array([1.0, 1.0]),
        f=np.array([0.5, 2.5]),
        g=np.empty(0),
        cv=0.0,
        id=2,
    )
    second = _front_blocks(state.pareto_archive)["f"]

    np.testing.assert_array_equal(first, [[1.0, 2.0]])
    np.testing.assert_array_equal(second, [[1.0, 2.0], [0.5, 2.5]])


def test_typed_blocks_preserve_dtype_and_pickle_roundtrip() -> None:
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

    restored = pickle.loads(pickle.dumps(history))
    for column in ("float_values", "integer_values", "boolean_values"):
        expected = history.blocks("front", column)
        actual = restored.blocks("front", column)
        for expected_block, actual_block in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(actual_block, expected_block)
            assert actual_block.dtype == expected_block.dtype


def test_int64_block_above_float_precision_roundtrips_exactly() -> None:
    value = 2**53 + 1
    history = History(["front"])
    history.append_block("front", {"f": np.array([[value]], dtype=np.int64)})
    restored = pickle.loads(pickle.dumps(history))

    block = restored.blocks("front", "f")[0]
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


def test_population_blocks_without_dense_view_keep_only_objectives() -> None:
    space = ObjectSpace(RepresentationSpec(kind="permutation"))
    problem = Problem(
        func=lambda _: np.array([0.0]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        space=space,
    )
    state = _empty_state().replace(problem=problem)
    state.population.extend(
        {
            "x": np.array([[0.0, 1.0]]),
            "f": np.array([[2.0]]),
            "g": np.zeros((1, 0)),
            "cv": np.zeros(1),
        }
    )

    blocks = _population_blocks(state.problem, state.population)

    assert blocks["f"].shape == (1, 1)
    assert set(blocks) == {"f"}


def test_population_block_is_a_snapshot() -> None:
    state = _empty_state()
    state.population.extend(
        {
            "x": np.array([[0.0, 1.0]]),
            "f": np.array([[2.0]]),
            "g": np.zeros((1, 0)),
            "cv": np.zeros(1),
        }
    )
    first_f = _population_blocks(state.problem, state.population)["f"].copy()
    first_x = _population_blocks(state.problem, state.population)["x"].copy()

    state.population.update_rows(np.array([0]), {"f": np.array([[8.0]])})
    state.population.update_array("x", np.array([[1.0, 2.0]]))
    second = _population_blocks(state.problem, state.population)

    np.testing.assert_array_equal(first_f, [[2.0]])
    np.testing.assert_array_equal(first_x, [[0.0, 1.0]])
    np.testing.assert_array_equal(second["f"], [[8.0]])
    np.testing.assert_array_equal(second["x"], [[1.0, 2.0]])


def test_disabled_front_has_no_block_column() -> None:
    history = History()
    with pytest.raises(ValidationError):
        history.blocks("front", "f")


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


def test_summary_leaves_out_population_rows_without_value() -> None:
    state = _empty_state()
    state.population.extend(
        {
            "x": np.zeros((2, 2)),
            "f": np.array([[1.0], [np.nan]]),
            "g": np.empty((2, 0)),
            "cv": np.array([0.5, 0.25]),
            "id": np.array([-1, -1]),
        }
    )
    assert _summary(state)["min_cv"] == 0.5
