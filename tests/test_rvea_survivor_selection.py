"""Tests for reference-vector-guided RVEA survivor selection."""

from __future__ import annotations

import copy
import pickle
from typing import Any

import numpy as np
import pytest

from saealib import (
    ConfigurationError,
    Optimizer,
    Problem,
    max_fe,
    max_gen,
    standalone,
)
from saealib.algorithm import GA
from saealib.comparator import Pareto
from saealib.crossover import SBX
from saealib.exceptions import ValidationError
from saealib.initializer import LHS
from saealib.mutation import Polynomial
from saealib.parent_selection import Random
from saealib.population import Population, PopulationAttribute
from saealib.registry import build, get, to_spec
from saealib.strategy import Direct
from saealib.survivor_selection import RVEA, SurvivorSelection


def _population(f_values: Any, cv_values: Any = None) -> Population:
    values = np.asarray(f_values, dtype=float)
    n_rows, n_obj = values.shape
    attributes = [
        PopulationAttribute("x", np.float64, (2,)),
        PopulationAttribute("f", np.float64, (n_obj,)),
        PopulationAttribute("cv", np.float64, (), default=0.0),
        PopulationAttribute("id", np.int64, (), default=-1),
    ]
    population = Population(attributes, max(n_rows, 1))
    if n_rows:
        population._extend_internal(
            {
                "x": np.zeros((n_rows, 2), dtype=float),
                "f": values,
                "cv": (
                    np.zeros(n_rows, dtype=float)
                    if cv_values is None
                    else np.asarray(cv_values, dtype=float)
                ),
                "id": np.arange(n_rows, dtype=np.int64),
            },
            preserve_ids=True,
        )
    return population


def test_rvea_is_registered_survivor_selection_with_progress_read() -> None:
    assert get("survivor_selection.RVEA") is RVEA
    assert issubclass(RVEA, SurvivorSelection)
    assert RVEA.reads == ("progress.ratio",)
    selection = RVEA([[0.0, 1.0], [1.0, 0.0]], alpha=3.0)
    assert selection.alpha == 3.0
    np.testing.assert_array_equal(selection.reference_points, [[0.0, 1.0], [1.0, 0.0]])
    with pytest.raises(ValueError):
        selection.reference_points[0, 0] = 5.0


@pytest.mark.parametrize(
    "reference_points",
    [
        [],
        [[1.0, 0.0]],
        [1.0, 0.0],
        [[0.0, 0.0], [1.0, 0.0]],
        [[np.nan, 1.0], [1.0, 0.0]],
        [[np.inf, 1.0], [1.0, 0.0]],
        [[1.0, 0.0], [2.0, 0.0]],
        [[1.0, -1.0], [1.0, 1.0]],
        [[1.0, 0.0], [-1.0, 0.0]],
        [["a", "b"], ["c", "d"]],
    ],
)
def test_rvea_rejects_invalid_reference_points(reference_points) -> None:
    with pytest.raises(ValidationError):
        RVEA(reference_points)


@pytest.mark.parametrize(
    "reference_points",
    [
        [[1.0, 1.0], [1.0, 1.0]],
        [[1.0, 1.0], [2.0, 2.0]],
        [[1.0, 2.0], [3.0, 6.0]],
    ],
)
def test_rvea_rejects_proportional_non_axis_reference_directions(
    reference_points,
) -> None:
    with pytest.raises(ValidationError, match="duplicate"):
        RVEA(reference_points)


@pytest.mark.parametrize(
    "alpha", [0.0, -1.0, float("nan"), float("inf"), True, "2.0", None]
)
def test_rvea_rejects_invalid_alpha(alpha) -> None:
    with pytest.raises(ValidationError, match="alpha"):
        RVEA([[0.0, 1.0], [1.0, 0.0]], alpha=alpha)


def test_rvea_validates_alpha_on_assignment_after_construction() -> None:
    selection = RVEA([[0.0, 1.0], [1.0, 0.0]], alpha=2.0)
    for bad in (0.0, -1.0, float("nan"), float("inf"), True, "2.0", None):
        with pytest.raises(ValidationError, match="alpha"):
            selection.alpha = bad
    assert selection.alpha == 2.0
    selection.alpha = 3.5
    assert selection.alpha == 3.5


def test_rvea_rejects_negative_reference_point_coordinates() -> None:
    for reference_points in (
        [[1.0, -1.0], [1.0, 1.0]],
        [[1.0, 0.0], [-1.0, 0.0]],
    ):
        with pytest.raises(ValidationError, match="nonnegative"):
            RVEA(reference_points)


def test_rvea_algorithm5_prefers_feasible_candidate_in_each_niche() -> None:
    selection = RVEA([[1.0, 0.0], [0.0, 1.0]], alpha=2.0)
    pool = _population(
        [[0.2, 0.0], [2.0, 0.0], [0.0, 0.3]],
        cv_values=[1.0, 0.0, 1.0],
    )
    assert selection.select(pool, 2, comparator=Pareto()).tolist() == [1, 2]


def test_rvea_algorithm5_uses_minimum_cv_when_niche_is_all_infeasible() -> None:
    selection = RVEA([[1.0, 0.0], [0.0, 1.0]], alpha=2.0)
    pool = _population(
        [[0.5, 0.0], [1.0, 0.0], [0.0, 0.2]],
        cv_values=[2.0, 0.5, 0.0],
    )
    assert selection.select(pool, 2, comparator=Pareto()).tolist() == [1, 2]


def test_rvea_algorithm5_trimming_and_filling_prioritize_feasible() -> None:
    selection = RVEA([[1.0, 0.0], [0.0, 1.0]], alpha=2.0)
    trimmed_pool = _population(
        [[5.0, 0.0], [0.0, 0.1]],
        cv_values=[0.0, 0.01],
    )
    assert selection.select(trimmed_pool, 1, comparator=Pareto()).tolist() == [0]
    filled_pool = _population(
        [[5.0, 0.0], [0.5, 0.0], [10.0, 0.0]],
        cv_values=[0.0, 0.5, 0.0],
    )
    assert selection.select(filled_pool, 2, comparator=Pareto()).tolist() == [0, 2]


def test_rvea_gamma_uses_minimum_neighbor_angle_with_nonuniform_directions() -> None:
    angle25 = np.deg2rad(25.0)
    selection = RVEA([[1.0, 0.0], [0.5, np.sqrt(3.0) / 2.0], [0.0, 1.0]], alpha=2.0)
    pool = _population(
        [
            [1.0, 0.0],
            [0.6 * np.cos(angle25), 0.6 * np.sin(angle25)],
            [0.0, 100.0],
        ]
    )
    with standalone(selection, rng=np.random.default_rng(0), fe=100, max_fe=100):
        selected = selection.select(pool, 1, comparator=Pareto())
    assert selected.tolist() == [0]


def test_rvea_selection_changes_with_alpha() -> None:
    angle35 = np.deg2rad(35.0)
    pool = _population(
        [
            [1.05, 0.0],
            [0.8 * np.cos(angle35), 0.8 * np.sin(angle35)],
            [0.0, 100.0],
        ]
    )
    low = RVEA([[1.0, 0.0], [0.0, 1.0]], alpha=0.5)
    high = RVEA([[1.0, 0.0], [0.0, 1.0]], alpha=5.0)
    with standalone(low, rng=np.random.default_rng(0), fe=20, max_fe=100):
        low_selected = low.select(pool, 1, comparator=Pareto())
    with standalone(high, rng=np.random.default_rng(0), fe=20, max_fe=100):
        high_selected = high.select(pool, 1, comparator=Pareto())
    assert low_selected.tolist() == [0]
    assert high_selected.tolist() == [1]


def test_rvea_selects_minimum_apd_candidate_per_nonempty_niche() -> None:
    selection = RVEA([[0.0, 1.0], [1.0, 0.0]])
    pool = _population(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 3.0],
            [2.0, 0.0],
            [1.0, 1.0],
        ]
    )
    selected = selection.select(pool, 3, comparator=Pareto())
    assert selected.shape == (3,)
    assert selected.dtype.kind in "iu"
    assert selected.tolist() == [1, 0, 3]
    selected_two = selection.select(pool, 2, comparator=Pareto())
    assert selected_two.tolist() == [1, 0]


def test_rvea_angle_penalty_uses_progress_ratio_and_documented_default() -> None:
    selection = RVEA([[1.0, 0.0], [0.0, 1.0]], alpha=2.0)
    pool = _population([[1.05, 0.0], [0.2, 0.8], [0.0, 1.0]])
    with standalone(selection, rng=np.random.default_rng(0), fe=0, max_fe=100):
        early = selection.select(pool, 1, comparator=Pareto())
    with standalone(selection, rng=np.random.default_rng(0), fe=100, max_fe=100):
        late = selection.select(pool, 1, comparator=Pareto())
    fallback = selection.select(pool, 1, comparator=Pareto())
    assert early.tolist() == [1]
    assert late.tolist() == [2]
    assert fallback.tolist() == [2]


def test_rvea_translation_respects_maximization_direction() -> None:
    values = _population([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    selection = RVEA([[1.0, 0.0], [0.0, 1.0]])
    direction_problem = Problem(
        func=lambda x: np.zeros(2),
        dim=2,
        n_obj=2,
        direction=np.array([1.0, 1.0]),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
    )
    comparator = Pareto()
    with standalone(
        comparator, problem=direction_problem, rng=np.random.default_rng(0)
    ):
        maximized = selection.select(values, 1, comparator=comparator)
    minimized = selection.select(values, 1, comparator=Pareto())
    assert maximized.tolist() == [2]
    assert minimized.tolist() == [0]


def test_rvea_keeps_requested_count_when_niches_differ_from_survivors() -> None:
    selection = RVEA([[1.0, 0.0], [0.0, 1.0]])
    one_niche = _population([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    assert selection.select(one_niche, 2, comparator=Pareto()).tolist() == [0, 1]
    two_niches = _population([[2.0, 0.0], [0.0, 1.0], [0.0, 2.0]])
    assert selection.select(two_niches, 1, comparator=Pareto()).tolist() == [1]
    assert selection.select(two_niches, 2, comparator=Pareto()).tolist() == [0, 1]


def test_rvea_is_deterministic_and_ignores_rng_and_first_child() -> None:
    selection = RVEA([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
    pool = _population([[0.0, 1.0], [0.4, 0.8], [0.8, 0.4], [1.0, 0.0], [0.5, 0.5]])
    first_rng = np.random.default_rng(5)
    second_rng = np.random.default_rng(99)
    before_first = copy.deepcopy(first_rng.bit_generator.state)
    before_second = copy.deepcopy(second_rng.bit_generator.state)
    baseline = selection.select(pool, 3, rng=first_rng, comparator=Pareto())
    with_other_rng = selection.select(
        pool, 3, rng=second_rng, first_child=2, comparator=Pareto()
    )
    assert baseline.tolist() == with_other_rng.tolist()
    assert first_rng.bit_generator.state == before_first
    assert second_rng.bit_generator.state == before_second


def test_rvea_select_validates_pool_and_counts() -> None:
    selection = RVEA([[1.0, 0.0], [0.0, 1.0]])
    empty = _population(np.empty((0, 2)))
    assert selection.select(empty, 0, comparator=Pareto()).shape == (0,)
    with pytest.raises(ValidationError, match="non-empty"):
        selection.select(empty, 1, comparator=Pareto())
    pool = _population([[1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValidationError, match="n_survivors"):
        selection.select(pool, -1, comparator=Pareto())
    with pytest.raises(ValidationError, match="n_survivors"):
        selection.select(pool, True, comparator=Pareto())
    with pytest.raises(ValidationError, match="exceeds"):
        selection.select(pool, 3, comparator=Pareto())
    wrong_dimension = _population([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    with pytest.raises(ValidationError, match="objectives"):
        selection.select(wrong_dimension, 1, comparator=Pareto())
    nonfinite = _population([[1.0, np.nan], [0.0, 1.0]])
    with pytest.raises(ValidationError, match="finite"):
        selection.select(nonfinite, 1, comparator=Pareto())


def test_rvea_copy_pickle_and_spec_roundtrip_preserve_selection() -> None:
    selection = RVEA([[0.0, 1.0], [0.7, 0.7], [1.0, 0.0]], alpha=1.5)
    pool = _population([[0.0, 1.0], [0.7, 0.7], [1.0, 0.0], [0.2, 0.9], [0.8, 0.1]])
    expected = selection.select(pool, 2, comparator=Pareto())
    for duplicate in (
        copy.copy(selection),
        copy.deepcopy(selection),
        pickle.loads(pickle.dumps(selection)),
        build(to_spec(selection)),
    ):
        actual = duplicate.select(pool, 2, comparator=Pareto())
        assert actual.tolist() == expected.tolist()
        assert duplicate.alpha == pytest.approx(1.5)
        np.testing.assert_allclose(
            duplicate.reference_points, selection.reference_points
        )
        assert duplicate.reference_points.flags.writeable is False
        with pytest.raises(ValueError):
            duplicate.reference_points[0, 0] = 5.0
        public = duplicate.reference_points
        public.setflags(write=True)
        public[0, 0] = 5.0
        assert (
            duplicate.select(pool, 2, comparator=Pareto()).tolist() == expected.tolist()
        )
        np.testing.assert_allclose(public, [[5.0, 1.0], [0.7, 0.7], [1.0, 0.0]])
        np.testing.assert_allclose(
            duplicate.reference_points, [[0.0, 1.0], [0.7, 0.7], [1.0, 0.0]]
        )


def test_rvea_deepcopy_and_pickle_keep_reference_points_read_only() -> None:
    selection = RVEA([[1.0, 0.0], [0.0, 1.0]], alpha=2.0)
    pool = _population([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    expected = selection.select(pool, 2, comparator=Pareto())
    for duplicate in (
        copy.deepcopy(selection),
        pickle.loads(pickle.dumps(selection)),
    ):
        assert duplicate._reference_points.flags.writeable is False
        assert duplicate.reference_points.flags.writeable is False
        assert duplicate._directions.flags.writeable is False
        with pytest.raises(ValueError):
            duplicate.reference_points[0, 0] = 9.0
        assert (
            duplicate.select(pool, 2, comparator=Pareto()).tolist() == expected.tolist()
        )


def test_rvea_bound_run_requires_known_max_fe() -> None:
    problem = Problem(
        func=lambda x: np.asarray(x, dtype=float) ** 2,
        dim=2,
        n_obj=2,
        direction=np.array([-1.0, -1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )
    algorithm = GA(
        crossover=SBX(prob=0.9, eta=10.0),
        mutation=Polynomial(prob_var=0.5, eta=10.0),
        parent_selection=Random(),
        survivor_selection=RVEA([[1.0, 0.0], [0.0, 1.0]]),
        population_size=4,
    )
    optimizer = Optimizer(
        problem,
        strategy=Direct(algorithm=algorithm),
        initializer=LHS(4, 4),
        termination=max_gen(3),
    )
    with pytest.raises(ConfigurationError, match="max_fe"):
        optimizer.create_runtime(seed=0)


def test_ga_with_rvea_runs_through_checked_runtime(checked_runtime) -> None:
    def bi_objective(x):
        values = np.asarray(x, dtype=float)
        return np.array([float(np.sum(values**2)), float(np.sum((values - 1.0) ** 2))])

    problem = Problem(
        func=bi_objective,
        dim=2,
        n_obj=2,
        direction=np.array([-1.0, -1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )
    algorithm = GA(
        crossover=SBX(prob=0.9, eta=10.0),
        mutation=Polynomial(prob_var=0.5, eta=10.0),
        parent_selection=Random(),
        survivor_selection=RVEA([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]]),
        population_size=4,
    )
    optimizer = Optimizer(
        problem,
        strategy=Direct(algorithm=algorithm),
        initializer=LHS(4, 4),
        termination=max_fe(20),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
        result = runtime.result()
    assert 0 < result.fe <= 20
    assert result.f is not None and np.isfinite(result.f).all()
    assert len(result.population) == 4
    archive_f = result.archive.get_array("f")
    assert archive_f.shape[1] == 2 and len(archive_f) > 4
    assert np.isfinite(archive_f).all()
