"""Tests for result construction and state delegation."""

from types import SimpleNamespace

import numpy as np
import pytest

from saealib import (
    DirectStrategy,
    GenomeGA,
    GenomeInitializer,
    LHSInitializer,
    Optimizer,
    Problem,
    SequentialSelection,
    TruncationSelection,
    max_gen,
    maximize,
    minimize,
)
from saealib.crossover import OrderCrossover
from saealib.exceptions import ValidationError
from saealib.execution.observation import OptimizationState as DrivenObservation
from saealib.mutation import SwapMutation
from saealib.population.genome import PermutationBatch
from saealib.result import _result_from_observation
from saealib.space import PermutationSpace, VectorSpace


class _Archive:
    def __init__(self, x, f, cv, g=None):
        self._arrays = {
            "x": np.asarray(x, dtype=float),
            "f": np.asarray(f, dtype=float),
            "cv": np.asarray(cv, dtype=float),
        }
        if g is not None:
            self._arrays["g"] = np.asarray(g, dtype=float)
        self._cache = {}

    def get_cache(self, key):
        return self._cache.get(key)

    def set_cache(self, key, value):
        self._cache[key] = value

    @property
    def schema(self):
        return self._arrays

    def get_array(self, name):
        return self._arrays[name]

    def extract(self, indices):
        return _Archive(
            self._arrays["x"][indices],
            self._arrays["f"][indices],
            self._arrays["cv"][indices],
            self._arrays["g"][indices] if "g" in self._arrays else None,
        )

    def __len__(self):
        return len(self._arrays["x"])


def _state(f, cv, direction, pareto=None, g=None, constraints=None):
    x = np.arange(len(f) * 2, dtype=float).reshape(len(f), 2)
    archive = _Archive(x, f, cv, g)
    pareto_archive = (
        _Archive(
            np.asarray(pareto[0], dtype=float),
            np.asarray(pareto[1], dtype=float),
            np.zeros(len(pareto[0])) if pareto else [],
        )
        if pareto
        else _Archive([], np.empty((0, len(direction))), [])
    )
    return SimpleNamespace(
        problem=SimpleNamespace(
            n_obj=len(direction),
            direction=np.asarray(direction, dtype=float),
            eps_cv=0.0,
            constraints=[] if constraints is None else list(constraints),
        ),
        archive=archive,
        pareto_archive=pareto_archive,
        population=object(),
        history=object(),
        fe=np.int64(7),
        gen=np.int64(3),
    )


def test_minimize_and_maximize_results_match_driven_observation():
    kwargs = {
        "dim": 2,
        "lb": [-1, -1],
        "ub": [1, 1],
        "max_fe": 12,
        "pop_size": 4,
        "seed": 0,
        "verbose": False,
    }
    for optimize in (minimize, maximize):
        result = optimize(lambda x: np.sum(x**2), **kwargs)  # ty: ignore[invalid-argument-type]
        assert isinstance(result.ctx, DrivenObservation)
        assert result.fe == result.ctx.fe
        assert result.gen == result.ctx.gen
        best = result.best()
        assert best is not None
        best_x, best_f = best
        np.testing.assert_array_equal(result.x, best_x)
        np.testing.assert_array_equal(result.f, best_f)


def test_single_objective_min_and_max():
    state = _state([[4], [1], [2]], [0, 0, 0], [-1])
    single = _result_from_observation(state)
    assert single.f is not None and single.f[0] == 1
    state = _state([[4], [1], [2]], [0, 0, 0], [1])
    single = _result_from_observation(state)
    assert single.f is not None and single.f[0] == 4


def test_multi_objective_front_is_recomputed_from_main_archive():
    state = _state(
        [[1, 9], [9, 1]],
        [0, 0],
        [-1, -1],
        pareto=([[3, 3]], [[2, 2]]),
    )
    result = _result_from_observation(state)
    np.testing.assert_array_equal(result.f, [[1, 9], [9, 1]])
    front = result.front()
    front_x, front_f = front
    np.testing.assert_array_equal(front_f, [[1, 9], [9, 1]])
    np.testing.assert_array_equal(front_x, [[0, 1], [2, 3]])


def test_multi_objective_best_uses_the_first_row_of_the_default_front():
    state = _state([[1, 9], [9, 1]], [0, 0], [-1, -1])
    result = _result_from_observation(state)
    best = result.best()
    assert best is not None
    x, f = best
    np.testing.assert_array_equal(f, [1, 9])
    np.testing.assert_array_equal(x, [0, 1])


def test_front_uses_the_criterion_sorter_like_best():
    from saealib.comparator import ParetoComparator

    def inverted_sorter(f, direction=None, *, dominator=None):
        ranks = np.arange(len(f), dtype=int)[::-1]
        return ranks, [[int(index)] for index in ranks]

    state = _state([[0, 0], [1, 1], [2, 2]], [0, 0, 0], [-1, -1])
    result = _result_from_observation(state)
    criterion = ParetoComparator(sorter=inverted_sorter)

    best = result.best(criterion)
    assert best is not None
    _, best_f = best
    _, front_f = result.front(criterion)

    np.testing.assert_array_equal(best_f, [2, 2])
    np.testing.assert_array_equal(front_f, [[2, 2]])


def test_multi_objective_front_ignores_an_epsilon_relaxed_pareto_archive():
    from saealib import InequalityConstraint

    constraint = InequalityConstraint(lambda x: 0.0)
    state = _state(
        [[1, 9], [2, 2]],
        [0.0, 0.1],
        [-1, -1],
        pareto=([[2, 2]], [[2, 2]]),
        g=[[-0.1], [0.1]],
        constraints=[constraint],
    )
    result = _result_from_observation(state)
    np.testing.assert_array_equal(result.f, [[1, 9]])
    np.testing.assert_array_equal(result.pareto_archive.get_array("f"), [[2, 2]])


def test_multi_objective_without_feasible_rows_uses_the_minimum_cv_front():
    state = _state(
        [[1, 9], [9, 1], [5, 5], [4, 4]],
        [0.5, 0.2, 0.3, 0.2],
        [-1, -1],
    )
    result = _result_from_observation(state)
    np.testing.assert_array_equal(result.f, [[9, 1], [4, 4]])


def test_front_accepts_a_custom_criterion():
    from saealib.comparator import (
        ParetoComparator,
        WeightedSumComparator,
    )

    state = _state(
        [[1, 9], [9, 1], [2, 2]],
        [0, 0, 0.4],
        [-1, -1],
    )
    result = _result_from_observation(state)

    from saealib.comparator.constraint_rule import FeasibilityFirst

    _, relaxed = result.front(
        ParetoComparator(
            constraint_rule=FeasibilityFirst(eps_cv=0.5),
        )
    )
    np.testing.assert_array_equal(relaxed, [[1, 9], [9, 1], [2, 2]])

    best = result.best(WeightedSumComparator())
    assert best is not None
    _, scalar = best
    np.testing.assert_array_equal(scalar, [1, 9])


def test_explicit_criterion_narrows_to_the_minimum_rule_tier():
    from saealib.comparator import (
        ParetoComparator,
        SingleObjectiveComparator,
    )
    from saealib.comparator.constraint_rule import (
        ConstraintRule,
        FeasibilityFirst,
    )

    class IgnoreViolation(ConstraintRule):
        def apply(self, population):
            return np.zeros(len(population)), population.get_array("f")

    state = _state([[1.0], [2.0]], [10.0, 0.0], [-1.0])
    result = _result_from_observation(state)
    # Default criterion still prefers the feasible row by constraints.
    default_best = result.best()
    assert default_best is not None
    np.testing.assert_array_equal(default_best[1], [2.0])
    relaxed = SingleObjectiveComparator(constraint_rule=IgnoreViolation())
    relaxed_best = result.best(relaxed)
    assert relaxed_best is not None
    np.testing.assert_array_equal(relaxed_best[1], [1.0])
    # FeasibilityFirst with a wide tolerance puts both rows in tier zero.
    tolerant = SingleObjectiveComparator(constraint_rule=FeasibilityFirst(eps_cv=20.0))
    tolerant_best = result.best(tolerant)
    assert tolerant_best is not None
    np.testing.assert_array_equal(tolerant_best[1], [1.0])
    strict = SingleObjectiveComparator(constraint_rule=FeasibilityFirst(eps_cv=0.0))
    strict_best = result.best(strict)
    assert strict_best is not None
    np.testing.assert_array_equal(strict_best[1], [2.0])

    multi = _result_from_observation(
        _state([[0.0, 0.0], [5.0, 5.0]], [1.0, 0.0], [-1.0, -1.0])
    )
    strict_front = ParetoComparator(
        constraint_rule=FeasibilityFirst(eps_cv=0.0),
    )
    _, front_f = multi.front(strict_front)
    np.testing.assert_array_equal(front_f, [[5.0, 5.0]])


def test_invalid_criterion_is_rejected():
    result = _result_from_observation(_state([[1]], [0], [-1]))
    with pytest.raises(ValidationError, match="Comparator"):
        result.best(object())  # ty: ignore[invalid-argument-type]


def test_multi_objective_empty_pareto_archive_uses_first_front():
    state = _state([[1, 9], [9, 1], [8, 10]], [0, 0, 0], [-1, -1])
    result = _result_from_observation(state)
    np.testing.assert_array_equal(result.f, [[1, 9], [9, 1]])


def test_single_objective_without_feasible_rows_keeps_the_first_minimum_cv_row():
    state = _state([[100], [1]], [0.2, 0.2], [-1])

    result = _result_from_observation(state)

    np.testing.assert_array_equal(result.f, [100])
    best = result.best()
    assert best is not None
    np.testing.assert_array_equal(best[1], [100])


def test_explicit_single_objective_criterion_ranks_all_minimum_cv_rows():
    from saealib.comparator import (
        SingleObjectiveComparator,
        WeightedSumComparator,
    )

    state = _state([[100], [1]], [0.2, 0.2], [-1])
    result = _result_from_observation(state)
    first_best = result.best()
    assert first_best is not None
    np.testing.assert_array_equal(first_best[1], [100])

    for criterion in (
        SingleObjectiveComparator(),
        WeightedSumComparator(),
    ):
        order = criterion.sort_population(state.archive)
        assert order.tolist() == [1, 0]
        best = result.best(criterion)
        assert best is not None
        np.testing.assert_array_equal(best[1], [1])
        np.testing.assert_array_equal(result.front(criterion)[1], [[1]])


def test_feasibility_is_prioritized_and_impossible_uses_min_cv():
    state = _state([[100], [1], [2]], [0.1, 0, 0], [-1])
    single = _result_from_observation(state)
    assert single.f is not None and single.f[0] == 1
    state = _state([[100], [1], [2]], [0.5, 0.2, 0.3], [-1])
    single = _result_from_observation(state)
    assert single.f is not None and single.f[0] == 1


def test_equality_tolerance_decides_feasibility_for_the_default_criterion():
    from saealib import EqualityConstraint

    constraint = EqualityConstraint(lambda x: 0.0)
    state = _state(
        [[1], [2]],
        [5e-5, 1e-3],
        [-1],
        g=[[5e-5], [1e-3]],
        constraints=[constraint],
    )
    single = _result_from_observation(state)
    assert single.f is not None and single.f[0] == 1


@pytest.mark.parametrize("direction", [[-1], [-1, -1]])
@pytest.mark.parametrize(
    ("g", "feasible"),
    [([1e-3, 2e-3], False), ([5e-5, 1e-3], True), ([1e-3, 5e-5], True)],
)
def test_feasible_tells_whether_the_returned_solutions_satisfy_the_constraints(
    direction, g, feasible
):
    from saealib import EqualityConstraint

    f = np.array([[1, 4], [2, 3]])[:, : len(direction)]
    state = _state(
        f,
        [0.0, 0.0],
        direction,
        g=np.array(g)[:, None],
        constraints=[EqualityConstraint(lambda x: 0.0, tolerance=1e-4)],
    )
    result = _result_from_observation(state)
    assert result.feasible is feasible
    assert result.x is not None


def test_result_of_an_unconstrained_problem_is_feasible():
    result = minimize(
        lambda x: float(x[0]), dim=1, lb=[0], ub=[1], max_fe=8, verbose=False
    )
    assert result.feasible is True


def test_feasible_stays_fixed_while_the_run_finds_a_feasible_solution():
    state = _state([[1]], [0.5], [-1])
    result = _result_from_observation(state)
    state.archive._arrays["cv"][0] = 0.0
    assert result.feasible is False


def test_empty_archive_result_has_no_answer():
    with pytest.warns(RuntimeWarning, match="no true answer"):
        result = _result_from_observation(_state([], [], [-1]))
    assert result.x is None
    assert result.f is None
    assert result.feasible is False
    assert result.best() is None
    assert result.front() == (None, None)
    assert len(result.pareto_archive) == 0


def test_multi_objective_empty_archive_result_has_no_answer():
    state = _state(np.empty((0, 2)), np.empty((0,)), [-1, -1])
    with pytest.warns(RuntimeWarning, match="no true answer") as recorded:
        result = _result_from_observation(state)
    assert len(recorded) == 1
    assert result.x is None
    assert result.f is None
    assert result.feasible is False
    assert result.best() is None
    assert result.front() == (None, None)
    assert result.pareto_archive.get_array("f").shape == (0, 2)


def test_result_copies_arrays_and_normalizes_counters():
    state = _state([[1]], [0], [-1])
    result = _result_from_observation(state)
    assert result.x is not None
    state.archive._arrays["x"][0, 0] = 99
    state.archive._arrays["f"][0, 0] = 99
    assert result.x[0] != 99
    assert result.f is not None and result.f[0] != 99
    assert isinstance(result.fe, int)
    assert isinstance(result.gen, int)


def test_state_properties_delegate_by_identity():
    state = _state([[1]], [0], [-1])
    result = _result_from_observation(state)
    assert result.problem is state.problem
    assert result.archive is state.archive
    assert result.pareto_archive is state.pareto_archive
    assert result.population is state.population


@pytest.mark.parametrize("n_obj", (1, 2))
def test_public_runtime_result_has_no_x_for_non_dense_spaces(checked_runtime, n_obj):
    space = PermutationSpace(5)
    bounds = VectorSpace(dim=5, lb=[0.0] * 5, ub=[4.0] * 5).services.require(
        "BoundsService"
    )
    space.services.register("BoundsService", bounds)
    problem = Problem(
        func=lambda x: np.asarray(
            [float(np.dot(np.arange(5), x)), float(np.dot(np.arange(5)[::-1], x))][
                :n_obj
            ]
        ),
        dim=space.dim,
        n_obj=n_obj,
        direction=np.full(n_obj, -1.0),
        space=space,
    )
    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(
            algorithm=GenomeGA(
                OrderCrossover(),
                SwapMutation(),
                SequentialSelection(),
                TruncationSelection(),
            )
        ),
        initializer=GenomeInitializer(8, 8),
        termination=max_gen(1),
    )
    with checked_runtime(optimizer, seed=2) as runtime:
        runtime.run()
        result = runtime.result()

    assert result.x is None
    assert result.f is not None
    assert result.f.ndim == (1 if n_obj == 1 else 2)
    genomes = result.archive.extract(np.arange(len(result.archive))).genomes
    assert isinstance(genomes, PermutationBatch)
    assert len(genomes) == len(result.archive)
    assert all(sorted(row.tolist()) == list(range(5)) for row in genomes.array)


def test_public_runtime_result_stays_stable_after_continuing(
    checked_runtime,
):
    problem = Problem(
        func=lambda x: np.asarray([np.sum(np.asarray(x) ** 2)]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
    )
    optimizer = Optimizer(
        problem,
        initializer=LHSInitializer(4, 4),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=3) as runtime:
        runtime.step()
        held = runtime.result()
        x_before = held.x.copy()
        f_before = held.f.copy()
        runtime.run()

    np.testing.assert_array_equal(held.x, x_before)
    np.testing.assert_array_equal(held.f, f_before)


def test_best_honours_an_overridden_sort_population() -> None:
    from saealib import (
        DirectStrategy,
        LHSInitializer,
        Optimizer,
        Problem,
        SingleObjectiveComparator,
        max_fe,
    )

    class Reversed(SingleObjectiveComparator):
        def sort_population(self, population):  # ty: ignore[incompatible-method-override]
            return super().sort_population(population)[::-1]

    problem = Problem(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )
    with Optimizer(
        problem,
        strategy=DirectStrategy(),
        initializer=LHSInitializer(10, 10),
        termination=max_fe(20),
    ).create_runtime(seed=0) as runtime:
        runtime.run()
        result = runtime.result()
        archive_f = result.archive.get_array("f")
        assert result.best(Reversed())[1][0] == pytest.approx(float(archive_f.max()))
