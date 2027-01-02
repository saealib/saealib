"""MOEA/D algorithm, variation components, and runtime lifecycle."""

from __future__ import annotations

import copy
import inspect
import pickle
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _support.component_fixtures import FixedRows

import saealib as sl
from saealib import (
    CategoricalVariable,
    ConfigurationError,
    ContinuousVariable,
    InequalityConstraint,
    IntegerVariable,
    Islands,
    Optimizer,
    Problem,
    ReplaceComponent,
    ReplacementRejectedError,
    SetParameter,
    ValidationError,
    load_preset,
    max_fe,
    max_gen,
    save_preset,
)
from saealib.acquisition import MeanPrediction
from saealib.algorithm import MOEAD
from saealib.algorithm.moead import (
    DifferentialVariation,
    GeneticVariation,
    Variation,
)
from saealib.comparator import NSGA2
from saealib.crossover import SBX, Crossover
from saealib.decomposition import PBI, Decomposition, Tchebycheff, WeightedSum
from saealib.feedback import FeedbackResult, TrueOnly
from saealib.initializer import LHS
from saealib.mutation import Mutation, Polynomial, Uniform
from saealib.parent_selection import ParentSelection
from saealib.population import Population, PopulationAttribute
from saealib.registry import build, get, to_spec
from saealib.strategy import (
    Direct,
    GenerationBased,
    IndividualBased,
    PreSelection,
    SteadyState,
)
from saealib.surrogate import RBF
from saealib.surrogate.manager import Global
from saealib.surrogate.rbf_kernel import Gaussian
from saealib.survivor_selection import Truncation
from saealib.transition import Transition


def _weights(count: int) -> np.ndarray:
    fractions = np.linspace(0.0, 1.0, count)
    return np.column_stack([fractions, 1.0 - fractions])


def _variation() -> GeneticVariation:
    return GeneticVariation(
        SBX(prob=0.9, eta=15.0),
        Polynomial(eta=20.0, prob_var=0.3),
    )


def _maximization_problem(dim: int = 3) -> Problem:
    def objective(x: Any) -> np.ndarray:
        row = np.asarray(x, dtype=float)
        first = 1.0 / (1.0 + float(np.sum((row - 0.2) ** 2)))
        second = 1.0 / (1.0 + float(np.sum((row - 0.8) ** 2)))
        return np.asarray([first, second])

    return Problem(
        objective,
        dim=dim,
        n_obj=2,
        direction=np.asarray([1.0, 1.0]),
        lb=[-1.0] * dim,
        ub=[1.0] * dim,
    )


def _constrained_problem() -> Problem:
    return Problem(
        lambda x: np.asarray(
            [
                float(np.asarray(x, dtype=float)[0]),
                float(np.asarray(x, dtype=float)[1]),
            ]
        ),
        dim=2,
        n_obj=2,
        direction=np.asarray([-1.0, -1.0]),
        lb=[0.0, 0.0],
        ub=[1.0, 1.0],
        constraints=[
            InequalityConstraint(
                lambda x: 0.5 - float(np.sum(np.asarray(x, dtype=float)))
            )
        ],
    )


def _optimizer(
    problem: Problem,
    algorithm: Any,
    *,
    initializer: Any = None,
    termination: Any = None,
    strategy: Any = None,
) -> Optimizer:
    return Optimizer(
        problem,
        strategy=(Direct(algorithm=algorithm) if strategy is None else strategy),
        initializer=(
            LHS(algorithm.weights.shape[0], algorithm.weights.shape[0])
            if initializer is None
            else initializer
        ),
        termination=max_gen(4) if termination is None else termination,
    )


def _moead_population(
    x: Any,
    f: Any,
    ids: Any,
    *,
    subproblem: Any = None,
    cv: Any = None,
) -> Population:
    x_array = np.asarray(x, dtype=float)
    f_array = np.asarray(f, dtype=float)
    count = len(x_array)
    attrs = [
        PopulationAttribute("id", np.int64, (), default=-1),
        PopulationAttribute("x", np.float64, (x_array.shape[1],)),
        PopulationAttribute("f", np.float64, (f_array.shape[1],)),
        PopulationAttribute("g", np.float64, (0,)),
        PopulationAttribute("cv", np.float64, (), default=0.0),
        PopulationAttribute("subproblem", np.int64, (), default=-1),
    ]
    population = Population(attrs, init_capacity=count + 4)
    data: dict[str, Any] = {
        "id": np.asarray(ids, dtype=np.int64),
        "x": x_array,
        "f": f_array,
        "g": np.empty((count, 0), dtype=float),
        "cv": np.zeros(count, dtype=float),
    }
    if subproblem is not None:
        data["subproblem"] = np.asarray(subproblem, dtype=np.int64)
    if cv is not None:
        data["cv"] = np.asarray(cv, dtype=float)
    population._extend_internal(data, preserve_ids=True)
    return population


@pytest.mark.parametrize("kind", ["genetic", "differential"])
def test_moead_variation_applies_operator_post_hooks_to_every_child(kind: str) -> None:
    crossover_calls: list[int] = []
    mutation_calls: list[int] = []

    def round_crossover(child: Any, *_: Any) -> np.ndarray:
        crossover_calls.append(1)
        return np.round(np.asarray(child) * 4.0) / 4.0

    def round_mutation(child: Any, *_: Any) -> np.ndarray:
        mutation_calls.append(1)
        return np.round(np.asarray(child) * 4.0) / 4.0

    crossover = SBX(prob=1.0, eta=15.0).with_post(round_crossover)
    mutation = Polynomial(eta=20.0, prob_var=1.0).with_post(round_mutation)
    if kind == "genetic":
        variation = GeneticVariation(crossover, mutation)
    else:
        variation = DifferentialVariation(mutation, F=0.5, CR=1.0)
    parents = np.asarray([[0.13, 0.71], [0.42, 0.28], [0.84, 0.63]])
    children = variation.make(
        parents,
        np.arange(3),
        [np.arange(3)] * 3,
        (np.zeros(2), np.ones(2)),
        rng=np.random.default_rng(18),
    )
    np.testing.assert_allclose(children * 4.0, np.round(children * 4.0))
    assert len(crossover_calls) == (3 if kind == "genetic" else 0)
    assert len(mutation_calls) == 3


def test_moead_genetic_variation_passes_three_dimensional_crossover_batch() -> None:
    received_shapes: list[tuple[int, ...]] = []

    class BatchShapeCrossover(SBX):
        def post_crossover_batch(self, offspring_batch, parents_batch, rng, ctx=None):
            assert offspring_batch.ndim == 3
            assert offspring_batch.shape == (n, self.n_children, dim)
            received_shapes.append(offspring_batch.shape)
            return offspring_batch

    variation = GeneticVariation(
        BatchShapeCrossover(prob=0.0, eta=15.0),
        Polynomial(eta=20.0, prob_var=0.0),
    )
    n, dim = 3, 2
    parents = np.asarray([[0.13, 0.71], [0.42, 0.28], [0.84, 0.63]])
    children = variation.make(
        parents,
        np.arange(n),
        [np.arange(n)] * n,
        (np.zeros(dim), np.ones(dim)),
        rng=np.random.default_rng(19),
    )
    assert received_shapes == [(n, 2, dim)]
    assert children.shape == (n, dim)


def test_moead_genetic_crossover_hook_can_read_second_child() -> None:
    selected: list[np.ndarray] = []

    def select_second(offspring, parents, rng, ctx=None):
        selected.append(offspring[1, :].copy())
        return np.repeat(offspring[1:2, :], offspring.shape[0], axis=0)

    crossover = SBX(prob=1.0, eta=15.0).with_post(select_second)
    variation = GeneticVariation(crossover, Polynomial(eta=20.0, prob_var=0.0))
    parents = np.asarray([[0.1, 0.2], [0.9, 0.8], [0.3, 0.7], [0.7, 0.3]])
    children = variation.make(
        parents,
        np.arange(4),
        [np.arange(4)] * 4,
        (np.zeros(2), np.ones(2)),
        rng=np.random.default_rng(21),
    )
    assert children.shape == parents.shape
    np.testing.assert_array_equal(children, np.asarray(selected))


@pytest.mark.parametrize("what", ["f", "ideal"])
def test_moead_in_place_decomposition_receives_copies(what: str) -> None:
    problem = Problem(
        lambda x: np.asarray(x),
        dim=2,
        n_obj=2,
        direction=np.asarray([-1.0, -1.0]),
        lb=[0, 0],
        ub=[9, 9],
    )

    class InPlace(Decomposition):
        def aggregate(self, f, weights, ideal_point):
            if what == "f":
                f -= ideal_point
                f *= weights
                return f.max(axis=1)
            result = ((f - ideal_point) * weights).max(axis=1)
            ideal_point -= 5.0
            return result

    class TchebycheffCopy(Decomposition):
        def aggregate(self, f, weights, ideal_point):
            return ((f - ideal_point) * weights).max(axis=1)

    def run(decomposition):
        algorithm = MOEAD(
            _weights(3), _variation(), decomposition=decomposition, n_neighbors=3
        )
        population = _moead_population(
            [[1, 1], [2, 2], [3, 3]], [[1, 4], [3, 2], [5, 1]], [10, 11, 12]
        )
        offspring = _moead_population([[4, 4]], [[2, 3]], [20], subproblem=[0])
        with sl.standalone(algorithm, problem=problem, rng=np.random.default_rng(1)):
            algorithm.tell(
                population, offspring, _feedback_result([20], [[2, 3]]), comparator=None
            )
        return algorithm._subproblem_ids.copy(), algorithm._ideal.copy()

    np.testing.assert_array_equal(run(InPlace())[0], run(TchebycheffCopy())[0])
    np.testing.assert_allclose(run(InPlace())[1], run(TchebycheffCopy())[1])


def test_moead_crossover_hook_alone() -> None:
    crossover = SBX(1.0, 15.0).with_post(
        lambda offspring, parents, rng, ctx=None: np.round(offspring * 4) / 4
    )
    variation = GeneticVariation(crossover, Polynomial(prob=0.0, eta=20.0))
    x = np.random.default_rng(0).random((4, 3))
    children = variation.make(
        x,
        np.arange(4),
        [np.arange(4)] * 4,
        (np.zeros(3), np.ones(3)),
        rng=np.random.default_rng(1),
    )
    np.testing.assert_allclose(children * 4, np.round(children * 4))


def test_moead_crossover_hook_receives_parent_batch() -> None:
    class Shifted(SBX):
        def crossover_batch(self, parents_batch, bounds=None, rng=None):
            assert bounds is not None
            shifted = np.clip(parents_batch[:, :1, :] + 0.2, bounds[0], bounds[1])
            return np.repeat(shifted, self.n_children, axis=1)

    observed: list[tuple[np.ndarray, np.ndarray]] = []

    def check_parents(offspring, parents, rng, ctx=None):
        observed.append((offspring.copy(), parents.copy()))
        assert not np.array_equal(offspring, parents)
        return offspring

    variation = GeneticVariation(
        Shifted(1.0, 15.0).with_post(check_parents), Polynomial(prob=0.0, eta=20.0)
    )
    x = np.asarray([[0.1, 0.2], [0.3, 0.4], [0.6, 0.7], [0.8, 0.9]])
    variation.make(
        x,
        np.arange(4),
        [np.arange(4)] * 4,
        (np.zeros(2), np.ones(2)),
        rng=np.random.default_rng(2),
    )
    assert observed


def test_moead_rejects_wrong_crossover_post_hook_shape() -> None:
    class WrongShape(SBX):
        def post_crossover_batch(self, offspring_batch, parents_batch, rng, ctx=None):
            return offspring_batch[:, :1, :]

    variation = GeneticVariation(WrongShape(0.0, 15.0), Polynomial(prob=0.0, eta=20.0))
    x = np.asarray([[0.1, 0.2], [0.3, 0.4], [0.6, 0.7], [0.8, 0.9]])
    with pytest.raises(ValidationError, match="crossover post-hook returned shape"):
        variation.make(
            x,
            np.arange(4),
            [np.arange(4)] * 4,
            (np.zeros(2), np.ones(2)),
            rng=np.random.default_rng(2),
        )


def test_moead_aggregate_receives_copies_of_objectives_and_ideal() -> None:
    problem = Problem(
        lambda x: np.asarray(x, dtype=float),
        dim=2,
        n_obj=2,
        direction=np.asarray([-1.0, -1.0]),
        lb=[0.0, 0.0],
        ub=[5.0, 5.0],
    )

    class Mutating(Decomposition):
        def aggregate(self, f, weights, ideal_point):
            f -= ideal_point
            return np.sum(f * weights, axis=1)

    class Equivalent(Decomposition):
        def aggregate(self, f, weights, ideal_point):
            return np.sum((f - ideal_point) * weights, axis=1)

    def run(decomposition):
        algorithm = MOEAD(
            _weights(3), _variation(), decomposition=decomposition, n_neighbors=2
        )
        population = _moead_population(
            [[1, 1], [2, 2], [3, 3]], [[1, 2], [2, 1], [3, 3]], [10, 11, 12]
        )
        offspring = _moead_population([[4, 4]], [[0.5, 0.7]], [20], subproblem=[0])
        with sl.standalone(algorithm, problem=problem, rng=np.random.default_rng(1)):
            algorithm.tell(
                population,
                offspring,
                _feedback_result([20], [[0.5, 0.7]]),
                comparator=None,
            )
        return algorithm._subproblem_ids.copy(), algorithm._ideal.copy()

    mutating = run(Mutating())
    equivalent = run(Equivalent())
    np.testing.assert_array_equal(mutating[0], equivalent[0])
    np.testing.assert_allclose(mutating[1], equivalent[1])


def test_moead_equal_scalarized_score_replaces_incumbent() -> None:
    problem = Problem(
        lambda x: np.asarray(x),
        dim=2,
        n_obj=2,
        direction=np.asarray([-1.0, -1.0]),
        lb=[0, 0],
        ub=[2, 2],
    )
    algorithm = MOEAD(
        _weights(2), _variation(), decomposition=WeightedSum(), n_neighbors=2
    )
    population = _moead_population([[0, 0], [1, 1]], [[1, 1], [1, 1]], [10, 11])
    offspring = _moead_population([[2, 2]], [[1, 1]], [20], subproblem=[0])
    with sl.standalone(algorithm, problem=problem, rng=np.random.default_rng(2)):
        algorithm.tell(
            population, offspring, _feedback_result([20], [[1, 1]]), comparator=None
        )
    np.testing.assert_array_equal(algorithm._subproblem_ids, [20, 20])


def test_moead_equal_infeasible_cv_replaces_incumbent() -> None:
    problem = _constrained_problem()
    algorithm = MOEAD(
        _weights(2), _variation(), decomposition=WeightedSum(), n_neighbors=2
    )
    population = _moead_population(
        [[0.8, 0.8], [0.7, 0.7]], [[0.8, 0.8], [0.7, 0.7]], [10, 11], cv=[1.0, 2.0]
    )
    offspring = _moead_population(
        [[0.9, 0.9]], [[0.9, 0.9]], [20], subproblem=[0], cv=[1.0]
    )
    with sl.standalone(algorithm, problem=problem, rng=np.random.default_rng(3)):
        algorithm.tell(
            population,
            offspring,
            _feedback_result([20], [[0.9, 0.9]], cv=[1.0]),
            comparator=None,
        )
    assert algorithm._subproblem_ids[0] == 20


def test_moead_updates_ideal_before_scalarized_replacement() -> None:
    observed: list[np.ndarray] = []

    class ObserveIdeal(Decomposition):
        def aggregate(self, f, weights, ideal_point):
            observed.append(np.asarray(ideal_point).copy())
            return np.sum((f - ideal_point) * weights, axis=1)

    problem = Problem(
        lambda x: np.asarray(x),
        dim=2,
        n_obj=2,
        direction=np.asarray([-1.0, -1.0]),
        lb=[0, 0],
        ub=[2, 2],
    )
    algorithm = MOEAD(
        _weights(2), _variation(), decomposition=ObserveIdeal(), n_neighbors=2
    )
    algorithm._ideal = np.asarray([0.8, 0.8])
    population = _moead_population([[0, 0], [1, 1]], [[1, 1], [1, 1]], [10, 11])
    offspring = _moead_population([[2, 2]], [[0.2, 0.3]], [20], subproblem=[0])
    with sl.standalone(algorithm, problem=problem, rng=np.random.default_rng(4)):
        algorithm.tell(
            population,
            offspring,
            _feedback_result([20], [[0.2, 0.3]]),
            comparator=None,
        )
    assert observed
    np.testing.assert_allclose(observed[0], [0.2, 0.3])


def test_moead_global_mating_scans_subproblems_in_random_order() -> None:
    problem = Problem(
        lambda x: np.asarray(x),
        dim=2,
        n_obj=2,
        direction=np.asarray([-1.0, -1.0]),
        lb=[0, 0],
        ub=[2, 2],
    )
    algorithm = MOEAD(
        _weights(3),
        _variation(),
        decomposition=WeightedSum(),
        n_neighbors=3,
        max_replaced=1,
    )
    algorithm._mating_local = {0: False}
    population = _moead_population([[0, 0], [1, 1], [2, 2]], [[1, 1]] * 3, [10, 11, 12])
    offspring = _moead_population([[3, 3]], [[0, 0]], [20], subproblem=[0])
    seed = 5
    order = np.random.default_rng(seed).permutation(3)
    assert order[0] != 0
    with sl.standalone(algorithm, problem=problem, rng=np.random.default_rng(seed)):
        algorithm.tell(
            population, offspring, _feedback_result([20], [[0, 0]]), comparator=None
        )
    assert algorithm._subproblem_ids[order[0]] == 20


def test_moead_population_change_keeps_ideal_after_migration() -> None:
    algorithm = MOEAD(_weights(3), _variation(), n_neighbors=2)
    retained = np.asarray([0.25, 0.75])
    algorithm._ideal = retained.copy()
    algorithm._subproblem_ids = np.asarray([10, 11, 12], dtype=np.int64)
    population = _moead_population(
        [[0, 0], [1, 1], [2, 2], [3, 3]], [[1, 1]] * 4, [11, 12, 13, 20]
    )
    algorithm.on_population_change(population, np.asarray([10]), np.asarray([20]))
    np.testing.assert_allclose(algorithm._ideal, retained)


def test_moead_initial_population_change_maps_ids_in_creation_order() -> None:
    algorithm = MOEAD(_weights(3), _variation(), n_neighbors=2)
    population = _moead_population([[0, 0], [1, 1], [2, 2]], [[1, 1]] * 3, [30, 10, 20])

    algorithm.on_population_change(
        population, np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    )

    np.testing.assert_array_equal(algorithm._subproblem_ids, [10, 20, 30])


def _feedback_result(ids: Any, f: Any, *, cv: Any = None) -> FeedbackResult:
    id_array = np.asarray(ids, dtype=np.int64)
    return FeedbackResult(
        candidate_ids=id_array,
        f=np.asarray(f, dtype=float),
        g=None,
        cv=None if cv is None else np.asarray(cv, dtype=float),
        evaluated_mask=np.ones(len(id_array), dtype=bool),
        source=np.zeros(len(id_array), dtype=np.uint8),
    )


def _front_gap(rows: Any) -> float:
    f = np.asarray(rows, dtype=float)
    return float(np.mean(f[:, 1] - (1.0 - np.sqrt(np.clip(f[:, 0], 0.0, 1.0)))))


def _reject_step(runtime: Any, mode: str) -> None:
    if mode == "stop":
        with pytest.raises(ReplacementRejectedError):
            runtime.step()
    else:
        with pytest.warns(RuntimeWarning, match="refused a change"):
            runtime.step()


class _FakeRNG:
    def __init__(
        self,
        picks: list[list[int]],
        *,
        parent_pools: list[list[int]] | None = None,
        random_values: Any = 0.0,
        forced: int = 0,
    ) -> None:
        self._picks = [list(item) for item in picks]
        self._pools = (
            [list(item) for item in parent_pools] if parent_pools is not None else None
        )
        self._random_values = random_values
        self._forced = forced
        self.seen_pools: list[np.ndarray] = []

    def choice(
        self, pool: Any, size: int | None = None, replace: bool = True
    ) -> np.ndarray:
        assert size == 2
        assert replace is False
        requested = np.asarray(pool, dtype=np.intp).copy()
        self.seen_pools.append(requested)
        if self._pools is not None:
            np.testing.assert_array_equal(requested, self._pools.pop(0))
        picked = np.asarray(self._picks.pop(0), dtype=np.intp)
        assert picked.shape == (2,)
        assert len(np.unique(picked)) == 2
        assert set(picked.tolist()) <= set(requested.tolist())
        return picked

    def random(self, size: Any = None) -> np.ndarray:
        if np.ndim(self._random_values) == 0:
            return np.full(size, float(self._random_values), dtype=float)
        if size is None:
            return np.asarray(self._random_values, dtype=float).copy()
        return np.broadcast_to(
            np.asarray(self._random_values, dtype=float), size
        ).copy()

    def integers(
        self, low: int, high: int | None = None, size: Any = None
    ) -> np.ndarray:
        del low, high
        count = 1 if size is None else int(size)
        return np.full(count, self._forced, dtype=np.intp)


class _RecordingCrossover(Crossover):
    n_parents = 2
    n_children = 2

    def __init__(self, *, blend: float = 0.0, prob: float = 1.0) -> None:
        self.blend = float(blend)
        self.prob = float(prob)
        self.parent_groups: list[np.ndarray] = []

    def crossover_batch(
        self,
        parents_batch: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray] | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        del bounds, rng
        groups = np.asarray(parents_batch, dtype=float)
        self.parent_groups.append(groups.copy())
        result = np.empty_like(groups)
        result[:, 0, :] = (1.0 - self.blend) * groups[:, 0, :] + (
            self.blend * groups[:, 1, :]
        )
        result[:, 1, :] = groups[:, 1, :]
        return result


@pytest.mark.parametrize("prob", [0.0, 1.0])
def test_moead_genetic_post_hook_matches_ga_child_slots_and_applies_everywhere(
    prob: float,
) -> None:
    class PostHookCrossover(Crossover):
        n_parents = 2
        n_children = 2

        def __init__(self) -> None:
            self.prob = prob
            self.seen: np.ndarray | None = None

        def crossover_batch(self, parents_batch, bounds=None, rng=None):
            del bounds, rng
            return np.asarray(parents_batch, dtype=float).copy()

        def post_crossover_batch(self, offspring_batch, parents_batch, rng, ctx=None):
            del parents_batch, rng, ctx
            self.seen = np.asarray(offspring_batch, dtype=float).copy()
            return offspring_batch[:, ::-1, :]

    class FixedParentSelection(ParentSelection):
        def select(self, population, n_pair, n_parents, rng=None, *, comparator):
            del population, rng, comparator
            assert n_parents == 2
            assert n_pair == len(picks)
            return picks.copy()

    crossover = PostHookCrossover()
    variation = GeneticVariation(crossover, Polynomial(prob_var=0.0, eta=20.0))
    parents = np.asarray([[0.1, 0.2], [0.3, 0.4], [0.6, 0.7], [0.8, 0.9]])
    seed = 902
    selection_rng = np.random.default_rng(seed)
    picks = np.asarray(
        [
            selection_rng.choice(np.arange(len(parents)), size=2, replace=False)
            for _ in parents
        ]
    )
    expected = parents[picks]
    children = variation.make(
        parents,
        np.arange(len(parents)),
        [np.arange(len(parents))] * len(parents),
        (np.zeros(2), np.ones(2)),
        rng=np.random.default_rng(seed),
    )

    assert crossover.seen is not None
    # GA gives its crossover post-hook both selected parent slots in this order.
    np.testing.assert_array_equal(crossover.seen, expected)
    np.testing.assert_array_equal(children, expected[:, 1])

    ga_crossover = PostHookCrossover()
    ga = sl.algorithm.GA(
        crossover=ga_crossover,
        mutation=Polynomial(prob_var=0.0, eta=20.0),
        parent_selection=FixedParentSelection(),
        survivor_selection=Truncation(),
    )
    population = _moead_population(
        parents, np.ones((len(parents), 2)), np.arange(10, 14)
    )
    with sl.standalone(
        ga,
        problem=_maximization_problem(dim=2),
        rng=np.random.default_rng(seed),
    ):
        ga._raw_offspring(population, NSGA2(), target=len(parents) * 2)

    assert ga_crossover.seen is not None
    np.testing.assert_array_equal(crossover.seen, ga_crossover.seen)


@pytest.mark.parametrize(
    ("n_children", "returned_children", "raises"),
    [(2, 3, True), (1, 2, True), (2, 1, False)],
)
def test_moead_genetic_validates_crossover_child_count(
    n_children: int, returned_children: int, raises: bool
) -> None:
    class WrongCount(Crossover):
        n_parents = 2

        def __init__(self) -> None:
            self.n_children = n_children
            self.prob = 1.0

        def crossover_batch(self, parents_batch, bounds=None, rng=None):
            del bounds, rng
            groups = np.asarray(parents_batch, dtype=float)
            return np.repeat(groups[:, :1, :], returned_children, axis=1)

    variation = GeneticVariation(WrongCount(), Polynomial(prob_var=0.0, eta=20.0))
    parents = np.asarray([[0.1, 0.2], [0.3, 0.4], [0.6, 0.7]])
    if raises:
        with pytest.raises(
            ValidationError, match=r"crossover returned shape.*expected"
        ):
            variation.make(
                parents,
                np.arange(len(parents)),
                [np.arange(len(parents))] * len(parents),
                (np.zeros(2), np.ones(2)),
                rng=np.random.default_rng(903),
            )
    else:
        children = variation.make(
            parents,
            np.arange(len(parents)),
            [np.arange(len(parents))] * len(parents),
            (np.zeros(2), np.ones(2)),
            rng=np.random.default_rng(903),
        )
        assert children.shape == (len(parents), parents.shape[1])


class _TernaryCrossover(Crossover):
    n_parents = 3
    n_children = 2

    def crossover_batch(
        self,
        parents_batch: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray] | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        del bounds, rng
        groups = np.asarray(parents_batch, dtype=float)
        raise AssertionError(f"binary variation must not cross {len(groups)} groups")


class _RecordingMutation(Mutation):
    def __init__(self, amount: float = 1.0) -> None:
        self.amount = float(amount)
        self.seen: list[np.ndarray] = []

    def mutate_batch(
        self,
        candidates_batch: np.ndarray,
        mutate_range: tuple,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        del mutate_range, rng
        values = np.asarray(candidates_batch, dtype=float)
        self.seen.append(values.copy())
        return values + self.amount


class _FixedVariation(Variation):
    def __init__(self, batches: list[Any]) -> None:
        self.batches = [np.asarray(batch, dtype=float).copy() for batch in batches]
        self.index = 0

    def make(
        self,
        x: np.ndarray,
        subproblems: np.ndarray,
        parent_pools: Any,
        bounds: tuple[np.ndarray, np.ndarray] | None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        del x, parent_pools, bounds, rng
        row = self.batches[min(self.index, len(self.batches) - 1)]
        self.index += 1
        return np.asarray(row, dtype=float)[np.asarray(subproblems, dtype=np.intp)]


class _RecordingSubproblems(Variation):
    def __init__(self) -> None:
        self.seen: list[list[int]] = []
        self.parent_pools: list[list[np.ndarray]] = []

    def make(
        self,
        x: np.ndarray,
        subproblems: np.ndarray,
        parent_pools: Any,
        bounds: tuple[np.ndarray, np.ndarray] | None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        del bounds, rng
        selected = np.asarray(subproblems, dtype=np.intp)
        self.seen.append(selected.tolist())
        self.parent_pools.append(
            [np.asarray(pool, dtype=np.int64).copy() for pool in list(parent_pools)]
        )
        return np.asarray(x, dtype=float)[selected].copy()


class _ShufflingVariation(Variation):
    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self.seen: list[list[int]] = []

    def make(
        self,
        x: np.ndarray,
        subproblems: np.ndarray,
        parent_pools: Any,
        bounds: tuple[np.ndarray, np.ndarray] | None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        del bounds, rng
        self.seen.append(np.asarray(subproblems)[::-1].tolist())
        for pool in parent_pools:
            pool[:] = np.asarray(pool)[::-1]
        subproblems[:] = np.asarray(subproblems)[::-1]
        return np.zeros((len(subproblems), self.dimension), dtype=float)


class _ZeroVariation(Variation):
    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self.counts: list[int] = []

    def make(
        self,
        x: np.ndarray,
        subproblems: np.ndarray,
        parent_pools: Any,
        bounds: tuple[np.ndarray, np.ndarray] | None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        del x, parent_pools, bounds, rng
        count = len(subproblems)
        self.counts.append(count)
        return np.zeros((count, self.dimension), dtype=float)


class _BadShapeVariation(Variation):
    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self.fail = True
        self.calls = 0

    def make(
        self,
        x: np.ndarray,
        subproblems: np.ndarray,
        parent_pools: Any,
        bounds: tuple[np.ndarray, np.ndarray] | None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        del parent_pools, bounds, rng
        self.calls += 1
        selected = np.asarray(subproblems, dtype=np.intp)
        if self.fail:
            return np.zeros((len(selected) + 1, self.dimension), dtype=float)
        return np.asarray(x, dtype=float)[selected].copy()


def test_variation_contract_and_moead_argument_validation() -> None:
    assert inspect.isabstract(Variation)
    with pytest.raises(TypeError):
        Variation()  # ty: ignore[abstract-class-instantiation]

    weights = _weights(4)
    variation = _variation()
    algorithm = MOEAD(weights, variation, n_neighbors=2)
    assert algorithm.weights.flags.writeable is False
    with pytest.raises(ValueError):
        algorithm.weights[0, 0] = 1.0
    assert isinstance(algorithm.decomposition, Tchebycheff)
    assert algorithm.n_neighbors == 2
    assert algorithm.neighbor_mating_prob == pytest.approx(1.0)
    assert algorithm.max_replaced is None

    weighted = WeightedSum()
    assert (
        MOEAD(weights, variation, decomposition=weighted, n_neighbors=2).decomposition
        is weighted
    )
    pbi = PBI(theta=4.0)
    assert (
        MOEAD(weights, variation, decomposition=pbi, n_neighbors=2).decomposition is pbi
    )

    invalid_weights = [
        np.asarray([[-1.0, 1.0], [0.0, 1.0]]),
        np.asarray([[np.nan, 1.0], [0.0, 1.0]]),
        np.asarray([[np.inf, 1.0], [0.0, 1.0]]),
        np.asarray([[0.0, 0.0], [0.0, 1.0]]),
        np.asarray([[1.0, 0.0]]),
        np.ones((2, 1)),
        np.ones(4),
        np.asarray([[True, False], [False, True]]),
    ]
    for bad in invalid_weights:
        with pytest.raises(ConfigurationError):
            MOEAD(bad, variation, n_neighbors=1)

    with pytest.raises(ConfigurationError):
        MOEAD(weights, variation, decomposition=object(), n_neighbors=2)
    retained_ideal = np.asarray([0.25, 0.75])
    retained_mapping = np.asarray([11, 12, 13, 14], dtype=np.int64)
    neighbourhood = algorithm._neighbourhood.copy()
    algorithm._ideal = retained_ideal.copy()
    algorithm._subproblem_ids = retained_mapping.copy()
    replacement_decomposition = PBI(theta=4.0)
    algorithm.set_params(decomposition=replacement_decomposition)
    assert algorithm.decomposition is replacement_decomposition
    np.testing.assert_allclose(algorithm._ideal, retained_ideal)
    np.testing.assert_array_equal(algorithm._subproblem_ids, retained_mapping)
    np.testing.assert_array_equal(algorithm._neighbourhood, neighbourhood)
    with pytest.raises(ConfigurationError):
        algorithm.set_params(decomposition=object())
    assert algorithm.decomposition is replacement_decomposition
    with pytest.raises(ConfigurationError):
        MOEAD(weights, Uniform(), n_neighbors=2)

    for bad in (0, -1, 5, True, 1.5, "2"):
        with pytest.raises(ValidationError):
            MOEAD(weights, variation, n_neighbors=bad)
    for bad in (0.0, -0.1, 1.1, float("nan"), True, "0.5"):
        with pytest.raises(ValidationError):
            MOEAD(weights, variation, n_neighbors=2, neighbor_mating_prob=bad)
    for bad in (0, -1, 1.5, True, "2"):
        with pytest.raises(ValidationError):
            MOEAD(weights, variation, n_neighbors=2, max_replaced=bad)
    with pytest.raises(ValidationError):
        algorithm.set_params(neighbor_mating_prob=0.0)
    assert algorithm.neighbor_mating_prob == pytest.approx(1.0)
    with pytest.raises(ValidationError):
        algorithm.set_params(max_replaced=0)
    assert algorithm.max_replaced is None
    algorithm.set_params(neighbor_mating_prob=0.5, max_replaced=2)
    assert algorithm.neighbor_mating_prob == pytest.approx(0.5)
    assert algorithm.max_replaced == 2


def test_check_problem_refuses_mismatched_weights_categories_and_population_size(
    checked_runtime: Any,
) -> None:
    variation = _variation()
    weights = _weights(2)

    three_objective = Problem(
        lambda x: np.asarray([float(x[0]), float(x[1]), float(x[0] + x[1])]),
        dim=2,
        n_obj=3,
        direction=np.asarray([-1.0, -1.0, -1.0]),
        lb=[0.0, 0.0],
        ub=[1.0, 1.0],
    )
    optimizer = _optimizer(three_objective, MOEAD(weights, variation, n_neighbors=2))
    with pytest.raises(ConfigurationError) as raised:
        optimizer.create_runtime(seed=0)
    assert "2" in str(raised.value)
    assert "3" in str(raised.value)

    single_objective = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.asarray([-1.0]),
        lb=[0.0, 0.0],
        ub=[1.0, 1.0],
    )
    optimizer = _optimizer(single_objective, MOEAD(weights, variation, n_neighbors=2))
    with pytest.raises(ConfigurationError) as raised:
        optimizer.create_runtime(seed=0)
    assert "2" in str(raised.value)
    assert "1" in str(raised.value)

    mismatch = _optimizer(
        sl.benchmarks.zdt1(n_var=3),
        MOEAD(_weights(3), variation, n_neighbors=2),
        initializer=LHS(2, 2),
    )
    with (
        checked_runtime(mismatch, seed=0) as runtime,
        pytest.raises(ConfigurationError) as raised,
    ):
        runtime.run()
    assert "3" in str(raised.value)
    assert "2" in str(raised.value)

    categorical = Problem(
        lambda x: np.asarray([float(x[0]), 1.0 - float(x[0])]),
        dim=2,
        n_obj=2,
        direction=np.asarray([-1.0, -1.0]),
        variables=[
            ContinuousVariable(0.0, 1.0),
            CategoricalVariable(["a", "b"]),
        ],
    )
    optimizer = _optimizer(categorical, MOEAD(weights, variation, n_neighbors=2))
    with pytest.raises(ConfigurationError, match="categorical"):
        optimizer.create_runtime(seed=0)


def test_variation_formulas_and_runtime_parameters() -> None:
    x = np.asarray([[0.0, 0.0], [2.0, 2.0], [4.0, 4.0]])
    subproblems = np.asarray([0, 2])

    crossover = _RecordingCrossover()
    mutation = _RecordingMutation(amount=1.0)
    genetic = GeneticVariation(crossover, mutation)
    result = genetic.make(
        x,
        subproblems,
        [np.asarray([0, 1]), np.asarray([2, 1])],
        (np.asarray([0.0, 0.0]), np.asarray([10.0, 10.0])),
        rng=_FakeRNG([[0, 1], [2, 1]], parent_pools=[[0, 1], [1, 2]]),  # type: ignore[arg-type]
    )
    np.testing.assert_allclose(result, [[1.0, 1.0], [5.0, 5.0]])
    assert len(crossover.parent_groups) == 1
    np.testing.assert_allclose(
        crossover.parent_groups[0],
        [[[0.0, 0.0], [2.0, 2.0]], [[4.0, 4.0], [2.0, 2.0]]],
    )
    np.testing.assert_allclose(mutation.seen[0], [[0.0, 0.0], [4.0, 4.0]])

    zero_crossover = _RecordingCrossover(blend=1.0, prob=0.0)
    zero_mutation = _RecordingMutation(amount=1.0)
    zero_genetic = GeneticVariation(zero_crossover, zero_mutation)
    zero_result = zero_genetic.make(
        x,
        subproblems,
        [np.asarray([0, 1]), np.asarray([2, 1])],
        None,
        rng=_FakeRNG(
            [[0, 1], [2, 1]], parent_pools=[[0, 1], [1, 2]], random_values=0.0
        ),  # type: ignore[arg-type]
    )
    np.testing.assert_allclose(zero_result, [[1.0, 1.0], [5.0, 5.0]])
    assert zero_crossover.parent_groups == []
    np.testing.assert_allclose(zero_mutation.seen[0], [[0.0, 0.0], [4.0, 4.0]])

    partial_crossover = _RecordingCrossover(blend=1.0)
    partial_crossover.prob = 0.5
    partial_mutation = _RecordingMutation(amount=1.0)
    partial_genetic = GeneticVariation(partial_crossover, partial_mutation)
    partial_result = partial_genetic.make(
        x,
        subproblems,
        [np.asarray([0, 1]), np.asarray([2, 1])],
        None,
        rng=_FakeRNG(
            [[0, 1], [2, 1]],
            parent_pools=[[0, 1], [1, 2]],
            random_values=[0.1, 0.9],
        ),  # type: ignore[arg-type]
    )
    np.testing.assert_allclose(partial_result, [[3.0, 3.0], [5.0, 5.0]])
    assert len(partial_crossover.parent_groups) == 1
    np.testing.assert_allclose(
        partial_crossover.parent_groups[0], [[[0.0, 0.0], [2.0, 2.0]]]
    )
    np.testing.assert_allclose(partial_mutation.seen[0], [[2.0, 2.0], [4.0, 4.0]])

    with pytest.raises(ValidationError, match="2 distinct"):
        genetic.make(
            x,
            subproblems,
            [np.asarray([0]), np.asarray([0])],
            None,
            rng=_FakeRNG([[0, 0], [0, 0]]),  # type: ignore[arg-type]
        )
    with pytest.raises(ConfigurationError):
        GeneticVariation(Uniform(), Polynomial(eta=20.0))
    with pytest.raises(ConfigurationError, match="n_parents"):
        GeneticVariation(_TernaryCrossover(), Polynomial(eta=20.0))

    differential = DifferentialVariation(F=0.5, CR=0.0)
    bounds = (np.asarray([0.0, 0.0]), np.asarray([1.5, 1.5]))
    cr_zero = differential.make(
        x,
        np.asarray([0, 1]),
        [np.asarray([0, 2]), np.asarray([0, 1])],
        bounds,
        rng=_FakeRNG(
            [[2, 0], [0, 1]],
            parent_pools=[[0, 2], [0, 1]],
            random_values=1.0,
            forced=1,
        ),  # type: ignore[arg-type]
    )
    np.testing.assert_allclose(cr_zero, [[0.0, 1.5], [1.5, 1.0]])

    mutation = _RecordingMutation(amount=0.0)
    differential = DifferentialVariation(mutation, F=0.5, CR=1.0)
    cr_one = differential.make(
        x,
        np.asarray([0, 1]),
        [np.asarray([0, 2]), np.asarray([0, 1])],
        bounds,
        rng=_FakeRNG(
            [[2, 0], [0, 1]],
            parent_pools=[[0, 2], [0, 1]],
            random_values=0.0,
            forced=1,
        ),  # type: ignore[arg-type]
    )
    np.testing.assert_allclose(cr_one, [[1.5, 1.5], [1.0, 1.0]])
    np.testing.assert_allclose(mutation.seen[0], [[1.5, 1.5], [1.0, 1.0]])

    with pytest.raises(ValidationError):
        differential.set_params(F=-1.0)
    assert pytest.approx(0.5) == differential.F
    with pytest.raises(ValidationError):
        differential.set_params(CR=1.5)
    assert pytest.approx(1.0) == differential.CR
    differential.set_params(F=0.7, CR=0.4)
    assert pytest.approx(0.7) == differential.F
    assert pytest.approx(0.4) == differential.CR
    with pytest.raises(ConfigurationError):
        DifferentialVariation(mutation=SBX(0.9, 15.0))


def test_moead_state_survives_copy_pickle_spec_and_preset_after_runtime_changes(
    tmp_path: Path, checked_runtime: Any
) -> None:
    problem = sl.benchmarks.zdt1(n_var=4)
    weights = _weights(6)
    algorithm = MOEAD(
        weights,
        DifferentialVariation(Polynomial(eta=20.0, prob_var=0.3), F=0.5, CR=0.5),
        decomposition=PBI(theta=4.0),
        n_neighbors=4,
    )
    optimizer = _optimizer(
        problem, algorithm, initializer=LHS(6, 6), termination=max_gen(8)
    )
    with checked_runtime(optimizer, seed=4, on_rejection="stop") as runtime:
        runtime.step()
        runtime.step()
        runtime.request(SetParameter("strategy.algorithm", "neighbor_mating_prob", 0.5))
        runtime.request(SetParameter("strategy.algorithm", "max_replaced", 2))
        runtime.request(SetParameter("strategy.algorithm.variation", "F", 0.7))
        runtime.request(SetParameter("strategy.algorithm.variation", "CR", 0.8))
        before_algorithm = runtime.optimizer.strategy.algorithm
        before_ideal = np.asarray(before_algorithm._ideal, dtype=float).copy()
        before_mapping = np.asarray(
            before_algorithm._subproblem_ids, dtype=np.int64
        ).copy()
        before_neighbourhood = before_algorithm._neighbourhood.copy()
        runtime.request(
            SetParameter("strategy.algorithm", "decomposition", PBI(theta=2.5))
        )
        runtime.step()
        placed = runtime.optimizer.strategy.algorithm
        assert placed is before_algorithm
        assert placed.weights.flags.writeable is False
        assert placed.neighbor_mating_prob == pytest.approx(0.5)
        assert placed.max_replaced == 2
        assert pytest.approx(0.7) == placed.variation.F
        assert pytest.approx(0.8) == placed.variation.CR
        assert isinstance(placed.decomposition, PBI)
        assert placed.decomposition.theta == pytest.approx(2.5)
        np.testing.assert_array_equal(placed._neighbourhood, before_neighbourhood)
        assert placed._ideal is not None
        assert placed._subproblem_ids is not None
        assert np.all(np.asarray(placed._ideal) <= before_ideal + 1e-12)
        assert placed._subproblem_ids.shape == before_mapping.shape
        assert placed._subproblem_ids.shape == (6,)
        population_ids = set(
            runtime.optimizer.observation.population.get_array("id").tolist()
        )
        assert set(placed._subproblem_ids.tolist()) <= population_ids
        expected_ideal = np.asarray(placed._ideal, dtype=float).copy()
        expected_mapping = np.asarray(placed._subproblem_ids, dtype=np.int64).copy()

        duplicates = (
            copy.copy(placed),
            copy.deepcopy(placed),
            pickle.loads(pickle.dumps(placed)),
        )
        for duplicate in duplicates:
            assert type(duplicate) is MOEAD
            assert duplicate.weights.flags.writeable is False
            np.testing.assert_allclose(duplicate.weights, placed.weights)
            np.testing.assert_allclose(duplicate._ideal, expected_ideal)
            np.testing.assert_array_equal(duplicate._subproblem_ids, expected_mapping)
            assert duplicate.neighbor_mating_prob == pytest.approx(0.5)
            assert duplicate.max_replaced == 2
            assert isinstance(duplicate.decomposition, PBI)
            assert duplicate.decomposition.theta == pytest.approx(2.5)
            assert isinstance(duplicate.variation, DifferentialVariation)
            assert pytest.approx(0.7) == duplicate.variation.F
            assert pytest.approx(0.8) == duplicate.variation.CR

        spec = to_spec(placed)
        rebuilt = build(spec)
        assert type(rebuilt) is MOEAD
        assert rebuilt.weights.flags.writeable is False
        np.testing.assert_allclose(rebuilt.weights, placed.weights)
        assert rebuilt.neighbor_mating_prob == pytest.approx(0.5)
        assert rebuilt.max_replaced == 2
        assert isinstance(rebuilt.decomposition, PBI)
        assert rebuilt.decomposition.theta == pytest.approx(2.5)
        assert isinstance(rebuilt.variation, DifferentialVariation)
        assert pytest.approx(0.7) == rebuilt.variation.F
        assert pytest.approx(0.8) == rebuilt.variation.CR
        assert rebuilt._ideal is None
        assert rebuilt._subproblem_ids is None

    configured = MOEAD(
        weights,
        _variation(),
        decomposition=PBI(theta=3.5),
        n_neighbors=4,
        neighbor_mating_prob=0.5,
        max_replaced=2,
    )
    configured.set_params(neighbor_mating_prob=0.75, max_replaced=1)
    preset_optimizer = _optimizer(
        sl.benchmarks.zdt1(n_var=4),
        configured,
        initializer=LHS(6, 6),
        termination=max_gen(1),
    )
    path = save_preset(preset_optimizer, tmp_path / "moead.yaml")
    loaded = load_preset(path)
    loaded_optimizer = Optimizer(sl.benchmarks.zdt1(n_var=4), **loaded)
    loaded_algorithm = loaded_optimizer.strategy.algorithm
    assert type(loaded_algorithm) is MOEAD
    assert loaded_algorithm.weights.flags.writeable is False
    np.testing.assert_allclose(loaded_algorithm.weights, weights)
    assert loaded_algorithm.neighbor_mating_prob == pytest.approx(0.75)
    assert loaded_algorithm.max_replaced == 1
    assert isinstance(loaded_algorithm.decomposition, PBI)
    assert loaded_algorithm.decomposition.theta == pytest.approx(3.5)
    assert isinstance(loaded_algorithm.variation, GeneticVariation)
    assert "type: decomposition.PBI" in path.read_text(encoding="utf-8")

    dotted_spec = {
        "type": "saealib.decomposition.PBI",
        "params": {"theta": 3.5},
    }
    assert build(dotted_spec).theta == pytest.approx(3.5)
    dotted_document = {
        "schema_version": 4,
        "strategy": {
            "type": "strategy.Direct",
            "params": {
                "algorithm": {
                    "type": "algorithm.MOEAD",
                    "params": {
                        "weights": weights.tolist(),
                        "variation": to_spec(_variation()),
                        "decomposition": dotted_spec,
                        "n_neighbors": 2,
                    },
                }
            },
        },
    }
    dotted_loaded = load_preset(dotted_document)
    dotted_algorithm = dotted_loaded["strategy"].algorithm
    assert isinstance(dotted_algorithm.decomposition, PBI)
    assert dotted_algorithm.decomposition.theta == pytest.approx(3.5)


def test_moead_transition_carries_ideal_and_subproblem_state(
    checked_runtime: Any,
) -> None:
    problem = sl.benchmarks.zdt1(n_var=4)
    weights = _weights(4)
    optimizer = _optimizer(
        problem,
        MOEAD(weights, _variation(), n_neighbors=2, max_replaced=1),
        initializer=LHS(4, 4),
        termination=max_gen(6),
    )
    with checked_runtime(optimizer, seed=5, on_rejection="stop") as runtime:
        runtime.step()
        runtime.step()
        placed = runtime.optimizer.strategy.algorithm
        assert len(runtime.optimizer.observation.population) == len(weights)
        old_ideal = np.asarray(placed._ideal, dtype=float).copy()
        old_mapping = np.asarray(placed._subproblem_ids, dtype=np.int64).copy()

        carried_state: list[np.ndarray] = []

        def carry(context: Any) -> None:
            context.incoming._ideal = context.outgoing._ideal.copy()
            context.incoming._subproblem_ids = context.outgoing._subproblem_ids.copy()
            carried_state.append(context.incoming._ideal.copy())
            carried_state.append(context.incoming._subproblem_ids.copy())

        replacement = MOEAD(weights, _variation(), n_neighbors=2)
        runtime.request(
            ReplaceComponent(
                "strategy.algorithm",
                replacement,
                transition=Transition.from_function(carry),
            )
        )
        runtime.step()
        carried = runtime.optimizer.strategy.algorithm
        assert carried is not placed
        assert type(carried) is MOEAD
        np.testing.assert_allclose(carried_state[0], old_ideal)
        np.testing.assert_array_equal(carried_state[1], old_mapping)
        assert np.all(carried._ideal <= old_ideal + 1e-12)
        runtime.step()


def test_moead_initial_mapping_uses_creation_order() -> None:
    algorithm = MOEAD(_weights(3), _variation(), n_neighbors=2)
    population = _moead_population(
        [[0.1, 0.1], [0.5, 0.5], [0.9, 0.9]],
        [[0.1, 0.1], [0.5, 0.5], [0.9, 0.9]],
        [30, 10, 20],
    )
    np.testing.assert_array_equal(algorithm._mapping_for(population), [10, 20, 30])


@pytest.mark.parametrize("mode", ["continue", "stop"])
def test_moead_refused_parameter_and_component_changes_are_atomic(
    mode: str, checked_runtime: Any
) -> None:
    problem = sl.benchmarks.zdt1(n_var=4)
    weights = _weights(4)
    algorithm = MOEAD(weights, _variation(), n_neighbors=2)
    optimizer = _optimizer(
        problem, algorithm, initializer=LHS(4, 4), termination=max_gen(12)
    )
    with checked_runtime(optimizer, seed=11, on_rejection=mode) as runtime:
        runtime.step()
        runtime.step()
        placed = runtime.optimizer.strategy.algorithm
        old_mating = placed.neighbor_mating_prob
        old_replaced = placed.max_replaced
        old_variation = placed.variation
        old_crossover = placed.variation.crossover
        old_decomposition = placed.decomposition
        old_ideal = np.asarray(placed._ideal, dtype=float).copy()
        old_mapping = np.asarray(placed._subproblem_ids, dtype=np.int64).copy()

        runtime.request(SetParameter("strategy.algorithm", "neighbor_mating_prob", 1.5))
        _reject_step(runtime, mode)
        assert placed.neighbor_mating_prob == old_mating
        if mode == "stop":
            np.testing.assert_allclose(placed._ideal, old_ideal)
            np.testing.assert_array_equal(placed._subproblem_ids, old_mapping)
        runtime.request(SetParameter("strategy.algorithm", "max_replaced", 0))
        _reject_step(runtime, mode)
        assert placed.max_replaced is old_replaced

        runtime.request(ReplaceComponent("strategy.algorithm.variation", Uniform()))
        _reject_step(runtime, mode)
        assert runtime.optimizer.strategy.algorithm.variation is old_variation
        runtime.request(
            ReplaceComponent("strategy.algorithm.variation.crossover", Uniform())
        )
        _reject_step(runtime, mode)
        assert runtime.optimizer.strategy.algorithm.variation.crossover is old_crossover
        runtime.request(
            ReplaceComponent(
                "strategy.algorithm.variation.crossover", _TernaryCrossover()
            )
        )
        _reject_step(runtime, mode)
        assert runtime.optimizer.strategy.algorithm.variation.crossover is old_crossover

        runtime.request(
            SetParameter("strategy.algorithm", "decomposition", "not a decomposition")
        )
        _reject_step(runtime, mode)
        assert runtime.optimizer.strategy.algorithm.decomposition is old_decomposition
        current_algorithm = runtime.optimizer.strategy.algorithm
        current_ids = set(
            runtime.optimizer.observation.population.get_array("id").tolist()
        )
        assert set(current_algorithm._subproblem_ids.tolist()) <= current_ids

        runtime.request(SetParameter("strategy.algorithm", "neighbor_mating_prob", 0.6))
        runtime.request(SetParameter("strategy.algorithm", "max_replaced", 2))
        runtime.step()
        placed = runtime.optimizer.strategy.algorithm
        assert placed.neighbor_mating_prob == pytest.approx(0.6)
        assert placed.max_replaced == 2

        runtime.request(
            SetParameter("strategy.algorithm", "decomposition", PBI(theta=3.0))
        )
        runtime.step()
        placed = runtime.optimizer.strategy.algorithm
        assert isinstance(placed.decomposition, PBI)
        assert placed.decomposition.theta == pytest.approx(3.0)
        assert type(placed) is MOEAD
        runtime.step()


def test_moead_rollback_on_failed_tell_and_clean_retry(checked_runtime: Any) -> None:
    problem = sl.benchmarks.zdt1(n_var=4)
    weights = _weights(4)
    calls = {"count": 0}
    fail = {"enabled": True}

    class FailingMOEAD(MOEAD):
        def tell(
            self,
            population: Any,
            offspring: Any,
            feedback: Any,
            *,
            comparator: Any,
        ) -> Any:
            calls["count"] += 1
            if calls["count"] == 2 and fail["enabled"]:
                self._ideal = np.full_like(self._ideal, -999.0)
                self._subproblem_ids = np.zeros_like(self._subproblem_ids)
                self._mating_local = {999: False}
                self.decomposition = PBI(theta=99.0)
                raise RuntimeError("deliberate tell failure")
            return super().tell(population, offspring, feedback, comparator=comparator)

    failing_optimizer = _optimizer(
        problem,
        FailingMOEAD(weights, _variation(), n_neighbors=2),
        initializer=LHS(4, 4),
        termination=max_gen(5),
    )
    baseline_optimizer = _optimizer(
        sl.benchmarks.zdt1(n_var=4),
        MOEAD(weights, _variation(), n_neighbors=2),
        initializer=LHS(4, 4),
        termination=max_gen(5),
    )
    with checked_runtime(baseline_optimizer, seed=7) as baseline:
        baseline.run()
    baseline_state = baseline.optimizer.observation

    with checked_runtime(failing_optimizer, seed=7) as runtime:
        runtime.step()
        runtime.step()
        placed = runtime.optimizer.strategy.algorithm
        assert placed._ideal is not None
        assert placed._subproblem_ids is not None
        assert isinstance(placed.decomposition, Tchebycheff)
        before_ideal = np.asarray(placed._ideal, dtype=float).copy()
        before_mapping = np.asarray(placed._subproblem_ids, dtype=np.int64).copy()
        before_mating = dict(placed._mating_local)
        assert before_mating
        with pytest.raises(RuntimeError, match="deliberate tell failure"):
            runtime.step()
        after_ideal = np.asarray(placed._ideal, dtype=float)
        after_mapping = np.asarray(placed._subproblem_ids, dtype=np.int64)
        np.testing.assert_allclose(after_ideal, before_ideal)
        np.testing.assert_array_equal(after_mapping, before_mapping)
        assert placed._mating_local == before_mating
        assert isinstance(placed.decomposition, Tchebycheff)
        fail["enabled"] = False
        runtime.run()
        failed_state = runtime.optimizer.observation
    assert failed_state.fe == baseline_state.fe
    np.testing.assert_allclose(failed_state.population.f, baseline_state.population.f)
    np.testing.assert_allclose(failed_state.population.x, baseline_state.population.x)


def test_moead_islands_run_without_warnings(checked_runtime: Any) -> None:
    problem = sl.benchmarks.zdt1(n_var=4)
    weights = _weights(4)
    islands = [
        Optimizer(
            problem.derive(),
            strategy=Direct(
                algorithm=MOEAD(weights.copy(), _variation(), n_neighbors=2)
            ),
            initializer=LHS(4, 4),
            termination=max_gen(4),
        )
        for _ in range(3)
    ]
    root = Islands(
        islands,
        problem=problem,
        migration_interval=1,
        migration_size=1,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with checked_runtime(root, seed=3) as runtime:
            runtime.run()
            for island in runtime.optimizer.islands:
                algorithm = island.strategy.algorithm
                ids = set(island.observation.population.get_array("id").tolist())
                assert set(algorithm._subproblem_ids.tolist()) <= ids
    assert [str(item.message) for item in caught] == []


def test_moead_refuses_steady_state_and_partial_completion() -> None:
    problem = sl.benchmarks.zdt1(n_var=4)
    algorithm = MOEAD(_weights(4), _variation(), n_neighbors=2)
    assert algorithm._allows_concurrent_asks is False
    assert algorithm._requires_complete_batch is True
    with pytest.raises(ConfigurationError, match="refill"):
        SteadyState(algorithm=algorithm)

    strategy = Direct(algorithm=MOEAD(_weights(4), _variation(), n_neighbors=2))
    strategy.completion = "partial_allowed"
    optimizer = _optimizer(
        problem,
        strategy.algorithm,
        initializer=LHS(4, 4),
        termination=max_gen(1),
        strategy=strategy,
    )
    with pytest.raises(ConfigurationError, match=r"complete-batch|partial"):
        optimizer.create_runtime(seed=0)


@pytest.mark.parametrize("strategy_name", ["individual_based", "preselection"])
def test_moead_supports_partial_feedback_from_surrogate_strategies(
    strategy_name: str, checked_runtime: Any
) -> None:
    problem = sl.benchmarks.zdt1(n_var=4)
    algorithm = MOEAD(_weights(4), _variation(), n_neighbors=2)
    if strategy_name == "individual_based":
        strategy: Any = IndividualBased(
            0.4,
            algorithm=algorithm,
            surrogate_manager=Global(RBF(kernel=Gaussian())),
            acquisition=MeanPrediction(),
            feedback=TrueOnly(),
        )
    else:
        strategy = PreSelection(
            4,
            1,
            algorithm=algorithm,
            surrogate_manager=Global(RBF(kernel=Gaussian())),
            acquisition=MeanPrediction(),
        )
    optimizer = _optimizer(
        problem,
        algorithm,
        initializer=LHS(4, 4),
        termination=max_gen(3),
        strategy=strategy,
    )
    with checked_runtime(optimizer, seed=9) as runtime:
        runtime.run()
        observation = runtime.optimizer.observation
        placed = runtime.optimizer.strategy.algorithm
        ids = set(observation.population.get_array("id").tolist())
        assert placed._subproblem_ids is not None
        assert placed._subproblem_ids.shape == (4,)
        assert set(placed._subproblem_ids.tolist()) <= ids
        assert observation.fe >= 4


def test_moead_duplicate_weight_diagonal_is_first_neighbour() -> None:
    algorithm = MOEAD(
        np.asarray([[1.0, 0.0], [1.0, 0.0]]),
        _variation(),
        n_neighbors=1,
    )

    np.testing.assert_array_equal(algorithm._neighbourhood[1], [1])


def test_moead_population_change_prefers_added_ids_for_remapping() -> None:
    weights = _weights(4)
    algorithm = MOEAD(weights, _variation(), n_neighbors=2)
    algorithm._subproblem_ids = np.asarray([10, 11, 12, 13], dtype=np.int64)
    population = _moead_population(
        [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]],
        [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]],
        [11, 12, 13, 20],
    )

    algorithm.on_population_change(
        population,
        np.asarray([10], dtype=np.int64),
        np.asarray([20], dtype=np.int64),
    )

    assert algorithm._subproblem_ids is not None
    assert algorithm._subproblem_ids[0] == 20


def test_moead_replacement_advice_recommends_set_parameter(
    checked_runtime: Any,
) -> None:
    problem = sl.benchmarks.zdt1(n_var=4)
    optimizer = _optimizer(
        problem,
        MOEAD(_weights(4), _variation(), n_neighbors=2),
        initializer=LHS(4, 4),
        termination=max_gen(4),
    )
    with checked_runtime(optimizer, seed=13, on_rejection="stop") as runtime:
        runtime.step()
        with pytest.raises(ConfigurationError) as rejected:
            runtime.request(ReplaceComponent("strategy.algorithm.decomposition", PBI()))

    assert 'SetParameter("strategy.algorithm", "decomposition", value)' in str(
        rejected.value
    )


def test_moead_partial_feedback_maps_delivered_values_deterministically() -> None:
    problem = Problem(
        lambda x: np.asarray(x, dtype=float),
        dim=2,
        n_obj=2,
        direction=np.asarray([-1.0, -1.0]),
        lb=[0.0, 0.0],
        ub=[5.0, 5.0],
    )
    weights = _weights(4)
    initial_x = np.asarray([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]])
    initial_ids = np.asarray([10, 11, 12, 13], dtype=np.int64)

    def run_partial(
        subproblems: list[int], child_ids: list[int], child_x: list[list[float]]
    ) -> tuple[list[int], np.ndarray]:
        algorithm = MOEAD(
            weights,
            _variation(),
            decomposition=WeightedSum(),
            n_neighbors=2,
            max_replaced=1,
        )
        algorithm._mating_local = {0: True, 2: True}
        population = _moead_population(initial_x, initial_x, initial_ids)
        offspring = _moead_population(
            child_x,
            child_x,
            child_ids,
            subproblem=subproblems,
        )
        with sl.standalone(algorithm, problem=problem, rng=np.random.default_rng(0)):
            algorithm.tell(
                population,
                offspring,
                _feedback_result(child_ids, child_x),
                comparator=None,
            )
        assert algorithm._ideal is not None
        assert algorithm._subproblem_ids is not None
        return algorithm._subproblem_ids.tolist(), np.asarray(
            algorithm._ideal, dtype=float
        ).copy()

    first_mapping, first_ideal = run_partial([2, 0], [20, 21], [[0.5, 0.5], [0.1, 0.3]])
    second_mapping, second_ideal = run_partial(
        [0, 2], [21, 20], [[0.1, 0.3], [0.5, 0.5]]
    )
    assert first_mapping == [21, 11, 20, 13]
    assert second_mapping == first_mapping
    np.testing.assert_allclose(first_ideal, [0.1, 0.3])
    np.testing.assert_allclose(second_ideal, first_ideal)

    def run_competing_children(child_ids: list[int]) -> list[int]:
        algorithm = MOEAD(
            np.asarray([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]),
            _variation(),
            decomposition=WeightedSum(),
            n_neighbors=3,
            max_replaced=1,
        )
        algorithm._mating_local = {0: True}
        target_f = np.asarray([[0.8, 0.8], [0.6, 0.6], [0.4, 0.4]])
        child_f_by_id = {40: [0.1, 0.9], 41: [0.2, 0.7]}
        child_f = [child_f_by_id[child_id] for child_id in child_ids]
        population = _moead_population(
            [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], target_f, [10, 11, 12]
        )
        offspring = _moead_population(
            [[4.0, 4.0], [5.0, 5.0]], child_f, child_ids, subproblem=[0, 0]
        )
        with sl.standalone(algorithm, problem=problem, rng=np.random.default_rng(0)):
            algorithm.tell(
                population,
                offspring,
                _feedback_result(child_ids, child_f),
                comparator=None,
            )
        assert algorithm._subproblem_ids is not None
        return algorithm._subproblem_ids.tolist()

    assert run_competing_children([40, 41]) == [40, 41, 12]
    assert run_competing_children([41, 40]) == [40, 11, 12]

    far_f = np.asarray([[3.0, 2.1]])
    outcomes: list[list[int]] = []
    for local in (True, False):
        algorithm = MOEAD(
            weights,
            _variation(),
            decomposition=WeightedSum(),
            n_neighbors=2,
            max_replaced=1,
        )
        algorithm._mating_local = {0: local}
        population = _moead_population(initial_x, initial_x, initial_ids)
        offspring = _moead_population(far_f, far_f, [30], subproblem=[0])
        with sl.standalone(algorithm, problem=problem, rng=np.random.default_rng(0)):
            algorithm.tell(
                population,
                offspring,
                _feedback_result([30], far_f),
                comparator=None,
            )
        assert algorithm._subproblem_ids is not None
        outcomes.append(algorithm._subproblem_ids.tolist())
    assert outcomes[0] == [10, 11, 12, 13]
    changed = [
        index
        for index, (old, new) in enumerate(
            zip(initial_ids.tolist(), outcomes[1], strict=True)
        )
        if old != new
    ]
    assert len(changed) == 1
    assert changed[0] in {2, 3}
    assert outcomes[1][changed[0]] == 30


def test_moead_asks_all_subproblems_even_when_fewer_children_requested(
    checked_runtime: Any,
) -> None:
    problem = sl.benchmarks.zdt1(n_var=3)
    weights = _weights(3)
    variation = _RecordingSubproblems()
    algorithm = MOEAD(weights, variation, n_neighbors=2)
    strategy = Direct(1, algorithm=algorithm)
    optimizer = _optimizer(
        problem,
        algorithm,
        initializer=LHS(3, 3),
        termination=max_gen(5),
        strategy=strategy,
    )
    with checked_runtime(optimizer, seed=13) as runtime:
        runtime.run()
        placed = runtime.optimizer.strategy.algorithm
        assert placed.variation.seen == [[0, 1, 2]] * 5
        assert not hasattr(placed, "_rotation")
        assert placed._fixed_candidate_count() == 3


@pytest.mark.parametrize("strategy_name", ["direct", "individual_based"])
def test_moead_asks_every_subproblem_after_tell_compacts_population(
    strategy_name: str, checked_runtime: Any
) -> None:
    n_weights = 4
    steps = 3

    def objective(x: Any) -> np.ndarray:
        value = float(np.sum(np.asarray(x, dtype=float) ** 2))
        return np.asarray([value, value])

    problem = Problem(
        objective,
        dim=3,
        n_obj=2,
        direction=np.asarray([-1.0, -1.0]),
        lb=[-1.0, -1.0, -1.0],
        ub=[1.0, 1.0, 1.0],
    )
    variation = _ZeroVariation(3)
    algorithm = MOEAD(_weights(n_weights), variation, n_neighbors=n_weights)
    if strategy_name == "direct":
        strategy: Any = Direct(algorithm=algorithm)
    else:
        strategy = IndividualBased(
            1.0,
            algorithm=algorithm,
            surrogate_manager=Global(RBF(kernel=Gaussian())),
            acquisition=MeanPrediction(),
            feedback=TrueOnly(),
        )
    optimizer = _optimizer(
        problem,
        algorithm,
        initializer=FixedRows(
            [
                [0.5, 0.5, 0.5],
                [0.6, 0.6, 0.6],
                [0.7, 0.7, 0.7],
                [0.8, 0.8, 0.8],
            ]
        ),
        termination=max_fe(n_weights * (1 + steps)),
        strategy=strategy,
    )
    with checked_runtime(optimizer, seed=17, on_rejection="stop") as runtime:
        runtime.step()
        runtime.step()
        assert len(runtime.optimizer.observation.population) < n_weights
        runtime.run()
        assert runtime.optimizer.observation.fe == n_weights * (1 + steps)
        placed = runtime.optimizer.strategy.algorithm
        assert placed.variation.counts == [n_weights] * steps


@pytest.mark.parametrize(
    "make_decomposition",
    [Tchebycheff, WeightedSum, PBI],
    ids=["tchebycheff", "weighted_sum", "pbi"],
)
def test_moead_converges_on_zdt1_with_each_decomposition(
    make_decomposition: Any, checked_runtime: Any
) -> None:
    weights = _weights(20)
    problem = sl.benchmarks.zdt1(n_var=5)
    algorithm = MOEAD(
        weights,
        _variation(),
        decomposition=make_decomposition(),
        n_neighbors=20,
    )
    optimizer = _optimizer(
        problem,
        algorithm,
        initializer=LHS(20, 20),
        termination=max_fe(1200),
    )
    with checked_runtime(optimizer, seed=1) as runtime:
        runtime.run()
        observation = runtime.optimizer.observation
    rows = observation.population.get_array("f")
    assert np.all(np.isfinite(rows))
    assert _front_gap(rows) < 0.1


@pytest.mark.parametrize(
    ("label", "make_variation", "options", "threshold"),
    [
        (
            "original",
            lambda: GeneticVariation(
                SBX(prob=0.9, eta=15.0),
                Polynomial(eta=20.0, prob_var=0.3),
            ),
            {"neighbor_mating_prob": 1.0, "max_replaced": None},
            0.05,
        ),
        (
            "de",
            lambda: DifferentialVariation(
                Polynomial(eta=20.0, prob_var=0.3), F=0.5, CR=1.0
            ),
            {"neighbor_mating_prob": 0.9, "max_replaced": 2},
            0.05,
        ),
    ],
    ids=["original", "de"],
)
def test_moead_original_and_de_variation_converge_on_zdt1(
    label: str,
    make_variation: Any,
    options: dict[str, Any],
    threshold: float,
    checked_runtime: Any,
) -> None:
    weights = _weights(20)
    algorithm = MOEAD(
        weights,
        make_variation(),
        n_neighbors=20,
        **options,
    )
    optimizer = _optimizer(
        sl.benchmarks.zdt1(n_var=5),
        algorithm,
        initializer=LHS(20, 20),
        termination=max_fe(1500),
    )
    with checked_runtime(optimizer, seed=2) as runtime:
        runtime.run()
        observation = runtime.optimizer.observation
    rows = observation.population.get_array("f")
    assert _front_gap(rows) < threshold, label


def test_moead_maximization_tracks_min_frame_ideal(checked_runtime: Any) -> None:
    problem = _maximization_problem(3)
    weights = _weights(8)
    algorithm = MOEAD(weights, _variation(), n_neighbors=4)
    optimizer = _optimizer(
        problem,
        algorithm,
        initializer=LHS(8, 8),
        termination=max_fe(600),
    )
    with checked_runtime(optimizer, seed=3) as runtime:
        runtime.run()
        observation = runtime.optimizer.observation
        placed = runtime.optimizer.strategy.algorithm
        assert placed._ideal is not None
        assert np.all(placed._ideal <= 0.0)
        np.testing.assert_allclose(placed._ideal, -observation.archive.f.max(axis=0))


def test_moead_constraints_use_feasibility_first_and_feasible_ideal(
    checked_runtime: Any,
) -> None:
    problem = _constrained_problem()
    weights = _weights(2)
    variation = _FixedVariation(
        [
            [[0.05, 0.05], [0.05, 0.05]],
            [[0.5, 0.05], [0.5, 0.05]],
        ]
    )
    algorithm = MOEAD(weights, variation, n_neighbors=2, max_replaced=None)
    optimizer = _optimizer(
        problem,
        algorithm,
        initializer=FixedRows([[0.1, 0.1], [0.6, 0.1]]),
        termination=max_gen(3),
    )
    with checked_runtime(optimizer, seed=4) as runtime:
        runtime.step()
        runtime.step()
        placed = runtime.optimizer.strategy.algorithm
        np.testing.assert_allclose(placed._ideal, [0.6, 0.1], atol=1e-12)
        assert np.all(runtime.optimizer.observation.population.get_array("x") != 0.05)
        runtime.step()
        placed = runtime.optimizer.strategy.algorithm
        np.testing.assert_allclose(placed._ideal, [0.5, 0.05], atol=1e-12)
        rows = runtime.optimizer.observation.population.get_array("x")
        assert np.any(np.all(np.isclose(rows, [0.5, 0.05]), axis=1))


def test_moead_infeasible_smaller_cv_replaces_and_max_replaced_limits(
    checked_runtime: Any,
) -> None:
    problem = _constrained_problem()
    weights = _weights(2)
    variation = _FixedVariation(
        [
            [[0.05, 0.05], [0.05, 0.05]],
            [[0.22, 0.22], [0.22, 0.22]],
        ]
    )
    algorithm = MOEAD(weights, variation, n_neighbors=2, max_replaced=1)
    strategy = Direct(1, algorithm=algorithm)
    optimizer = _optimizer(
        problem,
        algorithm,
        initializer=FixedRows([[0.1, 0.1], [0.2, 0.2]]),
        termination=max_gen(3),
        strategy=strategy,
    )
    with checked_runtime(optimizer, seed=5) as runtime:
        runtime.step()
        runtime.step()
        rows = runtime.optimizer.observation.population.get_array("x")
        originals = np.asarray([[0.1, 0.1], [0.2, 0.2]])
        assert all(np.any(np.all(np.isclose(rows, row), axis=1)) for row in originals)
        assert not np.any(np.all(np.isclose(rows, [0.05, 0.05]), axis=1))
        runtime.step()
        rows = runtime.optimizer.observation.population.get_array("x")
        assert np.any(np.all(np.isclose(rows, [0.22, 0.22]), axis=1))
        assert len(rows) == 2
        assert not any(
            np.any(np.all(np.isclose(rows, row), axis=1)) for row in originals
        )


def test_moead_integer_variables_are_rounded_at_ask_exit(
    checked_runtime: Any,
) -> None:
    evaluated: list[np.ndarray] = []

    def objective(x: Any) -> np.ndarray:
        row = np.asarray(x, dtype=float)
        evaluated.append(row.copy())
        return np.asarray([row[0] + row[1], row[0] - row[1]])

    problem = Problem(
        objective,
        dim=2,
        n_obj=2,
        direction=np.asarray([-1.0, -1.0]),
        variables=[
            ContinuousVariable(0.0, 1.0),
            IntegerVariable(-3, 3),
        ],
    )
    weights = _weights(4)
    algorithm = MOEAD(weights, _variation(), n_neighbors=2)
    optimizer = _optimizer(
        problem,
        algorithm,
        initializer=LHS(4, 4),
        termination=max_fe(80),
    )
    with checked_runtime(optimizer, seed=6) as runtime:
        runtime.run()
        result = runtime.result()
    assert evaluated
    assert all(row[1] == round(row[1]) for row in evaluated)
    assert result.x is not None
    chosen = np.asarray(result.x, dtype=float).reshape(-1)
    assert chosen[1] == round(float(chosen[1]))


def test_moead_public_exports_and_registry_entries() -> None:
    import saealib.algorithm as algorithm_module
    import saealib.algorithm.moead as moead_module

    assert "MOEAD" in algorithm_module.__all__
    assert algorithm_module.moead is moead_module
    assert moead_module.__all__ == [
        "DifferentialVariation",
        "GeneticVariation",
        "Variation",
    ]
    for name, expected in (
        ("algorithm.MOEAD", MOEAD),
        ("algorithm.moead.GeneticVariation", GeneticVariation),
        ("algorithm.moead.DifferentialVariation", DifferentialVariation),
    ):
        assert get(name) is expected
    assert Variation.__module__ == "saealib.algorithm.moead"


def test_moead_batch_size_sweep_covers_every_subproblem_and_varies_order(
    checked_runtime: Any,
) -> None:
    problem = sl.benchmarks.zdt1(n_var=3)
    weights = _weights(7)
    variation = _RecordingSubproblems()
    algorithm = MOEAD(weights, variation, n_neighbors=3, batch_size=3)
    strategy = Direct(1, algorithm=algorithm)
    optimizer = _optimizer(
        problem,
        algorithm,
        initializer=LHS(7, 7),
        termination=max_gen(6),
        strategy=strategy,
    )
    with checked_runtime(optimizer, seed=21) as runtime:
        runtime.run()
        placed = runtime.optimizer.strategy.algorithm
        seen = placed.variation.seen
        assert [len(batch) for batch in seen] == [3, 3, 1, 3, 3, 1]
        sweep1 = [item for batch in seen[:3] for item in batch]
        sweep2 = [item for batch in seen[3:] for item in batch]
        assert sorted(sweep1) == list(range(7))
        assert sorted(sweep2) == list(range(7))
        assert sweep1 != list(range(7))
        assert sweep1 != sweep2
        assert set(placed._mating_local) == set(seen[-1])
        assert placed._fixed_candidate_count() == 3


def test_moead_batch_size_second_batch_uses_parent_from_first_batch(
    checked_runtime: Any,
) -> None:
    observed_parents: list[np.ndarray] = []
    target_point = np.asarray([0.0, 0.0, 0.0], dtype=float)

    class _ImprovingBatchVariation(Variation):
        def make(self, x, subproblems, parent_pools, bounds, rng=None):
            del parent_pools, bounds, rng
            observed_parents.append(np.asarray(x, dtype=float).copy())
            return np.tile(target_point, (len(subproblems), 1))

    def sphere_multi(x: Any) -> np.ndarray:
        val = float(np.sum(np.asarray(x, dtype=float) ** 2))
        return np.asarray([val, val], dtype=float)

    problem = Problem(
        sphere_multi,
        dim=3,
        n_obj=2,
        direction=np.asarray([-1.0, -1.0]),
        lb=[0.0, 0.0, 0.0],
        ub=[1.0, 1.0, 1.0],
    )
    algorithm = MOEAD(
        _weights(4),
        _ImprovingBatchVariation(),
        n_neighbors=4,
        batch_size=2,
    )
    optimizer = _optimizer(
        problem,
        algorithm,
        initializer=FixedRows(
            [[0.5, 0.5, 0.5], [0.6, 0.6, 0.6], [0.7, 0.7, 0.7], [0.8, 0.8, 0.8]]
        ),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=31) as runtime:
        runtime.run()
    assert len(observed_parents) == 2
    assert not np.any(np.all(np.isclose(observed_parents[0], target_point), axis=1))
    assert np.any(np.all(np.isclose(observed_parents[1], target_point), axis=1))


def test_moead_batch_size_retry_mid_sweep_proposes_same_subproblems(
    checked_runtime: Any,
) -> None:
    calls = 0
    fail_once = {"armed": False, "failed": False}

    def flaky_zdt1(x: Any) -> np.ndarray:
        nonlocal calls
        calls += 1
        if fail_once["armed"] and not fail_once["failed"]:
            fail_once["failed"] = True
            raise RuntimeError("transient evaluation error")
        arr = np.asarray(x, dtype=float)
        f1 = float(arr[0])
        g = 1.0 + 9.0 * float(np.mean(arr[1:]))
        f2 = g * (1.0 - np.sqrt(max(f1 / g, 0.0)))
        return np.asarray([f1, f2], dtype=float)

    problem = Problem(
        flaky_zdt1,
        dim=3,
        n_obj=2,
        direction=np.asarray([-1.0, -1.0]),
        lb=[0.0, 0.0, 0.0],
        ub=[1.0, 1.0, 1.0],
    )
    variation = _RecordingSubproblems()
    algorithm = MOEAD(_weights(5), variation, n_neighbors=3, batch_size=2)
    optimizer = _optimizer(
        problem,
        algorithm,
        initializer=LHS(5, 5),
        termination=max_gen(3),
    )
    with checked_runtime(optimizer, seed=41) as runtime:
        runtime.step()
        runtime.step()
        placed = runtime.optimizer.strategy.algorithm
        assert placed._sweep_cursor == 2
        assert placed._sweep_order is not None
        expected_next = placed._sweep_order[2:4].tolist()
        fail_once["armed"] = True
        with pytest.raises(RuntimeError, match="transient evaluation error"):
            runtime.step()
        assert fail_once["failed"]
        assert runtime.optimizer.strategy.algorithm._sweep_cursor == 2
        runtime.step()
        runtime.step()
        seen = runtime.optimizer.strategy.algorithm.variation.seen
        assert seen[1] == expected_next
        sweep = [item for batch in seen for item in batch]
        assert sorted(sweep) == list(range(5))


def test_moead_batch_size_set_parameter_continues_sweep_and_replace_starts_new(
    checked_runtime: Any,
) -> None:
    problem = sl.benchmarks.zdt1(n_var=3)
    weights = _weights(6)
    variation = _RecordingSubproblems()
    algorithm = MOEAD(weights, variation, n_neighbors=3, batch_size=2)
    optimizer = _optimizer(
        problem,
        algorithm,
        initializer=LHS(6, 6),
        termination=max_gen(3),
    )
    with checked_runtime(optimizer, seed=51) as runtime:
        runtime.step()
        runtime.step()
        placed = runtime.optimizer.strategy.algorithm
        assert placed._sweep_cursor == 2
        assert placed._sweep_order is not None
        order_before = placed._sweep_order.copy()
        runtime.request(SetParameter("strategy.algorithm", "batch_size", 3))
        runtime.step()
        assert placed.batch_size == 3
        assert placed._sweep_cursor == 5
        assert placed.variation.seen[-1] == order_before[2:5].tolist()
        runtime.step()
        assert placed.variation.seen[-1] == order_before[5:6].tolist()
        sweep = [item for batch in placed.variation.seen for item in batch]
        assert sweep == order_before.tolist()

    # ReplaceComponent during a sweep starts a fresh sweep on a full population.
    def worsening_obj(x: Any) -> np.ndarray:
        val = float(np.sum(np.asarray(x, dtype=float) ** 2))
        return np.asarray([val, val], dtype=float)

    no_compact_problem = Problem(
        worsening_obj,
        dim=2,
        n_obj=2,
        direction=np.asarray([-1.0, -1.0]),
        lb=[0.0, 0.0],
        ub=[1.0, 1.0],
    )

    class _WorseVariation(Variation):
        def __init__(self) -> None:
            self.seen: list[list[int]] = []

        def make(self, x, subproblems, parent_pools, bounds, rng=None):
            del x, parent_pools, bounds, rng
            self.seen.append(np.asarray(subproblems, dtype=np.int64).tolist())
            return np.ones((len(subproblems), 2), dtype=float)

    initial_rows = [[0.1, 0.1], [0.2, 0.2], [0.3, 0.3], [0.4, 0.4], [0.5, 0.5]]
    alg1 = MOEAD(_weights(5), _WorseVariation(), n_neighbors=3, batch_size=2)
    opt2 = _optimizer(
        no_compact_problem,
        alg1,
        initializer=FixedRows(initial_rows),
        termination=max_gen(4),
    )
    with checked_runtime(opt2, seed=52) as runtime:
        runtime.step()
        runtime.step()
        assert runtime.optimizer.strategy.algorithm._sweep_cursor == 2
        replacement = MOEAD(_weights(5), _WorseVariation(), n_neighbors=3, batch_size=2)
        runtime.request(ReplaceComponent("strategy.algorithm", replacement))
        runtime.step()
        placed2 = runtime.optimizer.strategy.algorithm
        assert placed2._sweep_cursor == 2
        runtime.step()
        runtime.step()
        new_sweep = [item for batch in placed2.variation.seen for item in batch]
        assert sorted(new_sweep) == list(range(5))


def test_moead_batch_size_copy_pickle_and_spec_mid_sweep() -> None:
    problem = sl.benchmarks.zdt1(n_var=3)
    weights = _weights(5)
    algorithm = MOEAD(weights, _variation(), n_neighbors=3, batch_size=2)
    population = _moead_population(
        np.linspace(0.1, 0.9, 15).reshape(5, 3),
        np.ones((5, 2)),
        np.arange(10, 15),
    )
    archive = population.empty_like(capacity=5)
    with sl.standalone(algorithm, problem=problem, rng=np.random.default_rng(61)):
        first = algorithm.ask(population, archive, n_offspring=None, comparator=None)
        assert len(first) == 2
        assert algorithm._sweep_cursor == 2
        assert algorithm._sweep_order is not None
        expected_next = algorithm._sweep_order[2:4].copy()

        copied = copy.deepcopy(algorithm)
        restored = pickle.loads(pickle.dumps(algorithm))
        assert copied._sweep_cursor == 2
        assert restored._sweep_cursor == 2
        np.testing.assert_array_equal(copied._sweep_order, algorithm._sweep_order)
        np.testing.assert_array_equal(restored._sweep_order, algorithm._sweep_order)

        with sl.standalone(copied, problem=problem, rng=np.random.default_rng(62)):
            c_next = copied.ask(population, archive, n_offspring=None, comparator=None)
        with sl.standalone(restored, problem=problem, rng=np.random.default_rng(62)):
            r_next = restored.ask(
                population, archive, n_offspring=None, comparator=None
            )
        np.testing.assert_array_equal(c_next.get_array("subproblem"), expected_next)
        np.testing.assert_array_equal(r_next.get_array("subproblem"), expected_next)

    rebuilt = build(to_spec(algorithm))
    assert isinstance(rebuilt, MOEAD)
    assert rebuilt.batch_size == 2


@pytest.mark.parametrize("bad_batch_size", [0, -1, True, False, 1.5, 2.0, 5])
def test_moead_rejects_invalid_batch_size(
    bad_batch_size: Any, checked_runtime: Any
) -> None:
    weights = _weights(4)
    with pytest.raises(ValidationError, match="batch_size"):
        MOEAD(weights, _variation(), n_neighbors=2, batch_size=bad_batch_size)

    problem = sl.benchmarks.zdt1(n_var=3)
    algorithm = MOEAD(weights, _variation(), n_neighbors=2, batch_size=2)
    optimizer = _optimizer(
        problem,
        algorithm,
        initializer=LHS(4, 4),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=71, on_rejection="stop") as runtime:
        runtime.step()
        runtime.request(
            SetParameter("strategy.algorithm", "batch_size", bad_batch_size)
        )
        with pytest.raises(ReplacementRejectedError, match="batch_size"):
            runtime.step()
        assert runtime.optimizer.strategy.algorithm.batch_size == 2


def test_moead_batch_size_ib_ratio_refusal_and_shorter_last_batch(
    checked_runtime: Any,
) -> None:
    from saealib.acquisition import WinRate
    from saealib.surrogate import SklearnRFCClassification
    from saealib.surrogate.manager import Pairwise

    class _FullTellMOEAD(MOEAD):
        allow_partial_tell = False

    problem = sl.benchmarks.zdt1(n_var=3)
    weights = _weights(5)
    bad_alg = _FullTellMOEAD(weights, _variation(), n_neighbors=3, batch_size=3)
    bad_strategy = IndividualBased(
        0.5,
        algorithm=bad_alg,
        surrogate_manager=Pairwise(SklearnRFCClassification(n_estimators=1)),
        acquisition=WinRate(),
        feedback=TrueOnly(),
    )
    assert bad_strategy._leaves_candidates_unevaluated() is True
    bad_opt = _optimizer(
        problem,
        bad_alg,
        initializer=LHS(5, 5),
        termination=max_gen(3),
        strategy=bad_strategy,
    )
    with (
        pytest.raises(ConfigurationError, match="Evaluate every"),
        checked_runtime(bad_opt, seed=81) as runtime,
    ):
        runtime.run()

    good_alg = _FullTellMOEAD(weights, _variation(), n_neighbors=3, batch_size=3)
    good_strategy = IndividualBased(
        1.0,
        algorithm=good_alg,
        surrogate_manager=Pairwise(SklearnRFCClassification(n_estimators=1)),
        acquisition=WinRate(),
        feedback=TrueOnly(),
    )
    assert good_strategy._leaves_candidates_unevaluated() is False
    good_opt = _optimizer(
        problem,
        good_alg,
        initializer=LHS(5, 5),
        termination=max_gen(4),
        strategy=good_strategy,
    )
    with checked_runtime(good_opt, seed=82) as runtime:
        runtime.run()
        assert runtime.optimizer.observation.fe == 5 + 3 + 2 + 3 + 2


def test_moead_batch_size_generation_based_and_hard_max_fe(
    checked_runtime: Any,
) -> None:
    problem = sl.benchmarks.zdt1(n_var=3)
    weights = _weights(5)
    gb_var = _RecordingSubproblems()
    gb_alg = MOEAD(weights, gb_var, n_neighbors=3, batch_size=2)
    gb_opt = _optimizer(
        problem,
        gb_alg,
        initializer=LHS(5, 5),
        termination=max_fe(13),
        strategy=GenerationBased(
            gen_ctrl=2,
            algorithm=gb_alg,
            surrogate_manager=Global(RBF(kernel=Gaussian())),
        ),
    )
    with checked_runtime(gb_opt, seed=91) as runtime:
        runtime.run()
        assert runtime.optimizer.observation.fe >= 13
        gb_seen = runtime.optimizer.strategy.algorithm.variation.seen
        assert len(gb_seen) >= 6
        assert [len(batch) for batch in gb_seen[:3]] == [2, 2, 1]

    def two_obj(x: Any) -> np.ndarray:
        arr = np.asarray(x, dtype=float)
        return np.asarray([float(arr[0]), float(1.0 - arr[0])], dtype=float)

    cut_problem = Problem(
        two_obj,
        dim=3,
        n_obj=2,
        direction=np.asarray([-1.0, -1.0]),
        lb=[0.0, 0.0, 0.0],
        ub=[1.0, 1.0, 1.0],
        hard_max_fe=10,
    )
    cut_var = _RecordingSubproblems()
    cut_alg = MOEAD(weights, cut_var, n_neighbors=3, batch_size=3)
    cut_opt = _optimizer(
        cut_problem,
        cut_alg,
        initializer=LHS(5, 5),
        termination=max_fe(20),
    )
    with checked_runtime(cut_opt, seed=92) as runtime:
        runtime.run()
        assert runtime.optimizer.observation.fe == 10
        assert [
            len(batch) for batch in runtime.optimizer.strategy.algorithm.variation.seen
        ] == [3, 2]
