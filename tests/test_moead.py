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
from saealib.crossover import SBX, Crossover
from saealib.decomposition import PBI, Tchebycheff, WeightedSum
from saealib.feedback import TrueOnly
from saealib.initializer import LHS
from saealib.mutation import Mutation, Polynomial, Uniform
from saealib.registry import build, get, to_spec
from saealib.strategy import Direct, IndividualBased, PreSelection, SteadyState
from saealib.surrogate import RBF
from saealib.surrogate.manager import Global
from saealib.surrogate.rbf_kernel import Gaussian
from saealib.transition import Transition


def _weights(count: int) -> np.ndarray:
    fractions = np.linspace(0.0, 1.0, count)
    return np.column_stack([fractions, 1.0 - fractions])


def _variation() -> GeneticVariation:
    return GeneticVariation(
        SBX(prob=0.9, eta=15.0),
        Polynomial(eta=20.0, prob_var=0.3),
    )


def _zdt1(dim: int = 5) -> Problem:
    def objective(x: Any) -> np.ndarray:
        row = np.asarray(x, dtype=float)
        f1 = row[0]
        g = 1.0 + 9.0 * float(np.sum(row[1:])) / (dim - 1)
        return np.asarray([f1, g * (1.0 - np.sqrt(max(f1, 0.0) / g))])

    return Problem(
        objective,
        dim=dim,
        n_obj=2,
        direction=np.asarray([-1.0, -1.0]),
        lb=[0.0] * dim,
        ub=[1.0] * dim,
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
        random_values: Any = 0.0,
        forced: int = 0,
    ) -> None:
        self._picks = [list(item) for item in picks]
        self._random_values = random_values
        self._forced = forced

    def choice(
        self, pool: Any, size: int | None = None, replace: bool = True
    ) -> np.ndarray:
        del pool, size, replace
        return np.asarray(self._picks.pop(0), dtype=np.intp)

    def random(self, size: Any = None) -> np.ndarray:
        if np.ndim(self._random_values) == 0:
            return np.full(size, float(self._random_values), dtype=float)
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

    def __init__(self) -> None:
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
        result[:, 0, :] = groups[:, 0, :]
        result[:, 1, :] = groups[:, 1, :]
        return result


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
        pools: Any,
        bounds: tuple[np.ndarray, np.ndarray] | None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        del x, pools, bounds, rng
        row = self.batches[min(self.index, len(self.batches) - 1)]
        self.index += 1
        return np.asarray(row, dtype=float)[np.asarray(subproblems, dtype=np.intp)]


class _RecordingSubproblems(Variation):
    def __init__(self) -> None:
        self.seen: list[list[int]] = []

    def make(
        self,
        x: np.ndarray,
        subproblems: np.ndarray,
        pools: Any,
        bounds: tuple[np.ndarray, np.ndarray] | None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        del pools, bounds, rng
        selected = np.asarray(subproblems, dtype=np.intp)
        self.seen.append(selected.tolist())
        return np.asarray(x, dtype=float)[selected].copy()


def test_variation_contract_and_moead_argument_validation() -> None:
    assert inspect.isabstract(Variation)
    with pytest.raises(TypeError):
        Variation()  # ty: ignore[abstract-class-instantiation]

    weights = _weights(4)
    variation = _variation()
    algorithm = MOEAD(weights, variation, neighbours=2)
    assert algorithm.weights.flags.writeable is False
    with pytest.raises(ValueError):
        algorithm.weights[0, 0] = 1.0
    assert isinstance(algorithm.decomposition, Tchebycheff)
    assert algorithm.neighbours == 2
    assert algorithm.mating_nearby == pytest.approx(1.0)
    assert algorithm.max_replaced is None

    weighted = WeightedSum()
    assert (
        MOEAD(weights, variation, decomposition=weighted, neighbours=2).decomposition
        is weighted
    )
    pbi = PBI(theta=4.0)
    assert (
        MOEAD(weights, variation, decomposition=pbi, neighbours=2).decomposition is pbi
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
            MOEAD(bad, variation, neighbours=1)

    with pytest.raises(ConfigurationError):
        MOEAD(weights, variation, decomposition=object(), neighbours=2)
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
        MOEAD(weights, Uniform(), neighbours=2)

    for bad in (0, -1, 5, True, 1.5, "2"):
        with pytest.raises(ValidationError):
            MOEAD(weights, variation, neighbours=bad)
    for bad in (0.0, -0.1, 1.1, float("nan"), True, "0.5"):
        with pytest.raises(ValidationError):
            MOEAD(weights, variation, neighbours=2, mating_nearby=bad)
    for bad in (0, -1, 1.5, True, "2"):
        with pytest.raises(ValidationError):
            MOEAD(weights, variation, neighbours=2, max_replaced=bad)
    with pytest.raises(ValidationError):
        algorithm.set_params(mating_nearby=0.0)
    assert algorithm.mating_nearby == pytest.approx(1.0)
    with pytest.raises(ValidationError):
        algorithm.set_params(max_replaced=0)
    assert algorithm.max_replaced is None
    algorithm.set_params(mating_nearby=0.5, max_replaced=2)
    assert algorithm.mating_nearby == pytest.approx(0.5)
    assert algorithm.max_replaced == 2


def test_check_problem_refuses_mismatched_weights_categories_and_population_size() -> (
    None
):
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
    optimizer = _optimizer(three_objective, MOEAD(weights, variation, neighbours=2))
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
    optimizer = _optimizer(single_objective, MOEAD(weights, variation, neighbours=2))
    with pytest.raises(ConfigurationError) as raised:
        optimizer.create_runtime(seed=0)
    assert "2" in str(raised.value)
    assert "1" in str(raised.value)

    mismatch = _optimizer(
        _zdt1(3),
        MOEAD(_weights(3), variation, neighbours=2),
        initializer=LHS(2, 2),
    )
    with (
        mismatch.create_runtime(seed=0) as runtime,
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
    optimizer = _optimizer(categorical, MOEAD(weights, variation, neighbours=2))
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
        rng=_FakeRNG([[0, 1], [2, 1]]),  # type: ignore[arg-type]
    )
    np.testing.assert_allclose(result, [[1.0, 1.0], [5.0, 5.0]])
    assert len(crossover.parent_groups) == 1
    np.testing.assert_allclose(
        crossover.parent_groups[0],
        [[[0.0, 0.0], [2.0, 2.0]], [[4.0, 4.0], [2.0, 2.0]]],
    )
    np.testing.assert_allclose(mutation.seen[0], [[0.0, 0.0], [4.0, 4.0]])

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

    differential = DifferentialVariation(F=0.5, CR=0.0)
    bounds = (np.asarray([0.0, 0.0]), np.asarray([1.5, 1.5]))
    cr_zero = differential.make(
        x,
        np.asarray([0, 1]),
        [np.asarray([0, 2]), np.asarray([0, 1])],
        bounds,
        rng=_FakeRNG([[2, 0], [0, 1]], random_values=1.0, forced=1),  # type: ignore[arg-type]
    )
    np.testing.assert_allclose(cr_zero, [[0.0, 1.5], [1.5, 1.0]])

    mutation = _RecordingMutation(amount=0.0)
    differential = DifferentialVariation(mutation, F=0.5, CR=1.0)
    cr_one = differential.make(
        x,
        np.asarray([0, 1]),
        [np.asarray([0, 2]), np.asarray([0, 1])],
        bounds,
        rng=_FakeRNG([[2, 0], [0, 1]], random_values=0.0, forced=1),  # type: ignore[arg-type]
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
    problem = _zdt1(4)
    weights = _weights(6)
    algorithm = MOEAD(
        weights,
        DifferentialVariation(Polynomial(eta=20.0, prob_var=0.3), F=0.5, CR=0.5),
        decomposition=PBI(theta=4.0),
        neighbours=4,
    )
    optimizer = _optimizer(
        problem, algorithm, initializer=LHS(6, 6), termination=max_gen(8)
    )
    with checked_runtime(optimizer, seed=4, on_rejection="stop") as runtime:
        runtime.step()
        runtime.step()
        runtime.request(SetParameter("strategy.algorithm", "mating_nearby", 0.5))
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
        assert placed.mating_nearby == pytest.approx(0.5)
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
            assert duplicate.mating_nearby == pytest.approx(0.5)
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
        assert rebuilt.mating_nearby == pytest.approx(0.5)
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
        neighbours=4,
        mating_nearby=0.5,
        max_replaced=2,
    )
    configured.set_params(mating_nearby=0.75, max_replaced=1)
    preset_optimizer = _optimizer(
        _zdt1(4), configured, initializer=LHS(6, 6), termination=max_gen(1)
    )
    path = save_preset(preset_optimizer, tmp_path / "moead.yaml")
    loaded = load_preset(path)
    loaded_optimizer = Optimizer(_zdt1(4), **loaded)
    loaded_algorithm = loaded_optimizer.strategy.algorithm
    assert type(loaded_algorithm) is MOEAD
    assert loaded_algorithm.weights.flags.writeable is False
    np.testing.assert_allclose(loaded_algorithm.weights, weights)
    assert loaded_algorithm.mating_nearby == pytest.approx(0.75)
    assert loaded_algorithm.max_replaced == 1
    assert isinstance(loaded_algorithm.decomposition, PBI)
    assert loaded_algorithm.decomposition.theta == pytest.approx(3.5)
    assert isinstance(loaded_algorithm.variation, GeneticVariation)
    assert "type: decomposition.PBI" in path.read_text(encoding="utf-8")

    legacy_spec = {
        "type": "saealib.decomposition.PBI",
        "params": {"theta": 3.5},
    }
    assert build(legacy_spec).theta == pytest.approx(3.5)
    legacy_document = {
        "schema_version": 4,
        "strategy": {
            "type": "strategy.Direct",
            "params": {
                "algorithm": {
                    "type": "algorithm.MOEAD",
                    "params": {
                        "weights": weights.tolist(),
                        "variation": to_spec(_variation()),
                        "decomposition": legacy_spec,
                        "neighbours": 2,
                    },
                }
            },
        },
    }
    legacy_loaded = load_preset(legacy_document)
    legacy_algorithm = legacy_loaded["strategy"].algorithm
    assert isinstance(legacy_algorithm.decomposition, PBI)
    assert legacy_algorithm.decomposition.theta == pytest.approx(3.5)


def test_moead_transition_carries_ideal_and_subproblem_state(
    checked_runtime: Any,
) -> None:
    problem = _zdt1(4)
    weights = _weights(4)
    optimizer = _optimizer(
        problem,
        MOEAD(weights, _variation(), neighbours=2),
        initializer=LHS(4, 4),
        termination=max_gen(6),
    )
    with checked_runtime(optimizer, seed=5, on_rejection="stop") as runtime:
        runtime.step()
        runtime.step()
        placed = runtime.optimizer.strategy.algorithm
        old_ideal = np.asarray(placed._ideal, dtype=float).copy()
        old_mapping = np.asarray(placed._subproblem_ids, dtype=np.int64).copy()

        carried_state: list[np.ndarray] = []

        def carry(context: Any) -> None:
            context.incoming._ideal = context.outgoing._ideal.copy()
            context.incoming._subproblem_ids = context.outgoing._subproblem_ids.copy()
            carried_state.append(context.incoming._ideal.copy())
            carried_state.append(context.incoming._subproblem_ids.copy())

        replacement = MOEAD(weights, _variation(), neighbours=2)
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


@pytest.mark.parametrize("mode", ["continue", "stop"])
def test_moead_refused_parameter_and_component_changes_are_atomic(
    mode: str, checked_runtime: Any
) -> None:
    problem = _zdt1(4)
    weights = _weights(4)
    algorithm = MOEAD(weights, _variation(), neighbours=2)
    optimizer = _optimizer(
        problem, algorithm, initializer=LHS(4, 4), termination=max_gen(12)
    )
    with checked_runtime(optimizer, seed=11, on_rejection=mode) as runtime:
        runtime.step()
        runtime.step()
        placed = runtime.optimizer.strategy.algorithm
        old_mating = placed.mating_nearby
        old_replaced = placed.max_replaced
        old_variation = placed.variation
        old_crossover = placed.variation.crossover
        old_decomposition = placed.decomposition
        old_ideal = np.asarray(placed._ideal, dtype=float).copy()
        old_mapping = np.asarray(placed._subproblem_ids, dtype=np.int64).copy()

        runtime.request(SetParameter("strategy.algorithm", "mating_nearby", 1.5))
        _reject_step(runtime, mode)
        assert placed.mating_nearby == old_mating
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
            SetParameter("strategy.algorithm", "decomposition", "not a decomposition")
        )
        _reject_step(runtime, mode)
        assert runtime.optimizer.strategy.algorithm.decomposition is old_decomposition
        current_algorithm = runtime.optimizer.strategy.algorithm
        current_ids = set(
            runtime.optimizer.observation.population.get_array("id").tolist()
        )
        assert set(current_algorithm._subproblem_ids.tolist()) <= current_ids

        runtime.request(SetParameter("strategy.algorithm", "mating_nearby", 0.6))
        runtime.request(SetParameter("strategy.algorithm", "max_replaced", 2))
        runtime.step()
        placed = runtime.optimizer.strategy.algorithm
        assert placed.mating_nearby == pytest.approx(0.6)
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
    problem = _zdt1(4)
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
                self.decomposition = PBI(theta=99.0)
                raise RuntimeError("deliberate tell failure")
            return super().tell(population, offspring, feedback, comparator=comparator)

    failing_optimizer = _optimizer(
        problem,
        FailingMOEAD(weights, _variation(), neighbours=2),
        initializer=LHS(4, 4),
        termination=max_gen(5),
    )
    baseline_optimizer = _optimizer(
        _zdt1(4),
        MOEAD(weights, _variation(), neighbours=2),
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
        with pytest.raises(RuntimeError, match="deliberate tell failure"):
            runtime.step()
        after_ideal = np.asarray(placed._ideal, dtype=float)
        after_mapping = np.asarray(placed._subproblem_ids, dtype=np.int64)
        np.testing.assert_allclose(after_ideal, before_ideal)
        np.testing.assert_array_equal(after_mapping, before_mapping)
        assert isinstance(placed.decomposition, Tchebycheff)
        fail["enabled"] = False
        runtime.run()
        failed_state = runtime.optimizer.observation
    assert failed_state.fe == baseline_state.fe
    np.testing.assert_allclose(failed_state.population.f, baseline_state.population.f)
    np.testing.assert_allclose(failed_state.population.x, baseline_state.population.x)


def test_moead_islands_run_without_warnings(checked_runtime: Any) -> None:
    problem = _zdt1(4)
    weights = _weights(4)
    islands = [
        Optimizer(
            problem.derive(),
            strategy=Direct(
                algorithm=MOEAD(weights.copy(), _variation(), neighbours=2)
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
    problem = _zdt1(4)
    algorithm = MOEAD(_weights(4), _variation(), neighbours=2)
    assert algorithm._allows_concurrent_asks is False
    assert algorithm._requires_complete_batch is True
    with pytest.raises(ConfigurationError, match="refill"):
        SteadyState(algorithm=algorithm)

    strategy = Direct(algorithm=MOEAD(_weights(4), _variation(), neighbours=2))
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


def test_moead_supports_partial_feedback_from_surrogate_strategies(
    checked_runtime: Any,
) -> None:
    for strategy_factory in (
        lambda algorithm: IndividualBased(
            0.4,
            algorithm=algorithm,
            surrogate_manager=Global(RBF(kernel=Gaussian())),
            acquisition=MeanPrediction(),
            feedback=TrueOnly(),
        ),
        lambda algorithm: PreSelection(
            4,
            1,
            algorithm=algorithm,
            surrogate_manager=Global(RBF(kernel=Gaussian())),
            acquisition=MeanPrediction(),
        ),
    ):
        problem = _zdt1(4)
        algorithm = MOEAD(_weights(4), _variation(), neighbours=2)
        strategy = strategy_factory(algorithm)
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
            assert set(placed._subproblem_ids.tolist()) <= ids
            assert observation.fe >= 4


def test_moead_rotates_subproblem_subsets_when_requesting_fewer_children(
    checked_runtime: Any,
) -> None:
    problem = _zdt1(3)
    weights = _weights(3)
    variation = _RecordingSubproblems()
    algorithm = MOEAD(weights, variation, neighbours=2)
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
        assert placed.variation.seen == [[0], [1], [2], [0], [1]]
        assert placed._rotation == 2


@pytest.mark.parametrize(
    "make_decomposition",
    [Tchebycheff, WeightedSum, PBI],
    ids=["tchebycheff", "weighted_sum", "pbi"],
)
def test_moead_converges_on_zdt1_with_each_decomposition(
    make_decomposition: Any,
) -> None:
    weights = _weights(20)
    problem = _zdt1(5)
    algorithm = MOEAD(
        weights,
        _variation(),
        decomposition=make_decomposition(),
        neighbours=20,
    )
    optimizer = _optimizer(
        problem,
        algorithm,
        initializer=LHS(20, 20),
        termination=max_fe(1200),
    )
    with optimizer.create_runtime(seed=1) as runtime:
        runtime.run()
        observation = runtime.optimizer.observation
    rows = observation.population.get_array("f")
    assert np.all(np.isfinite(rows))
    gap = float(np.mean(rows[:, 1] - (1.0 - np.sqrt(np.clip(rows[:, 0], 0.0, 1.0)))))
    assert gap < 0.1


def test_moead_original_and_de_variation_converge_on_zdt1() -> None:
    weights = _weights(20)
    cases = (
        (
            "original",
            GeneticVariation(
                SBX(prob=0.9, eta=15.0),
                Polynomial(eta=20.0, prob_var=0.3),
            ),
            {"mating_nearby": 1.0, "max_replaced": None},
            0.05,
        ),
        (
            "de",
            DifferentialVariation(Polynomial(eta=20.0, prob_var=0.3), F=0.5, CR=1.0),
            {"mating_nearby": 0.9, "max_replaced": 2},
            0.05,
        ),
    )
    for label, variation, options, threshold in cases:
        algorithm = MOEAD(
            weights,
            variation,
            neighbours=20,
            **options,
        )
        optimizer = _optimizer(
            _zdt1(5),
            algorithm,
            initializer=LHS(20, 20),
            termination=max_fe(1500),
        )
        with optimizer.create_runtime(seed=2) as runtime:
            runtime.run()
            observation = runtime.optimizer.observation
        rows = observation.population.get_array("f")
        gap = float(
            np.mean(rows[:, 1] - (1.0 - np.sqrt(np.clip(rows[:, 0], 0.0, 1.0))))
        )
        assert gap < threshold, label


def test_moead_maximization_tracks_min_frame_ideal(checked_runtime: Any) -> None:
    problem = _maximization_problem(3)
    weights = _weights(8)
    algorithm = MOEAD(weights, _variation(), neighbours=4)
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
    algorithm = MOEAD(weights, variation, neighbours=2, max_replaced=None)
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
    algorithm = MOEAD(weights, variation, neighbours=2, max_replaced=1)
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
        assert (
            sum(int(np.any(np.all(np.isclose(rows, row), axis=1))) for row in originals)
            == 1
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
    algorithm = MOEAD(weights, _variation(), neighbours=2)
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
