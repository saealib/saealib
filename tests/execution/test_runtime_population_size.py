"""Runtime population size and candidate counts of algorithms and strategies."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.problems import sphere_problem_bounded_by_five

from saealib import (
    GA,
    Algorithm,
    ArchiveObjectiveSet,
    CrossoverBLXAlpha,
    DirectStrategy,
    GaussianKernel,
    GenerationBasedStrategy,
    GlobalSurrogateManager,
    IndividualBasedStrategy,
    LHSInitializer,
    MeanPrediction,
    MutationPolynomial,
    Optimizer,
    Problem,
    RandomInitializer,
    RBFSurrogate,
    Repair,
    SetParameter,
    TournamentSelection,
    TruncationSelection,
    max_gen,
    runtime_parameters,
)
from saealib.exceptions import ReplacementRejectedError, ValidationError


def _ga(*, population_size: int | None = None) -> GA:
    return GA(
        CrossoverBLXAlpha(prob=0.9, alpha=0.4),
        MutationPolynomial(eta=20),
        TournamentSelection(2),
        TruncationSelection(),
        population_size=population_size,
    )


def _surrogate_manager() -> GlobalSurrogateManager:
    return GlobalSurrogateManager(
        RBFSurrogate(GaussianKernel()),
        ArchiveObjectiveSet(),
    )


def _population_size_algorithm(
    declared: bool,
) -> tuple[type[Algorithm], list[int | None]]:
    asked: list[int | None] = []

    class PopulationSizeAlgorithm(Algorithm):
        def __init__(self) -> None:
            super().__init__()
            self.population_size = 50

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, comparator
            asked.append(n_offspring)
            count = len(population) if n_offspring is None else n_offspring
            candidates = population.empty_like(capacity=count)
            candidates.extend(
                {"x": self.rng.uniform(-1.0, 1.0, size=(count, self.problem.dim))}
            )
            return candidates

        def tell(self, population, offspring, feedback, *, comparator):
            del population, feedback, comparator
            return offspring

    if declared:

        @runtime_parameters("population_size")
        class DeclaredPopulationSizeAlgorithm(PopulationSizeAlgorithm):
            pass

        return DeclaredPopulationSizeAlgorithm, asked
    return PopulationSizeAlgorithm, asked


def _strategy(kind: str, algorithm: Algorithm) -> Any:
    if kind == "direct":
        return DirectStrategy(algorithm=algorithm)
    if kind == "individual":
        return IndividualBasedStrategy(
            1.0,
            algorithm=algorithm,
            surrogate_manager=_surrogate_manager(),
            acquisition=MeanPrediction(),
        )
    return GenerationBasedStrategy(
        1,
        algorithm=algorithm,
        surrogate_manager=_surrogate_manager(),
        acquisition=MeanPrediction(),
    )


@pytest.mark.parametrize(
    "kind", ["direct", "individual", "generation"], ids=["direct", "ib", "gb"]
)
def test_undeclared_population_size_attribute_does_not_change_requested_count(
    checked_runtime, kind: str
) -> None:
    algorithm_type, asked = _population_size_algorithm(declared=False)
    optimizer = Optimizer(
        sphere_problem_bounded_by_five(),
        strategy=_strategy(kind, algorithm_type()),
        initializer=LHSInitializer(8, 8),
        termination=max_gen(5),
    )
    with checked_runtime(optimizer, seed=21) as runtime:
        runtime.step()
        runtime.step()
        fe = runtime.optimizer.observation.fe
    assert asked
    assert set(asked) == {8}
    assert fe == 16


@pytest.mark.parametrize(
    "kind", ["direct", "individual", "generation"], ids=["direct", "ib", "gb"]
)
def test_declared_runtime_population_size_controls_requested_count(
    checked_runtime, kind: str
) -> None:
    algorithm_type, asked = _population_size_algorithm(declared=True)
    optimizer = Optimizer(
        sphere_problem_bounded_by_five(),
        strategy=_strategy(kind, algorithm_type()),
        initializer=LHSInitializer(8, 8),
        termination=max_gen(5),
    )
    with checked_runtime(optimizer, seed=22) as runtime:
        runtime.step()
        runtime.step()
        fe = runtime.optimizer.observation.fe
    assert asked
    assert set(asked) == {50}
    assert fe == 8 + 50


def test_generation_inner_and_outer_requests_use_declared_population_size(
    checked_runtime,
) -> None:
    seen: list[tuple[int, int | None]] = []

    class RecordingGA(GA):
        def ask(self, population, archive, *, n_offspring, comparator):
            seen.append((len(population), n_offspring))
            return super().ask(
                population,
                archive,
                n_offspring=n_offspring,
                comparator=comparator,
            )

    algorithm = RecordingGA(
        CrossoverBLXAlpha(prob=0.9, alpha=0.4),
        MutationPolynomial(eta=20),
        TournamentSelection(2),
        TruncationSelection(),
        population_size=2,
    )
    optimizer = Optimizer(
        sphere_problem_bounded_by_five(),
        strategy=GenerationBasedStrategy(
            1,
            algorithm=algorithm,
            surrogate_manager=_surrogate_manager(),
            acquisition=MeanPrediction(),
        ),
        initializer=RandomInitializer(3, 3),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=23) as runtime:
        runtime.step()
        seen.clear()
        runtime.step()
        assert seen == [(3, 2), (2, 2)]
        observation = runtime.optimizer.observation
        assert len(observation.population) == 2
        assert len(observation.archive) == 5


def test_individual_strategy_uses_runtime_population_size_and_repair(
    checked_runtime,
) -> None:
    evaluated: list[np.ndarray] = []
    repaired: list[np.ndarray] = []

    class HalfRepair(Repair):
        def repair(self, x, *, constraints, lb, ub):
            del constraints, lb, ub
            result = 0.5 * np.asarray(x, dtype=float)
            repaired.append(result.copy())
            return result

    def objective(x: Any) -> float:
        row = np.asarray(x, dtype=float)
        evaluated.append(row.copy())
        return float(np.sum(row**2))

    problem = Problem(
        objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
    )
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(
            1.0,
            algorithm=_ga(population_size=2),
            surrogate_manager=_surrogate_manager(),
            acquisition=MeanPrediction(),
        ),
        initializer=RandomInitializer(3, 3),
        termination=max_gen(2),
        repair=HalfRepair(),
    )
    with checked_runtime(optimizer, seed=24) as runtime:
        runtime.step()
        assert len(runtime.optimizer.observation.population) == 3
        evaluated.clear()
        repaired.clear()
        runtime.step()
        assert len(runtime.optimizer.observation.population) == 2
        assert len(evaluated) == 2
        assert len(repaired) == 2
        assert all(
            any(np.array_equal(row, source) for source in repaired) for row in evaluated
        )


def test_initialization_count_and_runtime_population_size_are_separate(
    checked_runtime,
) -> None:
    algorithm = _ga(population_size=3)
    optimizer = Optimizer(
        sphere_problem_bounded_by_five(),
        strategy=DirectStrategy(algorithm=algorithm),
        initializer=LHSInitializer(6, 4),
        termination=max_gen(3),
    )
    with checked_runtime(optimizer, seed=17) as runtime:
        runtime.step()
        assert len(runtime.optimizer.observation.population) == 4
        assert len(runtime.optimizer.observation.archive) == 6
        runtime.step()
        assert len(runtime.optimizer.observation.population) == 3
        runtime.step()
        assert len(runtime.optimizer.observation.population) == 3


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "4"])
def test_runtime_rejects_invalid_population_size_change_without_advancing(
    checked_runtime, bad: Any
) -> None:
    optimizer = Optimizer(
        sphere_problem_bounded_by_five(),
        strategy=DirectStrategy(algorithm=_ga(population_size=3)),
        initializer=LHSInitializer(4, 4),
        termination=max_gen(10),
    )
    with checked_runtime(optimizer, seed=19, on_rejection="stop") as runtime:
        runtime.step()
        runtime.step()
        before = runtime.optimizer.observation.population.get_array("x").copy()
        runtime.request(SetParameter("strategy.algorithm", "population_size", bad))
        with pytest.raises(ReplacementRejectedError):
            runtime.step()
        placed = runtime.optimizer.strategy.algorithm
        assert placed.population_size == 3
        np.testing.assert_array_equal(
            runtime.optimizer.observation.population.get_array("x"), before
        )


def test_population_below_tournament_size_raises_clear_validation_error(
    checked_runtime,
) -> None:
    ga = GA(
        CrossoverBLXAlpha(prob=0.9, alpha=0.4),
        MutationPolynomial(eta=20),
        TournamentSelection(3),
        TruncationSelection(),
        population_size=6,
    )
    optimizer = Optimizer(
        sphere_problem_bounded_by_five(),
        strategy=DirectStrategy(algorithm=ga),
        initializer=LHSInitializer(6, 6),
        termination=max_gen(4),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.step()
        runtime.request(SetParameter("strategy.algorithm", "population_size", 2))
        runtime.step()
        with pytest.raises(
            ValidationError,
            match=(
                r"TournamentSelection\(tournament_size=3\).*population has 2; "
                r"lower tournament_size to at most 2"
            ),
        ):
            runtime.step()
        runtime.request(SetParameter("strategy.algorithm", "population_size", 8))
        with pytest.raises(
            ValidationError,
            match=(
                r"TournamentSelection\(tournament_size=3\).*population has 2; "
                r"lower tournament_size to at most 2"
            ),
        ):
            runtime.step()
        runtime.request(
            SetParameter("strategy.algorithm.parent_selection", "tournament_size", 2)
        )
        runtime.step()
        assert len(runtime.optimizer.observation.population) == 8


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "4"])
def test_runtime_rejects_invalid_tournament_size_change_without_advancing(
    checked_runtime, bad: Any
) -> None:
    ga = GA(
        CrossoverBLXAlpha(prob=0.9, alpha=0.4),
        MutationPolynomial(eta=20),
        TournamentSelection(3),
        TruncationSelection(),
        population_size=6,
    )
    optimizer = Optimizer(
        sphere_problem_bounded_by_five(),
        strategy=DirectStrategy(algorithm=ga),
        initializer=LHSInitializer(6, 6),
        termination=max_gen(4),
    )
    with checked_runtime(optimizer, seed=18, on_rejection="stop") as runtime:
        runtime.step()
        runtime.request(
            SetParameter("strategy.algorithm.parent_selection", "tournament_size", bad)
        )
        with pytest.raises(ReplacementRejectedError):
            runtime.step()
        placed = runtime.optimizer.strategy.algorithm.parent_selection
        assert placed.tournament_size == 3
