"""A bundled algorithm refuses a survivor selection with the wrong row count."""

from __future__ import annotations

import numpy as np
import pytest
from _support.problems import sphere_problem_bounded_by_five
from _support.strategy_builders import baseline_ga

from saealib import (
    DirectStrategy,
    LHSInitializer,
    Optimizer,
    SetParameter,
    TruncationSelection,
    max_gen,
)
from saealib.exceptions import ValidationError


class _WrongCount(TruncationSelection):
    def __init__(self, drop: int) -> None:
        super().__init__()
        self.drop = drop

    def select(  # ty: ignore[incompatible-method-override]
        self, pool, n_survivors, rng=None, *, comparator
    ):
        indices = super().select(pool, n_survivors, rng=rng, comparator=comparator)
        if self.drop > 0:
            return indices[: max(0, len(indices) - self.drop)]
        return np.append(indices, indices[-1])


@pytest.mark.parametrize("drop", [-1, 1], ids=["more", "fewer"])
def test_a_survivor_selection_must_return_the_asked_count(drop: int) -> None:
    problem = sphere_problem_bounded_by_five()
    algorithm = baseline_ga(problem)
    algorithm.survivor_selection = _WrongCount(drop)
    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(algorithm=algorithm),
        initializer=LHSInitializer(4, 4),
        termination=max_gen(2),
    )
    with (
        pytest.raises(ValidationError) as raised,
        optimizer.create_runtime(seed=1) as runtime,
    ):
        runtime.run()
    message = str(raised.value)
    assert "_WrongCount" in message
    assert "4" in message
    assert ("3" if drop == 1 else "5") in message


def _selection_ga(*, survivor_selection, population_size=None):
    from saealib import (
        GA,
        CrossoverBLXAlpha,
        MutationPolynomial,
        TournamentSelection,
    )

    return GA(
        CrossoverBLXAlpha(prob=0.9, alpha=0.4),
        MutationPolynomial(eta=20),
        TournamentSelection(2),
        survivor_selection,
        population_size=population_size,
    )


def test_ga_supplies_first_child_and_uses_runtime_population_size(
    checked_runtime,
) -> None:
    seen: list[tuple[int, int, int | None]] = []

    class RecordingSurvivors(TruncationSelection):
        def select(self, pool, n_survivors, rng=None, *, first_child=None, comparator):
            seen.append((len(pool), n_survivors, first_child))
            return super().select(
                pool,
                n_survivors,
                rng=rng,
                first_child=first_child,
                comparator=comparator,
            )

    problem = sphere_problem_bounded_by_five()
    algorithm = _selection_ga(
        survivor_selection=RecordingSurvivors(), population_size=3
    )
    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(algorithm=algorithm),
        initializer=LHSInitializer(6, 4),
        termination=max_gen(4),
    )
    with checked_runtime(optimizer, seed=13) as runtime:
        runtime.step()
        assert len(runtime.optimizer.observation.population) == 4
        runtime.step()
        assert len(runtime.optimizer.observation.population) == 3
        runtime.request(SetParameter("strategy.algorithm", "population_size", 5))
        runtime.step()
        assert len(runtime.optimizer.observation.population) == 5
    assert seen == [(7, 3, 4), (8, 5, 3)]


def test_survivor_selection_without_first_child_still_runs(checked_runtime) -> None:
    class SelectorWithoutFirstChild(TruncationSelection):
        def select(  # ty: ignore[incompatible-method-override]
            self, pool, n_survivors, rng=None, *, comparator
        ):
            return super().select(pool, n_survivors, rng=rng, comparator=comparator)

    optimizer = Optimizer(
        sphere_problem_bounded_by_five(),
        strategy=DirectStrategy(
            algorithm=_selection_ga(survivor_selection=SelectorWithoutFirstChild())
        ),
        initializer=LHSInitializer(4, 4),
        termination=max_gen(2),
    )
    population_size = None
    try:
        with checked_runtime(optimizer, seed=14) as runtime:
            runtime.step()
            runtime.step()
            population_size = len(runtime.optimizer.observation.population)
    except TypeError as error:
        raise AssertionError(
            "a selector without first_child was called with an unexpected argument"
        ) from error
    assert population_size == 4


def test_survivor_selection_first_child_on_partial_and_empty_offspring(
    checked_runtime,
) -> None:
    from saealib import (
        Population,
        PopulationAttribute,
        SingleObjectiveComparator,
        standalone,
    )

    seen: list[tuple[int, int, int | None]] = []

    class RecordingSelection(TruncationSelection):
        def select(self, pool, n_survivors, rng=None, *, first_child=None, comparator):
            seen.append((len(pool), n_survivors, first_child))
            return super().select(
                pool,
                n_survivors,
                rng=rng,
                first_child=first_child,
                comparator=comparator,
            )

    problem = sphere_problem_bounded_by_five()
    algorithm = _selection_ga(
        survivor_selection=RecordingSelection(), population_size=3
    )
    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(n_offspring=2, algorithm=algorithm),
        initializer=LHSInitializer(4, 4),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=67) as runtime:
        runtime.step()
        runtime.step()
    assert seen == [(6, 3, 4)]

    attrs = [
        PopulationAttribute("x", np.float64, (2,)),
        PopulationAttribute("f", np.float64, (1,)),
        PopulationAttribute("g", np.float64, (0,)),
        PopulationAttribute("cv", np.float64, ()),
        PopulationAttribute("id", np.int64, (), default=-1),
    ]
    population = Population(attrs, 4)
    population.extend(
        {
            "x": np.zeros((4, 2)),
            "f": np.zeros((4, 1)),
            "g": np.zeros((4, 0)),
            "cv": np.zeros(4),
        }
    )
    empty = population.empty_like(capacity=0)
    standalone_ga = _selection_ga(survivor_selection=RecordingSelection())
    with standalone(standalone_ga, problem=problem, rng=np.random.default_rng(69)):
        result = standalone_ga.tell(
            population,
            empty,
            None,
            comparator=SingleObjectiveComparator(),
        )
    assert len(result) == 4
    assert seen[-1] == (4, 4, 4)
