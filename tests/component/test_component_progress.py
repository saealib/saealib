"""The progress counters of components and the standalone binding block."""

from __future__ import annotations

import copy
import pickle
from typing import Any

import numpy as np
import pytest
from _support.component_doubles import SingleObjectiveProblemStub
from _support.component_fixtures import ScoreColumns
from _support.problems import sphere_problem_bounded_by_five
from _support.strategy_nodes import ScaledStrategy

from saealib import (
    GA,
    BoundReinit,
    CrossoverSBX,
    DirectStrategy,
    EHVIAcquisition,
    MeanPrediction,
    MutationPolynomial,
    NSGA3Comparator,
    Optimizer,
    ParEGOAcquisition,
    ParetoComparator,
    Population,
    PopulationAttribute,
    ProbabilityOfFeasibility,
    Problem,
    RandomInitializer,
    SingleObjectiveComparator,
    StochasticRanking,
    TournamentSelection,
    TruncationSelection,
    max_fe,
    max_steps,
    runtime_parameters,
    standalone,
)
from saealib.component import Component, updates
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution.driving import Progress
from saealib.population import Archive
from saealib.surrogate.prediction import SurrogatePrediction

CANDIDATES = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])


def _ga(mutation: Any = None) -> GA:
    return GA(
        CrossoverSBX(prob=0.9, eta=15),
        MutationPolynomial(eta=20) if mutation is None else mutation,
        TournamentSelection(2),
        TruncationSelection(),
    )


def _archive(f: np.ndarray) -> Archive:
    values = np.asarray(f, dtype=float)
    archive = Archive(
        [
            PopulationAttribute("x", np.float64, (2,)),
            PopulationAttribute("f", np.float64, (values.shape[1],)),
        ],
        init_capacity=8,
    )
    for row in range(len(values)):
        archive.add(
            x=np.array([0.05 * row, -0.05 * row]),
            f=values[row],
        )
    return archive


def _prediction(n_obj: int = 1, *, std: bool = True) -> SurrogatePrediction:
    value = np.linspace(0.5, 1.5, len(CANDIDATES) * n_obj).reshape(
        len(CANDIDATES), n_obj
    )
    return SurrogatePrediction.objective(
        value=value,
        std=np.full_like(value, 0.25) if std else None,
        x=CANDIDATES,
    )


def _population(f: np.ndarray, cv: np.ndarray | None = None) -> Population:
    values = np.asarray(f, dtype=float)
    rows = len(values)
    population = Population(
        [
            PopulationAttribute("f", np.float64, (values.shape[1],)),
            PopulationAttribute("cv", np.float64, (), default=0.0),
            PopulationAttribute("id", np.int64, (), default=-1),
        ],
        max(rows, 1),
    )
    if rows:
        population._extend_internal(
            {
                "f": values,
                "cv": np.zeros(rows) if cv is None else np.asarray(cv, dtype=float),
                "id": np.arange(rows, dtype=np.int64),
            },
            preserve_ids=True,
        )
    return population


def _problem(direction: list[float]) -> Problem:
    return Problem(
        func=lambda x: np.asarray(
            [
                float(np.sum((np.asarray(x, dtype=float) - i) ** 2))
                for i in range(len(direction))
            ]
        )
        if len(direction) > 1
        else float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=len(direction),
        direction=np.asarray(direction, dtype=float),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )


class _ProgressReader(ScoreColumns):
    def __init__(self) -> None:
        self.armed = False

    def get_required_attrs(self, problem: Any) -> list[Any]:
        del problem
        if self.armed:
            return [
                PopulationAttribute(
                    f"step_{self.progress.step}", np.float64, (), default=0.0
                )
            ]
        return []


class _Undictable(Component):
    def __getattribute__(self, name: str) -> Any:
        if name == "__dict__":
            raise RuntimeError("binding failed")
        return object.__getattribute__(self, name)


class _Counting(Component):
    reads: int = 0

    def __getattribute__(self, name: str) -> Any:
        if name == "__dict__":
            type(self).reads += 1
        return object.__getattribute__(self, name)


class _Holder(Component):
    def __init__(self, first: Any, second: Any) -> None:
        self.first = first
        self.second = second


class _BoomRoot(Component):
    def __init__(self, first: Any, second: Any) -> None:
        self.first = first
        self.second = second

    def __getattribute__(self, name: str) -> Any:
        if name == "__dict__":
            raise RuntimeError("binding started")
        return object.__getattribute__(self, name)


def test_progress_cannot_be_assigned_or_deleted() -> None:
    component = SingleObjectiveComparator()
    for change in (
        lambda: setattr(component, "progress", None),
        lambda: delattr(component, "progress"),
    ):
        with pytest.raises(ConfigurationError) as refused:
            change()
        assert refused.value.code == "reserved_attribute"


@pytest.mark.parametrize(
    "declaration",
    [
        pytest.param({"progress": 1}, id="attribute"),
        pytest.param({"progress": property(lambda self: 1)}, id="property"),
        pytest.param({"progress": lambda self: 1}, id="method"),
        pytest.param({"__annotations__": {"progress": int}}, id="annotation"),
        pytest.param({"__slots__": ("progress",)}, id="slot"),
    ],
)
def test_progress_cannot_be_declared_in_a_component_class(
    declaration: dict[str, Any],
) -> None:
    with pytest.raises(ConfigurationError) as refused:
        type("Reserved", (Component,), declaration)
    assert refused.value.code == "reserved_attribute"


def test_progress_cannot_be_a_runtime_parameter() -> None:
    with pytest.raises(ConfigurationError) as refused:
        runtime_parameters("progress")
    assert refused.value.code == "reserved_attribute"


def test_progress_cannot_be_declared_by_an_updates_handler() -> None:
    with pytest.raises(ConfigurationError) as refused:

        class Reserved(Component):
            @updates("progress")
            def _set(self, **options: Any) -> None:
                self.options = options

    assert refused.value.code == "reserved_attribute"


def test_reading_progress_outside_a_run_raises_component_unbound() -> None:
    with pytest.raises(ConfigurationError) as refused:
        SingleObjectiveComparator().progress
    assert refused.value.code == "component_unbound"
    assert "standalone" in str(refused.value)


def test_reading_progress_while_declaring_columns_is_refused(
    checked_runtime: Any,
) -> None:
    reader = _ProgressReader()
    reader.armed = True
    optimizer = Optimizer(
        sphere_problem_bounded_by_five(),
        strategy=ScaledStrategy(second=reader),
        initializer=RandomInitializer(2, 2),
        termination=max_steps(1),
    )
    with pytest.raises(ConfigurationError) as refused, checked_runtime(optimizer):
        pass
    assert refused.value.code == "declaration_reads_bound_name"


def test_standalone_yields_the_component_and_binds_its_children() -> None:
    ga = _ga()
    rng = np.random.default_rng(7)
    problem = SingleObjectiveProblemStub()
    with standalone(
        ga,
        problem=problem,
        rng=rng,
        step=1,
        fe=8,
        gen=3,
        decision_count=4,
    ) as yielded:
        assert yielded is ga
        assert ga.mutation.rng is rng
        assert ga.crossover.rng is rng
        assert ga.mutation.problem is ga.problem
        assert ga.mutation.progress == Progress(step=1, fe=8, decision_count=4, gen=3)
        assert ga.problem.direction == problem.direction


def test_standalone_unbinds_every_component_after_the_block() -> None:
    ga = _ga()
    with standalone(ga, rng=np.random.default_rng(0)):
        pass
    for part in (ga, ga.crossover, ga.mutation):
        with pytest.raises(ConfigurationError) as refused:
            part.rng
        assert refused.value.code == "component_unbound"
        with pytest.raises(ConfigurationError) as refused_progress:
            part.progress
        assert refused_progress.value.code == "component_unbound"


def test_standalone_unbinds_every_component_when_the_body_raises() -> None:
    ga = _ga()
    with (
        pytest.raises(RuntimeError, match="body failed") as raised,
        standalone(ga, rng=np.random.default_rng(0)),
    ):
        raise RuntimeError("body failed")
    assert raised.value is not None
    for part in (ga, ga.crossover, ga.mutation):
        with pytest.raises(ConfigurationError) as refused:
            part.progress
        assert refused.value.code == "component_unbound"


def test_standalone_unbinds_every_component_when_binding_fails_halfway() -> None:
    first = _Counting()
    second = _Undictable()
    root = _Holder(first, second)
    _Counting.reads = 0
    with (
        pytest.raises(RuntimeError, match="binding failed") as raised,
        standalone(root, rng=np.random.default_rng(0)),
    ):
        pass
    assert raised.value is not None
    assert _Counting.reads > 0
    for part in (root, first, second):
        with pytest.raises(ConfigurationError) as refused:
            part.rng
        assert refused.value.code == "component_unbound"


def test_standalone_refuses_a_component_another_standalone_bound() -> None:
    bound = SingleObjectiveComparator()
    root = _BoomRoot(bound, Component())
    outer_rng = np.random.default_rng(1)
    inner_rng = np.random.default_rng(2)
    with standalone(
        bound,
        rng=outer_rng,
        step=1,
        fe=5,
        gen=2,
        decision_count=3,
    ):
        with (
            pytest.raises(ConfigurationError) as refused,
            standalone(root, rng=inner_rng, step=9, fe=90, gen=9),
        ):
            pass
        assert refused.value.code == "component_already_bound"
        assert "another run" not in str(refused.value)
        with pytest.raises(ConfigurationError) as unbound:
            root.rng
        assert unbound.value.code == "component_unbound"
        with pytest.raises(ConfigurationError) as unbound_second:
            root.second.rng
        assert unbound_second.value.code == "component_unbound"
        assert bound.rng is outer_rng
        assert bound.progress == Progress(step=1, fe=5, decision_count=3, gen=2)
    with pytest.raises(ConfigurationError) as unbound_after:
        bound.progress
    assert unbound_after.value.code == "component_unbound"


def test_standalone_refuses_a_component_a_run_bound(checked_runtime: Any) -> None:
    optimizer = Optimizer(
        sphere_problem_bounded_by_five(),
        strategy=DirectStrategy(algorithm=_ga()),
        initializer=RandomInitializer(2, 2),
        termination=max_steps(1),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        mutation = runtime.optimizer.strategy.algorithm.mutation
        with (
            pytest.raises(ConfigurationError) as refused,
            standalone(mutation, rng=np.random.default_rng(0)),
        ):
            pass
        assert refused.value.code == "component_already_bound"
        assert "another run" not in str(refused.value)
        assert mutation.progress.step == 0
    with standalone(
        mutation, rng=np.random.default_rng(0), step=4, fe=6, gen=2, decision_count=1
    ):
        assert mutation.progress.step == 4


def test_standalone_without_a_problem_refuses_to_read_problem() -> None:
    ga = _ga()
    with standalone(ga, rng=np.random.default_rng(0)):
        for part in (ga, ga.mutation):
            with pytest.raises(ConfigurationError) as refused:
                part.problem
            assert refused.value.code == "component_unbound"


def test_standalone_without_an_rng_binds_a_fresh_generator() -> None:
    ga = _ga()
    with standalone(ga):
        first = ga.mutation.rng
        assert isinstance(first, np.random.Generator)
        assert ga.crossover.rng is first
    with standalone(ga):
        second = ga.mutation.rng
        assert isinstance(second, np.random.Generator)
        assert second is not first
        assert second.bit_generator.state != first.bit_generator.state


def test_standalone_progress_values_are_built_on_every_read() -> None:
    ga = _ga()
    with standalone(
        ga,
        rng=np.random.default_rng(0),
        step=2,
        fe=7,
        gen=3,
        decision_count=5,
    ):
        first = ga.mutation.progress
        second = ga.mutation.progress
        assert first == second == Progress(step=2, fe=7, decision_count=5, gen=3)
        assert first is not second


def test_standalone_explicit_seed_matches_a_direct_call_whatever_the_rng() -> None:
    bounds = (np.full(2, -1.0), np.full(2, 1.0))
    candidates = np.array([[0.1, 0.2], [0.3, -0.4], [0.0, 0.0]])
    direct = MutationPolynomial(eta=20).mutate_batch(
        candidates, bounds, rng=np.random.default_rng(5)
    )
    results = []
    for rng_seed in (1, 99):
        mutation = MutationPolynomial(eta=20)
        mutation.seed = 5
        with standalone(mutation, rng=np.random.default_rng(rng_seed)):
            results.append(mutation.mutate_batch(candidates, bounds))
    for result in results:
        np.testing.assert_array_equal(result, direct)


def test_a_mutation_reads_its_progress_inside_a_problem_free_standalone_block() -> None:
    seen: list[tuple[int, int, int, int]] = []

    class RecordingMutation(MutationPolynomial):
        def mutate_batch(
            self, candidates_batch: np.ndarray, mutate_range: Any, rng: Any = None
        ) -> np.ndarray:
            counters = self.progress
            seen.append(
                (
                    counters.step,
                    counters.fe,
                    counters.gen,
                    counters.decision_count,
                )
            )
            return super().mutate_batch(candidates_batch, mutate_range, rng)

    ga = GA(
        CrossoverSBX(prob=0.9, eta=15),
        RecordingMutation(eta=20),
        TournamentSelection(2),
        TruncationSelection(),
    )
    bounds = (np.full(2, -1.0), np.full(2, 1.0))
    candidates = np.array([[0.1, 0.2], [0.3, -0.4], [0.0, 0.0]])
    with standalone(
        ga,
        rng=np.random.default_rng(5),
        step=2,
        fe=9,
        gen=4,
        decision_count=7,
    ):
        result = ga.mutation.mutate_batch(candidates, bounds)
    expected = MutationPolynomial(eta=20).mutate_batch(
        candidates, bounds, rng=np.random.default_rng(5)
    )
    np.testing.assert_array_equal(result, expected)
    assert seen == [(2, 9, 4, 7)]


def test_standalone_restores_remembered_directions(checked_runtime: Any) -> None:
    f = np.array([[1.0], [3.0], [2.0], [4.0]])
    pop = _population(f)
    direct = SingleObjectiveComparator().sort_population(pop)
    comparator = SingleObjectiveComparator()
    with standalone(comparator, problem=_problem([1.0])):
        inside = comparator.sort_population(pop)
        assert inside.tolist() == direct[::-1].tolist()
    np.testing.assert_array_equal(comparator.sort_population(pop), direct)
    assert comparator.direction is None
    assert "_last_direction" not in vars(comparator)

    raised = SingleObjectiveComparator()
    with (
        pytest.raises(RuntimeError, match="block failed"),
        standalone(raised, problem=_problem([1.0])),
    ):
        raise RuntimeError("block failed")
    np.testing.assert_array_equal(raised.sort_population(pop), direct)
    assert raised.direction is None

    first = SingleObjectiveComparator()
    failed = _Holder(first, _Undictable())
    with (
        pytest.raises(RuntimeError, match="binding failed"),
        standalone(failed, problem=_problem([1.0])),
    ):
        pass
    np.testing.assert_array_equal(first.sort_population(pop), direct)
    assert first.direction is None

    optimizer = Optimizer(
        _problem([1.0]),
        strategy=DirectStrategy(algorithm=_ga()),
        comparator=SingleObjectiveComparator(),
        initializer=RandomInitializer(2, 2),
        termination=max_steps(1),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        remembered = runtime.optimizer.comparator
        runtime.run()
    before = remembered.sort_population(pop)
    assert before.tolist() == direct[::-1].tolist()
    with standalone(remembered, problem=_problem([-1.0])):
        assert remembered.sort_population(pop).tolist() == direct.tolist()
    np.testing.assert_array_equal(remembered.sort_population(pop), before)
    assert remembered.direction.tolist() == [1.0]


def test_standalone_validates_seed_and_rng_before_binding() -> None:
    for bad_seed in (-1, True, "bad", []):
        component = MutationPolynomial(eta=20)
        component.seed = bad_seed
        with (
            pytest.raises(ConfigurationError) as refused,
            standalone(component, rng=np.random.default_rng(0)),
        ):
            pass
        assert refused.value.code == "invalid_seed"
        with pytest.raises(ConfigurationError) as unbound:
            component.rng
        assert unbound.value.code == "component_unbound"

    component = MutationPolynomial(eta=20)
    with (
        pytest.raises(ValidationError, match=r"numpy\.random\.Generator"),
        standalone(component, rng=5),
    ):
        pass
    with pytest.raises(ConfigurationError) as unbound_rng:
        component.rng
    assert unbound_rng.value.code == "component_unbound"


def test_single_objective_comparator_matches_direct_call_without_a_problem() -> None:
    f = np.array([[1.0], [3.0], [2.0]])
    direct = SingleObjectiveComparator().sort_population(
        _population(f), direction=[1.0]
    )
    comparator = SingleObjectiveComparator()
    with standalone(comparator):
        inside = comparator.sort_population(_population(f), direction=[1.0])
    np.testing.assert_array_equal(inside, direct)


def test_comparator_argument_direction_wins_over_the_standalone_problem() -> None:
    f = np.array([[1.0, 2.0], [3.0, 0.5], [2.0, 1.0]])
    direct = ParetoComparator().sort_population(_population(f), direction=[1.0, -1.0])
    with standalone(ParetoComparator(), problem=_problem([-1.0, -1.0])) as comparator:
        by_argument = comparator.sort_population(_population(f), direction=[1.0, -1.0])
        by_problem = comparator.sort_population(_population(f))
    np.testing.assert_array_equal(by_argument, direct)
    np.testing.assert_array_equal(
        by_problem,
        ParetoComparator().sort_population(_population(f), direction=[-1.0, -1.0]),
    )


def test_nsga3_comparator_draws_from_the_standalone_rng_without_a_problem() -> None:
    refs = np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
    f = np.array(
        [
            [0.0, 1.0],
            [1.0, 0.0],
            [0.5, 0.5],
            [0.5, 0.5],
            [0.5, 0.5],
        ]
    )

    def order(seed: int) -> np.ndarray:
        comparator = NSGA3Comparator(refs)
        with standalone(comparator, rng=np.random.default_rng(seed)):
            return comparator.sort_population(_population(f))

    np.testing.assert_array_equal(order(1), order(1))
    assert not np.array_equal(order(1), order(2))


def test_nsga3_comparator_seed_wins_over_the_standalone_rng() -> None:
    refs = np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
    f = np.array(
        [
            [0.0, 1.0],
            [1.0, 0.0],
            [0.5, 0.5],
            [0.5, 0.5],
            [0.5, 0.5],
        ]
    )
    direct = NSGA3Comparator(refs, seed=42).sort_population(_population(f))
    orders = []
    for rng, problem in (
        (np.random.default_rng(1), None),
        (np.random.default_rng(99), _problem([-1.0, -1.0])),
    ):
        comparator = NSGA3Comparator(refs, seed=42)
        with standalone(comparator, rng=rng, problem=problem):
            orders.append(comparator.sort_population(_population(f)))
    for order in orders:
        np.testing.assert_array_equal(order, direct)


def test_stochastic_ranking_draws_from_the_standalone_rng_without_a_problem() -> None:
    f = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]])
    cv = np.array([3.0, 0.0, 2.0, 0.0, 1.0, 0.0])

    def order(seed: int) -> np.ndarray:
        comparator = SingleObjectiveComparator(
            constraint_rule=StochasticRanking(pf=0.45)
        )
        with standalone(comparator, rng=np.random.default_rng(seed)):
            return comparator.sort_population(_population(f, cv))

    np.testing.assert_array_equal(order(1), order(1))
    assert not np.array_equal(order(1), order(2))


def test_stochastic_ranking_seed_wins_over_the_standalone_rng() -> None:
    f = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]])
    cv = np.array([3.0, 0.0, 2.0, 0.0, 1.0, 0.0])
    direct = SingleObjectiveComparator(
        constraint_rule=StochasticRanking(pf=0.45, seed=3)
    ).sort_population(_population(f, cv))
    orders = []
    for rng, problem in (
        (np.random.default_rng(1), None),
        (np.random.default_rng(99), _problem([-1.0])),
    ):
        comparator = SingleObjectiveComparator(
            constraint_rule=StochasticRanking(pf=0.45, seed=3)
        )
        with standalone(comparator, rng=rng, problem=problem):
            orders.append(comparator.sort_population(_population(f, cv)))
    for order in orders:
        np.testing.assert_array_equal(order, direct)


def test_probability_of_feasibility_matches_direct_call_without_a_problem() -> None:
    archive = _archive(np.array([[0.0], [1.0], [2.0]]))
    prediction = _prediction(std=True)
    arguments = {
        "rng": np.random.default_rng(0),
        "progress": Progress(step=0, fe=0, decision_count=0, gen=0),
    }
    direct = ProbabilityOfFeasibility().evaluate(
        CANDIDATES, prediction, archive, **arguments
    )
    acquisition = ProbabilityOfFeasibility()
    with standalone(acquisition):
        inside = acquisition.evaluate(
            CANDIDATES,
            prediction,
            archive,
            rng=np.random.default_rng(0),
            progress=arguments["progress"],
        )
    np.testing.assert_array_equal(inside.scores, direct.scores)


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(
            lambda: ParEGOAcquisition(alpha=0.1, rng=np.random.default_rng(3)),
            id="parego",
        ),
        pytest.param(
            lambda: EHVIAcquisition(n_samples=8, rng=np.random.default_rng(3)),
            id="ehvi",
        ),
    ],
)
def test_constructor_rng_acquisitions_match_direct_calls_without_a_problem(
    build: Any,
) -> None:
    archive = _archive(np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]]))
    prediction = _prediction(2, std=True)

    def run(acquisition: Any) -> Any:
        if isinstance(acquisition, ParEGOAcquisition):
            return acquisition.compute_reference(archive)
        reference = acquisition.compute_reference(archive)
        return acquisition.score(prediction, reference)

    direct = run(build())
    acquisition = build()
    with standalone(acquisition):
        inside = run(acquisition)
    for left, right in zip(direct, inside, strict=True):
        np.testing.assert_array_equal(left, right)


def test_parego_evaluate_matches_direct_call_without_a_problem() -> None:
    archive = _archive(np.array([[0.0, 1.0], [10.0, 0.0], [5.0, 0.5]]))
    prediction = _prediction(2, std=True)
    progress = Progress(step=1, fe=4, decision_count=1, gen=0)

    def evaluate(acquisition: Any) -> np.ndarray:
        return acquisition.evaluate(
            CANDIDATES,
            prediction,
            archive,
            rng=np.random.default_rng(0),
            progress=progress,
        ).scores

    direct = evaluate(ParEGOAcquisition(alpha=0.1))
    acquisition = ParEGOAcquisition(alpha=0.1)
    with standalone(acquisition):
        inside = evaluate(acquisition)
    np.testing.assert_array_equal(inside, direct)


def test_bound_reinit_draws_from_the_standalone_rng_without_a_problem() -> None:
    x = np.array([[2.0, -3.0]])
    bounds = {
        "constraints": (),
        "lb": np.array([-1.0, -1.0]),
        "ub": np.array([1.0, 1.0]),
    }

    def repair(seed: int) -> np.ndarray:
        component = BoundReinit()
        with standalone(component, rng=np.random.default_rng(seed)):
            return component.repair(x, **bounds)

    np.testing.assert_array_equal(repair(1), repair(1))
    assert not np.array_equal(repair(1), repair(2))


def test_bound_reinit_seed_wins_over_the_standalone_rng() -> None:
    x = np.array([[2.0, -3.0]])
    bounds = {
        "constraints": (),
        "lb": np.array([-1.0, -1.0]),
        "ub": np.array([1.0, 1.0]),
    }
    direct_component = BoundReinit()
    direct_component.seed = 7
    direct = direct_component.repair(x, **bounds)
    repairs = []
    for rng, problem in (
        (np.random.default_rng(1), None),
        (np.random.default_rng(99), _problem([-1.0])),
    ):
        component = BoundReinit()
        component.seed = 7
        with standalone(component, rng=rng, problem=problem):
            repairs.append(component.repair(x, **bounds))
    for repaired in repairs:
        np.testing.assert_array_equal(repaired, direct)


def test_comparator_keeps_the_last_direction_inside_a_problem_free_block(
    checked_runtime: Any,
) -> None:
    f = np.array([[1.0, 3.0], [2.0, 1.0], [0.0, 2.0]])
    optimizer = Optimizer(
        _problem([1.0, -1.0]),
        strategy=DirectStrategy(algorithm=_ga()),
        comparator=ParetoComparator(),
        initializer=RandomInitializer(2, 2),
        termination=max_steps(1),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        comparator = runtime.optimizer.comparator
        runtime.run()
    direct = comparator.sort_population(_population(f))
    with standalone(comparator):
        inside = comparator.sort_population(_population(f))
    np.testing.assert_array_equal(inside, direct)
    assert (
        inside.tolist()
        == ParetoComparator()
        .sort_population(_population(f), direction=[1.0, -1.0])
        .tolist()
    )


def test_acquisition_argument_direction_wins_over_the_standalone_problem() -> None:
    archive = _archive(np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]]))
    prediction = _prediction(2, std=True)
    progress = Progress(step=1, fe=4, decision_count=1, gen=0)

    def scores(acquisition: Any, direction: Any) -> np.ndarray:
        return acquisition.evaluate(
            CANDIDATES,
            prediction,
            archive,
            rng=np.random.default_rng(0),
            progress=progress,
            direction=direction,
        ).scores

    direct = scores(ParEGOAcquisition(alpha=0.1), [1.0, 1.0])
    problem_direct = scores(ParEGOAcquisition(alpha=0.1), [-1.0, -1.0])
    acquisition = ParEGOAcquisition(alpha=0.1)
    with standalone(acquisition, problem=_problem([-1.0, -1.0])):
        by_argument = scores(acquisition, [1.0, 1.0])
        by_problem = scores(acquisition, None)
    np.testing.assert_array_equal(by_argument, direct)
    np.testing.assert_array_equal(by_problem, problem_direct)


def test_with_transform_is_available_inside_a_problem_free_block() -> None:
    mutation = MutationPolynomial(eta=20)
    with standalone(mutation, rng=np.random.default_rng(0)):
        assert mutation.with_transform(x=None) is mutation


def test_problem_free_standalone_call_warns_for_with_transform_like_direct() -> None:
    archive = _archive(np.array([[0.0], [1.0], [2.0]]))
    prediction = _prediction(1, std=False)
    progress = Progress(step=1, fe=4, decision_count=1, gen=0)
    acquisition = MeanPrediction().with_transform(f=None)
    with (
        standalone(acquisition),
        pytest.warns(UserWarning, match="called outside a run"),
    ):
        acquisition.evaluate(
            CANDIDATES,
            prediction,
            archive,
            rng=np.random.default_rng(0),
            progress=progress,
        )


def test_progress_ratio_is_capped_at_one_and_is_one_without_budget() -> None:
    mutation = MutationPolynomial(eta=20)
    for fe, max_fe_value, expected in (
        (25, 100, 0.25),
        (100, 100, 1.0),
        (150, 100, 1.0),
        (0, 0, 1.0),
        (5, 0, 1.0),
    ):
        with standalone(
            mutation,
            rng=np.random.default_rng(0),
            fe=fe,
            max_fe=max_fe_value,
        ):
            assert mutation.progress.ratio == pytest.approx(expected)


def test_unknown_progress_refuses_reads_but_repr_equality_and_copies_work() -> None:
    ga = _ga()
    with standalone(ga, rng=np.random.default_rng(0), fe=50):
        progress = ga.mutation.progress
    assert "Progress" in repr(progress)
    assert copy.copy(progress) == progress
    assert copy.deepcopy(progress) == progress
    assert pickle.loads(pickle.dumps(progress)) == progress
    for attribute in ("max_fe", "ratio"):
        with pytest.raises(ConfigurationError) as refused:
            getattr(progress, attribute)
        assert refused.value.code == "unknown_max_fe"
        message = str(refused.value)
        assert "add max_fe(...) to the termination" in message
        assert "hard_max_fe" in message
        assert "reads_max_fe = True" in message
        assert "reads_max_fe = False" not in message


def test_reads_max_fe_must_be_bool_or_property_on_the_component_class() -> None:
    assert Component.reads_max_fe is False
    for value in (1, None, "True", ()):
        with pytest.raises(ConfigurationError) as refused:
            type("InvalidReadsMaxFe", (Component,), {"reads_max_fe": value})
        assert refused.value.code == "unknown_declared_value"

    class PropertyReads(Component):
        @property
        def reads_max_fe(self) -> bool:
            return True

    assert PropertyReads().reads_max_fe is True
    class_allowed = type("AllowedReadsMaxFe", (Component,), {"reads_max_fe": True})
    with pytest.raises(ConfigurationError) as refused_assignment:
        setattr(class_allowed, "reads_max_fe", 1)
    assert refused_assignment.value.code == "unknown_declared_value"


def test_reads_max_fe_property_is_checked_before_the_run(
    checked_runtime: Any,
) -> None:
    class PropertyReads(MutationPolynomial):
        enabled = True

        @property
        def reads_max_fe(self) -> bool:
            return self.enabled

    class NonBoolPropertyReads(MutationPolynomial):
        @property
        def reads_max_fe(self) -> Any:
            return 1

    def optimizer(mutation: Any, termination: Any) -> Optimizer:
        return Optimizer(
            _problem([-1.0]),
            strategy=DirectStrategy(algorithm=_ga(mutation)),
            initializer=RandomInitializer(2, 2),
            termination=termination,
        )

    with (
        pytest.raises(ConfigurationError) as refused,
        checked_runtime(optimizer(PropertyReads(eta=20), max_steps(1)), seed=0),
    ):
        pass
    assert refused.value.code == "unknown_max_fe"

    with checked_runtime(
        optimizer(PropertyReads(eta=20), max_fe(10)), seed=0
    ) as runtime:
        assert runtime.optimizer.strategy.algorithm.mutation.progress.max_fe == 10

    with (
        pytest.raises(ConfigurationError) as refused_non_bool,
        checked_runtime(optimizer(NonBoolPropertyReads(eta=20), max_fe(10)), seed=0),
    ):
        pass
    assert refused_non_bool.value.code == "unknown_declared_value"

    with checked_runtime(optimizer(MutationPolynomial(eta=20), max_steps(1)), seed=0):
        pass


def test_standalone_max_fe_sets_the_bound_and_omitted_refuses_with_hint() -> None:
    class ReadsMaxFe(MutationPolynomial):
        reads_max_fe = True

    mutation = ReadsMaxFe(eta=20)
    with standalone(
        mutation,
        rng=np.random.default_rng(0),
        fe=50,
        max_fe=200,
    ):
        assert mutation.progress.max_fe == 200
        assert mutation.progress.ratio == pytest.approx(0.25)

    with standalone(mutation, rng=np.random.default_rng(0), fe=50):
        for attribute in ("max_fe", "ratio"):
            with pytest.raises(ConfigurationError) as refused:
                getattr(mutation.progress, attribute)
            assert refused.value.code == "unknown_max_fe"
            message = str(refused.value)
            assert "max_fe=" in message
            assert "standalone" in message
            assert "hard_max_fe" in message
            assert "reads_max_fe = False" not in message


def test_standalone_validates_max_fe_like_a_problem_budget() -> None:
    mutation = MutationPolynomial(eta=20)
    for bad_value in (-1, 2.5, True, "40", np.float32(3)):
        value: Any = bad_value
        with (
            pytest.raises(ValidationError, match="hard_max_fe") as refused,
            standalone(mutation, max_fe=value),
        ):
            pass
        assert "hard_max_fe" in str(refused.value)
        with pytest.raises(ConfigurationError) as unbound:
            mutation.progress
        assert unbound.value.code == "component_unbound"

    with standalone(mutation, rng=np.random.default_rng(0), fe=1, max_fe=4):
        assert mutation.progress.max_fe == 4
        assert mutation.progress.ratio == pytest.approx(0.25)
