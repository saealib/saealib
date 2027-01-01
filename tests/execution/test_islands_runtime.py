"""Islands component: stepping order, migration, refusals and retries."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from _support.component_fixtures import (
    FixedDrawer,
    FixedInitializer,
    NoInjectedRowsAlgorithm,
)
from _support.component_fixtures import SlotComponent as _Neutral
from _support.composite_optimizers import island_optimizer
from _support.invariants import assert_published
from _support.narrowing import require
from _support.problems import islands_sphere_problem
from _support.scripted_evaluators import ScriptedEvaluator
from _support.strategy_nodes import FixedStrategy
from pymoo.algorithms.soo.nonconvex.ga import GA

from saealib import (
    GenerationEndEvent,
    GenomeGA,
    InequalityConstraint,
    OrderCrossover,
    Problem,
    PymooAlgorithm,
    SequenceMutation,
    SequentialSelection,
    SwapMutation,
    TruncationSelection,
    max_gen,
)
from saealib.algorithm.pso import PSO
from saealib.comparator import SingleObjectiveComparator
from saealib.comparator.constraint_rule import ConstraintRule
from saealib.component import (
    Component,
    Role,
    RoleMethod,
    register_role,
    roles_of,
)
from saealib.exceptions import (
    ConfigurationError,
    ReplacementRejectedError,
    ValidationError,
)
from saealib.execution._driver import _replace_row_values
from saealib.execution.commit import ReplaceComponent
from saealib.execution.driving import (
    Optimizer,
    Proposal,
    StepStatus,
)
from saealib.execution.islands import Islands
from saealib.execution.preparation import validate_preparation
from saealib.initializer import (
    GenomeInitializer,
    RandomInitializer,
)
from saealib.population import Population, PopulationAttribute
from saealib.population.genome import genome_value
from saealib.population.population import (
    OBJECTIVE_SOURCE_COLUMN,
    UNKNOWN_SOURCE_CODE,
)
from saealib.space import PermutationSpace, SequenceSpace
from saealib.strategy.direct import DirectStrategy
from saealib.variables import (
    CategoricalVariable,
    ContinuousVariable,
    IntegerVariable,
    Variable,
)


class RecordingInitializer(FixedInitializer):
    """Record each initial-population call in a shared event list."""

    def __init__(self, rows: Any, name: str, events: list[str]) -> None:
        super().__init__(rows)
        self.name = name
        self.events = events

    def initial_candidates(self, population, archive, *, limit):
        self.events.append(f"init:{self.name}")
        return super().initial_candidates(population, archive, limit=limit)


class RecordingStrategy(FixedStrategy):
    """Record each proposal call in a shared event list."""

    def __init__(self, name: str, events: list[str]) -> None:
        super().__init__(n=1)
        self.name = name
        self.events = events
        self.generator = FixedDrawer([1.0, 1.0])

    def propose(self, population, archive, *, limit, comparator=None):
        self.events.append(f"step:{self.name}:{self.progress.step}")
        return super().propose(
            population,
            archive,
            limit=limit,
            comparator=comparator,
        )

    reads = ("progress.step", "progress.fe", "progress.gen", "progress.decision_count")


def _snapshot(island: Optimizer) -> tuple[Any, ...]:
    observation = island.observation
    assert_published(observation)
    population = observation.population
    return (
        observation.step,
        observation.gen,
        observation.fe,
        observation.finish_reason,
        population.get_array("id").tolist(),
        population.get_array("x").tolist(),
        population.get_array("f").tolist(),
        population.get_array("g").tolist(),
        population.get_array("cv").tolist(),
        population.get_array(OBJECTIVE_SOURCE_COLUMN).tolist(),
        observation.archive.get_array("id").tolist(),
    )


def _run(root: Islands, problem: Problem, evaluator: Any = None, seed: int = 3):
    runtime = _runtime_configured(
        root,
        problem,
        ScriptedEvaluator() if evaluator is None else evaluator,
        seed=seed,
    )
    try:
        runtime.run()
        return [_snapshot(island) for island in root.islands]
    finally:
        runtime.close()


def test_initial_populations_precede_generations_in_island_order() -> None:
    base = islands_sphere_problem()
    events: list[str] = []
    islands = [
        Optimizer(
            strategy=RecordingStrategy("a", events),
            initializer=RecordingInitializer([[0.0, 0.0]], "a", events),
            termination=max_gen(1),
            problem=base.derive(),
        ),
        Optimizer(
            strategy=RecordingStrategy("b", events),
            initializer=RecordingInitializer([[1.0, 0.0]], "b", events),
            termination=max_gen(2),
            problem=base.derive(),
        ),
    ]
    root = Islands(islands, migration_interval=0)
    runtime = _runtime_configured(root, base, ScriptedEvaluator(), seed=1)
    try:
        runtime.run()
    finally:
        runtime.close()
    assert events == ["init:a", "init:b", "step:a:1", "step:b:1", "step:b:2"]


def test_generation_events_of_islands_precede_the_event_of_their_parent() -> None:
    base = islands_sphere_problem()

    def island() -> Optimizer:
        return island_optimizer(base.derive(), [[1.0, 0.0]], draw=[1.0, 1.0])

    root = Islands([island(), Islands([island()])], migration_interval=0)
    runtime = _runtime_configured(root, base, ScriptedEvaluator(), seed=1)
    received: list[str] = []

    def record(event: Any) -> None:
        received.append(str(event.ctx.position))

    runtime.callbacks.register(GenerationEndEvent, record)
    try:
        runtime.step()
        runtime.step()
    finally:
        runtime.close()
    inner, leaf = "islands[1]", "islands[1].islands[0]"
    assert sorted(received) == ["", "islands[0]", inner, leaf]
    assert received.index(leaf) < received.index(inner)
    assert received[-1] == ""


@pytest.mark.parametrize(
    (
        "topology",
        "rows",
        "generations",
        "interval",
        "size",
        "expected_events",
        "expected_x",
    ),
    [
        (
            "ring",
            [[[0.0, 0.0], [1.0, 0.0]], [[3.0, 0.0], [4.0, 0.0]]],
            1,
            1,
            1,
            [(0, 1), (1, 0)],
            [[[0.0, 0.0], [3.0, 0.0]], [[3.0, 0.0], [0.0, 0.0]]],
        ),
        (
            [[0, 1], [0, 0]],
            [[[0.0, 0.0], [1.0, 0.0]], [[3.0, 0.0], [4.0, 0.0]]],
            1,
            1,
            1,
            [(0, 1)],
            [[[0.0, 0.0], [1.0, 0.0]], [[3.0, 0.0], [0.0, 0.0]]],
        ),
        (
            "ring",
            [
                [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]],
                [[4.0, 0.0], [5.0, 0.0], [6.0, 0.0], [7.0, 0.0]],
                [[8.0, 0.0], [9.0, 0.0], [10.0, 0.0], [11.0, 0.0]],
            ],
            2,
            2,
            2,
            [(0, 1), (1, 2), (2, 0)],
            [
                [[0.0, 0.0], [1.0, 0.0], [8.0, 0.0], [9.0, 0.0]],
                [[4.0, 0.0], [5.0, 0.0], [0.0, 0.0], [1.0, 0.0]],
                [[8.0, 0.0], [9.0, 0.0], [0.0, 0.0], [1.0, 0.0]],
            ],
        ),
        (
            "fully_connected",
            [
                [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]],
                [[4.0, 0.0], [5.0, 0.0], [6.0, 0.0], [7.0, 0.0]],
                [[8.0, 0.0], [9.0, 0.0], [10.0, 0.0], [11.0, 0.0]],
            ],
            2,
            2,
            2,
            [(0, 1), (1, 0), (0, 2), (1, 2), (2, 0), (2, 1)],
            [
                [[0.0, 0.0], [1.0, 0.0], [8.0, 0.0], [9.0, 0.0]],
                [[8.0, 0.0], [9.0, 0.0], [0.0, 0.0], [1.0, 0.0]],
                [[8.0, 0.0], [9.0, 0.0], [0.0, 0.0], [1.0, 0.0]],
            ],
        ),
    ],
    ids=[
        "two_island_ring",
        "one_way_adjacency",
        "three_island_ring",
        "fully_connected",
    ],
)
def test_migration_rows_and_events_match_hand_derived_expectations(
    topology: Any,
    rows: list[Any],
    generations: int,
    interval: int,
    size: int,
    expected_events: list[tuple[int, int]],
    expected_x: list[Any],
) -> None:
    base = islands_sphere_problem(func=lambda x: np.asarray([float(x[0])]))
    islands = [
        island_optimizer(base.derive(), island_rows, generations=generations)
        for island_rows in rows
    ]
    root = Islands(
        islands, topology=topology, migration_interval=interval, migration_size=size
    )
    observations = _run(root, base, seed=7)
    assert root.migration_events == expected_events
    for observation, island_rows in zip(observations, expected_x, strict=True):
        np.testing.assert_array_equal(observation[5], island_rows)


@pytest.mark.parametrize("n_obj", [1, 2])
def test_migration_with_constraints_and_two_objectives_has_expected_rows(
    n_obj: int,
) -> None:
    constraints = [InequalityConstraint(lambda x: float(np.sum(x)) - 1.0)]
    base = islands_sphere_problem(n_obj=n_obj, constraints=constraints)
    islands = [
        island_optimizer(base.derive(), [[0.0, 0.0], [1.0, 1.0]], generations=1),
        island_optimizer(base.derive(), [[-1.0, -1.0], [-0.5, -0.5]], generations=1),
    ]
    root = Islands(
        islands,
        topology=[[0, 1], [0, 0]],
        migration_interval=1,
        migration_size=1,
    )
    observations = _run(root, base, seed=7)
    assert root.migration_events == [(0, 1)]
    np.testing.assert_array_equal(observations[1][5], [[-0.5, -0.5], [0.0, 0.0]])


def test_migration_size_larger_than_population_clamps_to_available_rows() -> None:
    base = islands_sphere_problem(func=lambda x: np.asarray([float(x[0])]))
    islands = [
        island_optimizer(base.derive(), [[0.0, 0.0]], generations=1),
        island_optimizer(base.derive(), [[3.0, 0.0], [4.0, 0.0]], generations=1),
    ]
    root = Islands(
        islands,
        topology=[[0, 1], [0, 0]],
        migration_interval=1,
        migration_size=5,
    )

    observations = _run(root, base, seed=7)

    assert root.migration_events == [(0, 1)]
    np.testing.assert_array_equal(observations[1][5], [[3.0, 0.0], [0.0, 0.0]])


def test_islands_same_seed_repeats_rows_and_migration_events(
    checked_runtime,
) -> None:
    base = islands_sphere_problem()

    def make_root() -> Islands:
        islands = [
            Optimizer(
                strategy=DirectStrategy(n_offspring=3, algorithm=PSO()),
                initializer=RandomInitializer(4, 3),
                termination=max_gen(2),
                problem=base.derive(),
            )
            for _ in range(2)
        ]
        return Islands(
            islands,
            topology=[[0, 1], [1, 0]],
            migration_interval=1,
            migration_size=1,
            problem=base,
        )

    def run(seed: int):
        root = make_root()
        with checked_runtime(root, seed=seed) as runtime:
            runtime.run()
            rows = [
                (
                    island.observation.population.get_array("x").copy(),
                    island.observation.population.get_array("f").copy(),
                )
                for island in runtime.optimizer.islands
            ]
            events = list(runtime.optimizer.migration_events)
        return rows, events

    first, repeated, changed = run(29), run(29), run(30)
    assert first[1]
    assert first[1] == repeated[1]
    for (left_x, left_f), (right_x, right_f) in zip(first[0], repeated[0], strict=True):
        np.testing.assert_array_equal(left_x, right_x)
        np.testing.assert_array_equal(left_f, right_f)
    assert first[1] != changed[1] or any(
        not np.array_equal(left_x, right_x) or not np.array_equal(left_f, right_f)
        for (left_x, left_f), (right_x, right_f) in zip(
            first[0], changed[0], strict=True
        )
    )


@pytest.mark.parametrize(
    ("migration_size", "topology"),
    [(1, "ring"), (2, "fully_connected")],
    ids=["ring-one", "fully-connected-two"],
)
def test_pso_islands_keep_the_corner_optimum_across_seeds(
    checked_runtime, migration_size: int, topology: str
) -> None:
    problem = Problem(
        func=lambda x: float(np.sum(x)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0, 0.0],
        ub=[1.0, 1.0],
    )
    for seed in range(6):
        islands = [
            Optimizer(
                problem.derive(),
                algorithm=PSO(),
                strategy=DirectStrategy(),
                initializer=RandomInitializer(8, 8),
                termination=max_gen(12),
            )
            for _ in range(3)
        ]
        root = Islands(
            islands,
            problem=problem,
            migration_size=migration_size,
            topology=topology,
        )
        with checked_runtime(root, seed=seed) as runtime:
            runtime.run()
            result = runtime.result()
        assert result.f is not None
        np.testing.assert_allclose(result.f, [0.0])


def test_pso_migration_transfers_shared_algorithm_columns(monkeypatch) -> None:
    from saealib.execution import islands

    base = islands_sphere_problem(
        constraints=[InequalityConstraint(lambda x: float(x[0]) + 1)]
    )
    make_command = islands.ReplaceInPopulation
    sent = []

    def migration(*, ids, rows):
        # Give the migrant distinct swarm state and no objective provenance.
        migrant = Population(
            [attr for attr in rows.attrs if attr.name != OBJECTIVE_SOURCE_COLUMN],
            len(rows),
        )
        migrant._extend_internal(
            {name: rows.get_array(name).copy() for name in migrant.schema},
            preserve_ids=True,
        )
        migrant.update_array("velocity", np.full_like(rows.velocity, 2.5))
        migrant.update_array("pbest_cv", np.full_like(rows.pbest_cv, 0.25))
        sent.append(migrant)
        return make_command(ids=ids, rows=migrant)

    monkeypatch.setattr(islands, "ReplaceInPopulation", migration)

    def pso_island(rows: Any) -> Optimizer:
        return Optimizer(
            strategy=DirectStrategy(n_offspring=2, algorithm=PSO()),
            initializer=FixedInitializer(rows),
            termination=max_gen(1),
            problem=base.derive(),
        )

    root = Islands(
        [
            pso_island([[0.0, 0.0], [1.0, 0.0]]),
            pso_island([[3.0, 0.0], [4.0, 0.0]]),
        ],
        topology=[[0, 1], [0, 0]],
        migration_interval=1,
        migration_size=1,
    )
    runtime = _runtime_configured(root, base, ScriptedEvaluator(), seed=7)
    try:
        runtime.run()
        assert_published(root.islands[1].observation)
        target = root.islands[1].observation.population
    finally:
        runtime.close()

    (source,) = sent
    (index,) = np.flatnonzero(np.all(target.x == source.x[0], axis=1))
    for column in ("f", "g", "cv", "pbest_x", "pbest_f", "pbest_cv", "velocity"):
        np.testing.assert_array_equal(
            target.get_array(column)[index], source.get_array(column)[0]
        )
    assert target.get_array(OBJECTIVE_SOURCE_COLUMN)[index] == 255


def test_islands_end_at_different_times_and_finished_island_skips_later_edges() -> None:
    base = islands_sphere_problem()
    islands = [
        island_optimizer(base.derive(), [[0.0, 0.0], [1.0, 0.0]], generations=1),
        island_optimizer(base.derive(), [[2.0, 0.0], [3.0, 0.0]], generations=2),
        island_optimizer(base.derive(), [[4.0, 0.0], [5.0, 0.0]], generations=3),
    ]
    root = Islands(islands, topology="ring", migration_interval=1, migration_size=1)
    runtime = _runtime_configured(root, base, ScriptedEvaluator(), seed=7)
    try:
        runtime.run()
        assert_published(root.observation)
        assert root.observation.finish_reason == "children_finished"
        assert all(island.observation.finish_reason is not None for island in islands)
        assert len(root.observation.population) == 0
        assert len(root.observation.archive) == 0
        assert len(root.observation.pareto_archive) == 0
        assert root.migration_events
    finally:
        runtime.close()


def test_migration_reads_all_edges_before_writing_any() -> None:
    base = islands_sphere_problem()
    islands = [
        island_optimizer(
            base.derive(),
            [[0.0, 0.0], [1.0, 0.0]],
            generations=1,
        ),
        island_optimizer(
            base.derive(),
            [[3.0, 0.0], [10.0, 0.0]],
            generations=1,
        ),
    ]
    root = Islands(
        islands,
        topology=[[0, 1], [1, 0]],
        migration_interval=1,
        migration_size=1,
    )
    runtime = _runtime_configured(root, base, ScriptedEvaluator(), seed=3)
    try:
        runtime.run()
        # If the second edge read the first edge's write, island 0 would
        # receive value 0 instead of island 1's pre-write best value 9.
        np.testing.assert_array_equal(
            root.islands[0].observation.population.get_array("f")[:, 0],
            [0.0, 9.0],
        )
        np.testing.assert_array_equal(
            root.islands[1].observation.population.get_array("f")[:, 0],
            [9.0, 0.0],
        )
        assert root.migration_events == [(0, 1), (1, 0)]
    finally:
        runtime.close()


class _NegatedValues(ConstraintRule):
    def apply(self, population):
        return np.zeros(len(population)), -population.get_array("f")


def test_migration_uses_each_islands_own_comparator() -> None:
    base = islands_sphere_problem(func=lambda x: np.asarray([float(x[0])]))
    reversed_order = SingleObjectiveComparator(constraint_rule=_NegatedValues())
    source = island_optimizer(
        base.derive(),
        [[0.0, 0.0], [1.0, 0.0]],
        generations=1,
    )
    target = island_optimizer(
        base.derive(),
        [[10.0, 0.0], [20.0, 0.0]],
        generations=1,
        comparator=reversed_order,
    )
    root = Islands(
        [source, target],
        topology=[[0, 1], [0, 0]],
        migration_interval=1,
        migration_size=1,
    )
    runtime = _runtime_configured(root, base, ScriptedEvaluator(), seed=1)
    try:
        runtime.run()
        np.testing.assert_array_equal(
            target.observation.population.get_array("f")[:, 0], [20.0, 0.0]
        )
    finally:
        runtime.close()


def test_target_observation_shows_migrated_population_with_source_id(
    checked_runtime: Any,
) -> None:
    base = islands_sphere_problem()
    islands = [
        island_optimizer(base.derive(), [[0.0, 0.0], [1.0, 0.0]], generations=1),
        island_optimizer(base.derive(), [[3.0, 0.0], [10.0, 0.0]], generations=1),
    ]
    root = Islands(
        islands,
        problem=base,
        topology=[[0, 1], [0, 0]],
        migration_interval=1,
        migration_size=1,
    )
    with checked_runtime(root, seed=3, evaluator=ScriptedEvaluator()) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        target = runtime.optimizer.islands[1]
        source = runtime.optimizer.islands[0]
        target_ids = target.observation.population.get_array("id").copy()
        source_id = int(source.observation.population.get_array("id")[0])
        runtime.run()
        observation = target.observation
        np.testing.assert_array_equal(
            observation.population.get_array("id"), [int(target_ids[0]), source_id]
        )
        np.testing.assert_array_equal(
            observation.population.get_array("x")[1], [0.0, 0.0]
        )
        np.testing.assert_array_equal(
            observation.population.get_array("f")[:, 0], [9.0, 0.0]
        )


def test_integer_islands_crossing_zero_finish_without_identity_error(
    checked_runtime: Any,
) -> None:
    from saealib import (
        GA,
        CrossoverSBX,
        MutationPolynomial,
        Optimizer,
        Problem,
        RandomInitializer,
        TournamentSelection,
        max_gen,
    )

    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, float) ** 2)),
        dim=3,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[IntegerVariable(-3, 3) for _ in range(3)],
    )

    def island() -> Optimizer:
        return Optimizer(
            problem.derive(),
            strategy=DirectStrategy(),
            initializer=RandomInitializer(12, 12),
            algorithm=GA(
                CrossoverSBX(prob=0.9, eta=15),
                MutationPolynomial(eta=20),
                TournamentSelection(2),
                TruncationSelection(),
            ),
            termination=max_gen(4),
        )

    root = Islands(
        [island() for _ in range(3)],
        problem=problem,
        migration_size=2,
        topology="fully_connected",
    )
    with checked_runtime(root, seed=0) as runtime:
        runtime.run()
        result = runtime.result()
        assert result.f is not None
        assert result.f[0] <= 3.0


def test_migration_values_columns_follow_source_and_target_schemas() -> None:
    source_attrs = [
        PopulationAttribute("id", np.int64, (), default=-1),
        PopulationAttribute("x", np.float64, (2,)),
        PopulationAttribute("f", np.float64, (1,)),
        PopulationAttribute("g", np.float64, (0,)),
        PopulationAttribute("cv", np.float64, (), default=0.0),
    ]
    target_attrs = [
        *source_attrs,
        PopulationAttribute(OBJECTIVE_SOURCE_COLUMN, np.uint8, (), default=0),
        PopulationAttribute("extra", np.int64, (), default=5),
    ]
    source = Population(source_attrs, 2)
    source._extend_internal(
        {
            "id": np.asarray([10, 11], dtype=np.int64),
            "x": np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64),
            "f": np.asarray([[0.5], [1.5]], dtype=np.float64),
            "g": np.empty((2, 0), dtype=np.float64),
            "cv": np.zeros(2, dtype=np.float64),
        },
        preserve_ids=True,
    )
    target = Population(target_attrs, 2)
    target._extend_internal(
        {
            "id": np.asarray([20, 21], dtype=np.int64),
            "x": np.full((2, 2), 9.0, dtype=np.float64),
            "f": np.full((2, 1), 9.0, dtype=np.float64),
            "g": np.empty((2, 0), dtype=np.float64),
            "cv": np.full(2, 7.0, dtype=np.float64),
            OBJECTIVE_SOURCE_COLUMN: np.asarray([1, 2], dtype=np.uint8),
            "extra": np.asarray([50, 51], dtype=np.int64),
        },
        preserve_ids=True,
    )
    values = _replace_row_values(source.extract(np.asarray([1])), target, 1)
    assert "id" not in values
    assert "x" not in values
    assert values["extra"].tolist() == [5]
    assert values[OBJECTIVE_SOURCE_COLUMN].tolist() == [UNKNOWN_SOURCE_CODE]
    assert values["f"].tolist() == [[1.5]]
    bad_attrs = [
        PopulationAttribute("id", np.int64, (), default=-1),
        PopulationAttribute("f", np.float64, (2,)),
    ]
    bad_target = Population(bad_attrs, 1)
    bad_target._extend_internal(
        {"id": np.asarray([1], dtype=np.int64), "f": np.zeros((1, 2))},
        preserve_ids=True,
    )
    with pytest.raises(ValidationError, match="column 'f' shape"):
        _replace_row_values(source.extract(np.asarray([0])), bad_target, 1)


def test_failed_step_after_migration_retries_to_the_uninterrupted_run() -> None:
    def run(fail: bool) -> tuple[Any, ...]:
        base = islands_sphere_problem()
        strategies = [FixedStrategy(n=1) for _ in range(3)]
        for strategy in strategies:
            strategy.generator = FixedDrawer([1.0, 1.0])
        if fail:
            strategies[2].fail_on_call = {1: RuntimeError("third island failed")}
        islands = [
            Optimizer(
                strategy=strategy,
                initializer=FixedInitializer(
                    [[float(index), 0.0], [float(index) + 0.5, 0.5]]
                ),
                termination=max_gen(2),
                problem=base.derive(),
            )
            for index, strategy in enumerate(strategies)
        ]
        root = Islands(islands, topology="ring", migration_interval=1, migration_size=1)
        runtime = _runtime_configured(root, base, ScriptedEvaluator(), seed=5)
        failures = 0
        try:
            while True:
                try:
                    status = runtime.step()
                except RuntimeError as error:
                    assert str(error) == "third island failed"
                    failures += 1
                    assert root.migration_events == []
                    for island in islands:
                        assert island.observation.finish_reason is None
                        assert island.observation.step == 0
                    continue
                if status is StepStatus.FINISHED:
                    break
            return (
                failures,
                list(root.migration_events),
                [_snapshot(island) for island in islands],
                runtime.ledger.charged,
                len(runtime.evaluator.submitted),
            )
        finally:
            runtime.close()

    uninterrupted = run(False)
    failed = run(True)
    assert failed[0] == 1
    assert failed[1:] == uninterrupted[1:]


def test_migration_events_and_rows_are_undone_when_a_later_island_fails() -> None:
    base = islands_sphere_problem()
    strategies = [FixedStrategy(n=1) for _ in range(3)]
    strategies[2].fail_on_call = {1: RuntimeError("third island failed")}
    islands = [
        Optimizer(
            strategy=strategies[index],
            initializer=FixedInitializer(
                [[float(index), 0.0], [float(index) + 0.5, 0.5]]
            ),
            termination=max_gen(2),
            problem=base.derive(),
        )
        for index in range(3)
    ]
    root = Islands(islands, topology="ring", migration_interval=1, migration_size=1)
    runtime = _runtime_configured(root, base, ScriptedEvaluator(), seed=5)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        before = [_snapshot(island) for island in islands]
        # Advance island 0 and 1, then fail island 2 after the first migration
        # checked after island 1 advanced.
        with pytest.raises(RuntimeError, match="third island failed"):
            runtime.step()
        assert root.migration_events == []
        assert [_snapshot(island) for island in islands] == before
    finally:
        runtime.close()


def test_islands_reject_bool_and_invalid_numbers_and_topology() -> None:
    base = islands_sphere_problem()
    island = island_optimizer(base.derive(), [[0.0, 0.0]])
    for interval in (True, False, 1.5, "1"):
        with pytest.raises(ValidationError, match="migration_interval"):
            Islands([island], migration_interval=interval)
    for size in (True, False, 0, -1, 1.5):
        with pytest.raises(ValidationError, match="migration_size"):
            Islands([island], migration_size=size)
    with pytest.raises(ValidationError, match="either topology or adjacency"):
        Islands(
            [island],
            topology="fully_connected",
            adjacency=[[0, 0], [0, 0]],
        )
    for topology in ("unknown", [[1, 0, 0], [0, 1, 0]], [["yes", 0]]):
        with pytest.raises(ValidationError):
            Islands([island, island], topology=topology)


def test_empty_islands_is_accepted_and_finishes_without_children() -> None:
    base = islands_sphere_problem()
    root = Islands([])
    runtime = _runtime_configured(root, base, ScriptedEvaluator(), seed=1)
    try:
        state = runtime.run()
        assert state.finish_reason is not None
        assert len(state.population) == 0
        assert len(state.archive) == 0
        assert root.migration_events == []
    finally:
        runtime.close()


def test_migration_allows_different_problems_when_nothing_migrates() -> None:
    base = islands_sphere_problem(dim=2)
    other = islands_sphere_problem(dim=3, n_obj=2)
    root = Islands(
        [
            island_optimizer(base.derive(), [[0.0, 0.0]], generations=1),
            island_optimizer(other, [[0.0, 0.0, 0.0]], generations=1),
        ],
        migration_interval=0,
    )
    observations = _run(root, base)
    assert observations
    assert root.migration_events == []
    assert root.islands[1].observation.problem.dim == 3
    assert root.islands[1].observation.problem.n_obj == 2


def test_islands_refuse_problem_mismatch_on_enabled_edge_with_position() -> None:
    base = islands_sphere_problem(dim=2)
    other = islands_sphere_problem(
        dim=2,
        func=lambda x: np.asarray([float(np.sum(np.asarray(x, dtype=float)))]),
    )
    islands = [
        island_optimizer(base.derive(), [[0.0, 0.0]], generations=1),
        island_optimizer(other.derive(), [[1.0, 0.0]], generations=1),
    ]
    evaluator = ScriptedEvaluator()
    root = Islands(islands, migration_interval=1)
    with pytest.raises(ConfigurationError) as raised:
        _runtime_configured(root, base, evaluator, seed=1)
    assert str(raised.value.diagnostics[0].path) == "islands[1]"
    assert evaluator.submitted == []


def test_derived_bounds_may_differ_for_connected_islands() -> None:
    base = islands_sphere_problem()
    narrow = base.derive(lb=[-1.0, -1.0], ub=[1.0, 1.0])
    islands = [
        island_optimizer(base.derive(), [[0.0, 0.0], [2.0, 0.0]], generations=1),
        island_optimizer(narrow, [[3.0, 0.0], [4.0, 0.0]], generations=1),
    ]
    root = Islands(
        islands, topology=[[0, 1], [0, 0]], migration_interval=1, migration_size=1
    )
    runtime = _runtime_configured(root, base, ScriptedEvaluator(), seed=1)
    try:
        runtime.run()
        # The moved source row 0.0 lies inside the target bounds; a source row
        # outside them would also move, as bounds are not part of compatibility.
        assert root.migration_events == [(0, 1)]
    finally:
        runtime.close()


def test_islands_refuse_migration_when_own_component_declares_no_injected_rows() -> (
    None
):
    base = islands_sphere_problem()
    first = island_optimizer(base.derive(), [[0.0, 0.0]], generations=1)
    second = island_optimizer(base.derive(), [[1.0, 0.0]], generations=1)
    require(second.strategy).extra = NoInjectedRowsAlgorithm()
    root = Islands([first, second], migration_interval=1)
    with pytest.raises(ConfigurationError) as raised:
        _runtime_configured(root, base, ScriptedEvaluator(), seed=1)
    assert "population.accepts_injected_rows=False" in str(raised.value)
    assert str(raised.value.diagnostics[0].path) == "islands[1].strategy.extra"


def test_pymoo_engine_island_is_refused_when_migration_reaches_it() -> None:
    base = islands_sphere_problem()
    algorithm = PymooAlgorithm(GA(pop_size=2))
    pymoo_island = Optimizer(
        strategy=DirectStrategy(n_offspring=2, algorithm=algorithm),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(1),
        problem=base.derive(),
    )
    other = island_optimizer(base.derive(), [[1.0, 0.0]], generations=1)
    root = Islands([pymoo_island, other], migration_interval=1)
    evaluator = ScriptedEvaluator()
    with pytest.raises(ConfigurationError) as raised:
        _runtime_configured(root, base, evaluator, seed=1)
    assert "population.accepts_injected_rows=False" in str(raised.value)
    assert str(raised.value.diagnostics[0].path) == "islands[0].strategy.algorithm"
    assert evaluator.submitted == []


def test_an_island_that_only_gives_rows_may_decline_to_take_them() -> None:
    base = islands_sphere_problem()
    giver = island_optimizer(base.derive(), [[0.0, 0.0]], generations=2)
    require(giver.strategy).extra = NoInjectedRowsAlgorithm()
    taker = island_optimizer(base.derive(), [[2.0, 0.0]], generations=2)
    root = Islands([giver, taker], topology=[[0, 1], [0, 0]])
    runtime = _runtime_configured(root, base, ScriptedEvaluator(), seed=1)
    try:
        runtime.run()
        assert root.migration_events
    finally:
        runtime.close()


def test_islands_refuse_anything_but_optimizers() -> None:
    with pytest.raises(
        ValidationError, match="island 1 must carry the optimization role"
    ):
        Islands(
            [
                island_optimizer(islands_sphere_problem(), [[0.0, 0.0]], generations=1),
                _Neutral(),
            ]
        )


def test_islands_accept_a_component_carrying_the_optimization_role() -> None:
    class RoleOnly(Component):
        def initialize(self, population, archive, pareto_archive, *, limit):
            return Proposal(candidates=population.empty_like())

        def propose(self, population, archive, pareto_archive, *, limit):
            return Proposal(candidates=population.empty_like())

        def apply_results(self, results, population, archive, pareto_archive) -> None:
            pass
            return population

        def should_stop(self, observation: Any) -> bool:
            return False

    register_role(RoleOnly, roles_of(Optimizer)[0])
    root = Islands([RoleOnly()])
    assert len(root.islands) == 1


def test_islands_refuse_a_component_with_a_different_optimization_role() -> None:
    class Other(Component):
        def optimize_report(self) -> None:
            return None

    register_role(
        Other,
        Role(
            name="optimization",
            methods=(
                RoleMethod(name="optimize_report", parameters=(), returns="nothing"),
            ),
        ),
    )
    with pytest.raises(ValidationError, match="must carry the optimization role"):
        Islands([Other()])


@pytest.mark.parametrize("nested", [False, True])
def test_an_optimizer_without_a_strategy_is_refused_before_any_evaluation(
    nested: bool,
) -> None:
    bare = Optimizer(
        strategy=None, initializer=RandomInitializer(2, 2), termination=max_gen(2)
    )
    root = Islands([bare]) if nested else bare
    evaluator = ScriptedEvaluator()
    with pytest.raises(ConfigurationError, match="strategy is not set") as raised:
        _runtime_configured(root, islands_sphere_problem(), evaluator, seed=1)
    path = "islands[0].strategy" if nested else "strategy"
    assert str(raised.value.diagnostics[0].path) == path
    assert evaluator.submitted == []


def test_declaration_false_is_allowed_when_migration_is_disabled() -> None:
    base = islands_sphere_problem()
    first = island_optimizer(base.derive(), [[0.0, 0.0]], generations=1)
    require(first.strategy).extra = NoInjectedRowsAlgorithm()
    second = island_optimizer(base.derive(), [[1.0, 0.0]], generations=1)
    root = Islands([first, second], migration_interval=0)
    runtime = _runtime_configured(root, base, ScriptedEvaluator(), seed=1)
    try:
        runtime.run()
        assert root.migration_events == []
    finally:
        runtime.close()


def test_an_island_without_edges_may_declare_that_it_takes_no_rows() -> None:
    base = islands_sphere_problem()
    alone = island_optimizer(base.derive(), [[0.0, 0.0]], generations=1)
    require(alone.strategy).extra = NoInjectedRowsAlgorithm()
    runtime = _runtime_configured(Islands([alone]), base, ScriptedEvaluator(), seed=1)
    try:
        runtime.run()
        assert alone.observation.gen == 1
    finally:
        runtime.close()


def test_inner_template_declaring_no_injected_rows_does_not_refuse_island() -> None:
    base = islands_sphere_problem()
    first_problem = base.derive()
    template = island_optimizer(first_problem.derive(), [[9.0, 9.0]], generations=1)
    require(template.strategy).extra = NoInjectedRowsAlgorithm()
    first = island_optimizer(first_problem, [[0.0, 0.0]], generations=2)
    require(first.strategy).inner_template = template
    second = island_optimizer(base.derive(), [[2.0, 0.0]], generations=2)
    root = Islands(
        [first, second],
        topology=[[0, 1], [0, 0]],
        migration_interval=1,
        migration_size=1,
    )
    runtime = _runtime_configured(root, base, ScriptedEvaluator(), seed=1)
    try:
        runtime.run()
        assert root.migration_events
    finally:
        runtime.close()


def test_operation_refuses_target_after_component_replacement_declares_no_rows() -> (
    None
):
    base = islands_sphere_problem()
    first = island_optimizer(base.derive(), [[0.0, 0.0], [1.0, 0.0]], generations=2)
    second = island_optimizer(base.derive(), [[2.0, 0.0], [3.0, 0.0]], generations=2)
    require(second.strategy).extra = _Neutral()
    root = Islands(
        [first, second],
        topology=[[0, 1], [0, 0]],
        migration_interval=1,
        migration_size=1,
    )
    runtime = _runtime_configured(
        root, base, ScriptedEvaluator(), seed=1, on_rejection="stop"
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        version = runtime.configuration_version
        published = runtime.optimization.published
        position = runtime.tree.position_of(require(second.strategy).extra)
        runtime.request(ReplaceComponent(position, NoInjectedRowsAlgorithm()))
        with pytest.raises(
            ReplacementRejectedError,
            match=r"population\.accepts_injected_rows=False",
        ):
            runtime.step()
        assert runtime.configuration_version == version
        assert runtime.optimization.published is published
        assert require(second.strategy).extra.__class__ is _Neutral
    finally:
        runtime.close()


def test_subclass_overriding_only_propose_works() -> None:
    base = islands_sphere_problem()
    source = island_optimizer(base.derive(), [[0.0, 0.0]], generations=1)
    target = island_optimizer(base.derive(), [[1.0, 0.0]], generations=1)
    calls: list[str] = []

    class Transfer(Islands):
        def __init__(self, source: Optimizer, target: Optimizer) -> None:
            super().__init__([source, target], migration_interval=0)
            self.every = 1

        def propose(self, population, archive, pareto_archive, *, limit):
            del archive, pareto_archive, limit
            source, target = self.islands
            source.step_once()
            calls.append("source")
            target.step_once()
            calls.append("target")
            return Proposal(candidates=population.empty_like())

    root = Transfer(source, target)
    _run(root, base)
    assert calls[:2] == ["source", "target"]
    assert set(calls) == {"source", "target"}
    assert source.observation.finish_reason is not None
    assert target.observation.finish_reason is not None
    assert root.migration_events == []


def test_islands_preparation_passes_and_root_collections_are_empty() -> None:
    base = islands_sphere_problem()
    root = Islands([island_optimizer(base.derive(), [[0.0, 0.0]], generations=1)])
    assert validate_preparation(root, base) == []
    observations = _run(root, base)
    assert observations
    observation = root.observation
    assert len(observation.population) == 0
    assert len(observation.archive) == 0
    assert len(observation.pareto_archive) == 0


@pytest.mark.parametrize("kind", ["permutation", "sequence", "mixed"])
def test_migration_keeps_genomes_with_their_values_for_each_space(kind: str) -> None:
    if kind == "permutation":
        space = PermutationSpace(5)
        problem = Problem(
            func=lambda g: np.asarray([float(np.dot(g, np.arange(1, 6)))]),
            dim=space.dim,
            n_obj=1,
            direction=np.array([-1.0]),
            space=space,
        )

        def make_island() -> Optimizer:
            algorithm = GenomeGA(
                OrderCrossover(),
                SwapMutation(),
                SequentialSelection(),
                TruncationSelection(),
            )
            return Optimizer(
                strategy=DirectStrategy(algorithm=algorithm, n_offspring=2),
                initializer=GenomeInitializer(4, 4),
                termination=max_gen(2),
                problem=problem.derive(),
            )

    elif kind == "sequence":
        space = SequenceSpace(tuple(range(4)), 2, 4)
        problem = Problem(
            func=lambda g: np.asarray(
                [float(sum((index + 1) * value for index, value in enumerate(g)))]
            ),
            dim=space.dim,
            n_obj=1,
            direction=np.array([-1.0]),
            space=space,
        )

        class SequenceCrossover(OrderCrossover):
            def apply(self, parents: Any, rng: Any = None) -> Any:
                del rng
                swapped = np.arange(len(parents)).reshape(-1, 2)[:, ::-1]
                return parents.take(swapped.reshape(-1))

        def make_island() -> Optimizer:
            algorithm = GenomeGA(
                SequenceCrossover(),
                SequenceMutation(alphabet=(0, 1, 2, 3), min_length=2, max_length=4),
                SequentialSelection(),
                TruncationSelection(),
            )
            return Optimizer(
                strategy=DirectStrategy(algorithm=algorithm, n_offspring=2),
                initializer=GenomeInitializer(4, 4),
                termination=max_gen(2),
                problem=problem.derive(),
            )

    else:
        variables: list[Variable] = [
            ContinuousVariable(0.0, 1.0),
            IntegerVariable(0, 9),
            CategoricalVariable(["a", "b", "c"]),
        ]
        problem = Problem(
            func=lambda g: np.asarray([float(g[0] + 10.0 * g[1] + 100.0 * g[2])]),
            dim=3,
            n_obj=1,
            direction=np.array([-1.0]),
            variables=variables,
        )

        def make_island() -> Optimizer:
            strategy = FixedStrategy(n=1)
            strategy.generator = FixedDrawer([0.5, 4.0, 1.0], spacing=[0.1, 1.0, 0.0])
            return Optimizer(
                strategy=strategy,
                initializer=FixedInitializer([[0.2, 3.0, 1.0], [0.7, 5.0, 2.0]]),
                termination=max_gen(2),
                problem=problem.derive(),
            )

    islands = [make_island(), make_island()]
    root = Islands(
        islands, topology=[[0, 1], [0, 0]], migration_interval=1, migration_size=1
    )
    runtime = _runtime_configured(root, problem, ScriptedEvaluator(), seed=9)
    try:
        runtime.run()
        assert (0, 1) in root.migration_events
        for island in islands:
            observation = island.observation
            population = observation.population.extract(
                np.arange(len(observation.population), dtype=np.intp)
            )
            stored = population.get_array("f")[:, 0]
            for row in range(len(population)):
                genome = genome_value(population.genomes, row)
                assert np.isclose(float(problem.func(genome)[0]), stored[row])
    finally:
        runtime.close()


def test_islands_refuse_same_function_with_different_space_kinds() -> None:
    def total(genome: Any) -> np.ndarray:
        return np.asarray([float(sum(genome))])

    permutation = Problem(
        func=total,
        dim=3,
        n_obj=1,
        direction=np.array([-1.0]),
        space=PermutationSpace(3),
    )
    sequence = Problem(
        func=total,
        dim=3,
        n_obj=1,
        direction=np.array([-1.0]),
        space=SequenceSpace((0, 1), 2, 2),
    )

    class SequenceCrossover(OrderCrossover):
        def apply(self, parents: Any, rng: Any = None) -> Any:
            del rng
            swapped = np.arange(len(parents)).reshape(-1, 2)[:, ::-1]
            return parents.take(swapped.reshape(-1))

    permutation_island = Optimizer(
        strategy=DirectStrategy(
            algorithm=GenomeGA(
                OrderCrossover(),
                SwapMutation(),
                SequentialSelection(),
                TruncationSelection(),
            ),
            n_offspring=2,
        ),
        initializer=GenomeInitializer(2, 2),
        termination=max_gen(1),
        problem=permutation.derive(),
    )
    sequence_island = Optimizer(
        strategy=DirectStrategy(
            algorithm=GenomeGA(
                SequenceCrossover(),
                SequenceMutation(alphabet=(0, 1), min_length=2, max_length=2),
                SequentialSelection(),
                TruncationSelection(),
            ),
            n_offspring=2,
        ),
        initializer=GenomeInitializer(2, 2),
        termination=max_gen(1),
        problem=sequence.derive(),
    )
    root = Islands(
        [permutation_island, sequence_island],
        topology=[[0, 1], [0, 0]],
        migration_interval=1,
    )
    with pytest.raises(ConfigurationError) as raised:
        _runtime_configured(root, permutation, ScriptedEvaluator(), seed=1)
    assert raised.value.diagnostics[0].code == "island_problem_mismatch"
    assert str(raised.value.diagnostics[0].path) == "islands[1]"


@pytest.mark.parametrize(
    ("target", "expected_path"),
    [
        ("strategy", "islands[1].strategy.extra"),
        ("algorithm", "islands[1].strategy.algorithm"),
        ("island", "islands[1].strategy.extra"),
    ],
)
def test_a_replacement_that_makes_migration_impossible_is_refused_at_commit_point(
    target: str, expected_path: str
) -> None:
    base = islands_sphere_problem()
    first = island_optimizer(base.derive(), [[0.0, 0.0], [1.0, 0.0]], generations=2)
    second = island_optimizer(base.derive(), [[2.0, 0.0], [3.0, 0.0]], generations=2)
    if target == "algorithm":
        require(second.strategy).algorithm = _Neutral()
    root = Islands(
        [first, second],
        topology=[[0, 1], [0, 0]],
        migration_interval=1,
        migration_size=1,
    )
    runtime = _runtime_configured(
        root, base, ScriptedEvaluator(), seed=1, on_rejection="stop"
    )
    try:
        if target != "island":
            assert runtime.step() is StepStatus.ADVANCED
        version = runtime.configuration_version
        published = runtime.optimization.published
        if target == "strategy":
            replacement = FixedStrategy(n=1)
            replacement.extra = NoInjectedRowsAlgorithm()
            position = runtime.tree.position_of(second.strategy)
        elif target == "algorithm":
            replacement = NoInjectedRowsAlgorithm()
            position = runtime.tree.position_of(require(second.strategy).algorithm)
        else:
            replacement = island_optimizer(
                base.derive(), [[4.0, 0.0], [5.0, 0.0]], generations=2
            )
            require(replacement.strategy).extra = NoInjectedRowsAlgorithm()
            position = runtime.tree.position_of(second)
        runtime.request(ReplaceComponent(position, replacement))
        with pytest.raises(
            ReplacementRejectedError,
            match=r"population\.accepts_injected_rows=False",
        ) as raised:
            runtime.step()
        assert str(raised.value.diagnostics[0].path) == expected_path
        assert runtime.configuration_version == version
        assert runtime.optimization.published is published
        assert runtime.optimization._observation is runtime.optimization.observation
        assert root.migration_events == []
    finally:
        runtime.close()
