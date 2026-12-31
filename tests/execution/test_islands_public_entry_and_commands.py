"""Tests for public Islands, ReplaceInPopulation, result merge, and presets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from saealib import (
    Islands,
    Optimizer,
    Problem,
    RandomInitializer,
    ReplaceInPopulation,
    load_preset,
    max_gen,
    save_preset,
)
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution.commit import _AppendUnevaluatedRows
from saealib.execution.driving import Proposal
from saealib.population import DenseVectorBatch, Population, PopulationAttribute
from saealib.registry import register
from saealib.strategies import OptimizationStrategy


def _sphere(x: Any) -> Any:
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 2:
        return np.sum(arr**2, axis=-1)
    return float(np.sum(arr**2))


def _shifted_sphere(x: Any) -> Any:
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 2:
        return np.sum((arr - 1.0) ** 2, axis=-1)
    return float(np.sum((arr - 1.0) ** 2))


def _make_problem(func: Any = _sphere, dim: int = 2) -> Problem:
    return Problem(
        func=func, dim=dim, n_obj=1, direction=np.array([-1]), lb=-5.0, ub=5.0
    )


def _make_island(problem: Problem, *, pop_size: int = 6, n_gen: int = 3) -> Optimizer:
    return Optimizer(
        problem,
        initializer=RandomInitializer(pop_size, pop_size),
        termination=max_gen(n_gen),
    )


def test_islands_runs_through_public_entry_points_and_merges_results() -> None:
    problem = _make_problem()
    island_a = _make_island(problem.derive(), n_gen=3)
    island_b = _make_island(problem.derive(), n_gen=3)
    root = Islands([island_a, island_b], problem=problem, topology="ring")

    with root.create_runtime(seed=1) as runtime:
        state = runtime.run()
        assert state.finish_reason == "children_finished"
        merged = runtime.result()
        res_a = runtime.result(runtime.optimizer.islands[0])
        res_b = runtime.result(runtime.optimizer.islands[1])

    assert merged.fe == res_a.fe + res_b.fe
    assert set(merged.ctx.archive.get_array("id")) == set(
        res_a.ctx.archive.get_array("id")
    ) | set(res_b.ctx.archive.get_array("id"))
    assert len(merged.ctx.archive) == len(set(merged.ctx.archive.get_array("id")))
    assert merged.f.item() == pytest.approx(min(res_a.f.item(), res_b.f.item()))
    assert merged.ctx.problem is res_a.ctx.problem
    assert merged.ctx.problem.source is problem
    assert merged.ctx.problem.source.func is problem.func


def test_strategyless_root_result_refuses_mismatched_child_evaluation_components() -> (
    None
):
    problem_a = _make_problem(func=_sphere)
    problem_b = _make_problem(func=_shifted_sphere)
    root = Islands(
        [_make_island(problem_a, n_gen=2), _make_island(problem_b, n_gen=2)],
        problem=problem_a,
        migration_interval=0,
    )

    with root.create_runtime(seed=1) as runtime:
        runtime.run()
        with pytest.raises(ValidationError, match=r"runtime\.result\(child\)"):
            runtime.result()


def test_nested_islands_result_merges_recursively() -> None:
    problem = _make_problem()
    inner_a_prob = problem.derive()
    inner_b_prob = problem.derive()
    inner_a = Islands(
        [_make_island(inner_a_prob.derive(), n_gen=2) for _ in range(2)],
        problem=inner_a_prob,
        migration_interval=0,
    )
    inner_b = Islands(
        [_make_island(inner_b_prob.derive(), n_gen=2) for _ in range(2)],
        problem=inner_b_prob,
        migration_interval=0,
    )
    root = Islands([inner_a, inner_b], problem=problem, migration_interval=0)

    with root.create_runtime(seed=1) as runtime:
        runtime.run()
        merged = runtime.result()
        leaves = [
            runtime.result(island)
            for group in runtime.optimizer.islands
            for island in group.islands
        ]

    assert merged.fe == sum(leaf.fe for leaf in leaves)
    assert len(merged.ctx.archive) == sum(len(leaf.ctx.archive) for leaf in leaves)
    assert merged.f.item() == pytest.approx(min(leaf.f.item() for leaf in leaves))


def test_fully_connected_migration_keeps_every_sources_migrants() -> None:
    problem = _make_problem()
    islands = [_make_island(problem.derive(), pop_size=6, n_gen=2) for _ in range(3)]
    # Only edges (0, 2) and (1, 2) fire in the same _migrate_ready() call.
    root = Islands(
        islands,
        problem=problem,
        adjacency=[
            [False, False, True],
            [False, False, True],
            [False, False, False],
        ],
        migration_interval=1,
        migration_size=2,
    )
    with root.create_runtime(seed=1) as runtime:
        runtime.step()  # step 0: initialize all 3 islands
        runtime.step()  # step 1: both (0, 2) and (1, 2) write into island 2
        best_0_f = sorted(
            runtime.optimizer.islands[0].observation.population.get_array("f").ravel()
        )[:2]
        best_1_f = sorted(
            runtime.optimizer.islands[1].observation.population.get_array("f").ravel()
        )[:2]
        pop_2_f = (
            runtime.optimizer.islands[2]
            .observation.population.get_array("f")
            .ravel()
            .tolist()
        )

    for value in {float(item) for item in (*best_0_f, *best_1_f)}:
        assert any(np.isclose(value, entry) for entry in pop_2_f), (
            f"migrant f={value} missing from island 2: {pop_2_f}"
        )


def test_migration_runs_inside_solve_through_replace_in_population() -> None:
    problem = _make_problem()
    captured: list[Any] = []
    observed_migrations: list[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] = []

    class ObservingIslands(Islands):
        def _migrate_ready(self) -> None:
            before_count = len(self.migration_events)
            snapshots = [
                (
                    island.observation.population.get_array("id").copy(),
                    island.observation.population.get_array("f").copy(),
                )
                for island in self.islands
            ]
            super()._migrate_ready()
            for source_idx, target_idx in self.migration_events[before_count:]:
                target_ids_before = snapshots[target_idx][0]
                target_obs = self.islands[target_idx].observation.population
                observed_migrations.append(
                    (
                        snapshots[source_idx][0].copy(),
                        target_ids_before,
                        target_obs.get_array("id").copy(),
                        target_obs.resolve(target_obs.get_array("id")),
                    )
                )

    class SolverStrategy(OptimizationStrategy):
        def __init__(self, inner: Islands) -> None:
            super().__init__()
            self.inner = inner

        def propose(
            self,
            population: Any,
            archive: Any,
            *,
            limit: Any,
            comparator: Any = None,
        ) -> Proposal:
            if self.progress.step == 1:
                result = self.solve(self.inner, key="inner")
                captured.append(result)
            return Proposal(candidates=population.empty_like())

        def apply_results(
            self,
            results: Any,
            population: Any,
            archive: Any,
            *,
            comparator: Any = None,
        ) -> Population:
            del results, archive, comparator
            return population

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

    inner_problem = problem.derive()
    inner = ObservingIslands(
        [_make_island(inner_problem.derive(), n_gen=3) for _ in range(3)],
        problem=inner_problem,
        topology="ring",
        migration_interval=1,
        migration_size=2,
    )
    outer = Optimizer(
        problem,
        strategy=SolverStrategy(inner),
        initializer=RandomInitializer(6, 6),
        termination=max_gen(2),
    )
    with outer.create_runtime(seed=1) as runtime:
        runtime.run()

    assert len(captured) == 1
    assert captured[0].finish_reason == "children_finished"
    assert observed_migrations
    for source_ids, ids_before, ids_after, resolved in observed_migrations:
        assert len(ids_before) == len(ids_after)
        assert set(resolved.tolist()) <= set(ids_after.tolist())
        assert set(source_ids.tolist()) & set(ids_after.tolist()) or set(
            source_ids.tolist()
        ) & set(resolved.tolist())


def test_migration_is_undone_when_issuing_step_fails() -> None:
    problem = _make_problem()
    root = Islands(
        [_make_island(problem.derive(), n_gen=4) for _ in range(3)],
        problem=problem,
        topology="ring",
        migration_interval=1,
        migration_size=2,
    )
    orig_migrate = Islands._migrate_ready
    triggered = {"done": False}

    def failing_migrate(self: Islands) -> None:
        orig_migrate(self)
        if not triggered["done"] and len(self.migration_events) >= 1:
            triggered["done"] = True
            raise RuntimeError("fail after migration")

    Islands._migrate_ready = failing_migrate  # type: ignore[method-assign]
    try:
        with root.create_runtime(seed=1) as runtime:
            runtime.step()
            before = [
                runtime.optimizer.islands[i]
                .observation.population.get_array("f")
                .copy()
                for i in range(3)
            ]
            with pytest.raises(RuntimeError, match="fail after migration"):
                runtime.step()
            after = [
                runtime.optimizer.islands[i]
                .observation.population.get_array("f")
                .copy()
                for i in range(3)
            ]
    finally:
        Islands._migrate_ready = orig_migrate  # type: ignore[method-assign]

    for old_f, new_f in zip(before, after, strict=True):
        assert np.array_equal(old_f, new_f)


@pytest.mark.parametrize("target", ["archive", "population"])
def test_row_requests_on_root_islands_own_record_point_to_receive(target: str) -> None:
    problem = _make_problem()
    root = Islands(
        [_make_island(problem.derive(), n_gen=2) for _ in range(2)],
        problem=problem,
    )
    genomes = DenseVectorBatch(np.zeros((1, 2), dtype=float))
    with root.create_runtime(seed=1) as runtime:
        with pytest.raises(ConfigurationError, match=r"receive\(\)") as raised:
            runtime.request(_AppendUnevaluatedRows(genomes=genomes, target=target))
        assert raised.value.code == "optimization_takes_no_rows"


@pytest.mark.parametrize("target", ["archive", "population"])
def test_receive_on_nested_islands_own_record_points_to_receive(target: str) -> None:
    problem = _make_problem()

    class OuterIslands(OptimizationStrategy):
        def __init__(self, inner: Islands) -> None:
            super().__init__()
            self.inner = inner

        def propose(
            self,
            population: Any,
            archive: Any,
            *,
            limit: Any,
            comparator: Any = None,
        ) -> Proposal:
            self.inner.receive(np.zeros((1, 2), dtype=float), target=target)
            return Proposal(candidates=population.empty_like())

        def apply_results(
            self,
            results: Any,
            population: Any,
            archive: Any,
            *,
            comparator: Any = None,
        ) -> Population:
            del results, archive, comparator
            return population

    inner_problem = problem.derive()
    inner = Islands(
        [_make_island(inner_problem.derive(), n_gen=2) for _ in range(2)],
        problem=inner_problem,
    )
    outer = Optimizer(
        problem,
        strategy=OuterIslands(inner),
        initializer=RandomInitializer(6, 6),
        termination=max_gen(2),
    )
    with outer.create_runtime(seed=1) as runtime:
        runtime.step()
        with pytest.raises(ConfigurationError, match=r"receive\(\)") as raised:
            runtime.step()
        assert raised.value.code == "optimization_takes_no_rows"


def test_islands_preset_round_trips_and_rejects_mixed_top_level_keys(
    tmp_path: Path,
) -> None:
    problem = _make_problem()
    islands = [
        Optimizer(
            initializer=RandomInitializer(6, 6),
            termination=max_gen(3),
        )
        for _ in range(2)
    ]
    root = Islands(
        islands,
        problem=problem,
        topology="fully_connected",
        migration_interval=2,
        migration_size=1,
    )
    path = tmp_path / "islands.yaml"
    save_preset(root, path)
    loaded = load_preset(path)
    assert set(loaded) == {"optimizer"}
    rebuilt = loaded["optimizer"]
    assert isinstance(rebuilt, Islands)
    assert len(rebuilt.islands) == 2
    assert rebuilt.topology == "fully_connected"
    assert rebuilt.migration_interval == 2
    assert rebuilt.migration_size == 1

    bad_preset = {
        "schema_version": 2,
        "optimizer": {"type": "Islands", "params": {}},
        "termination": {"type": "max_gen", "params": {"max_gen": 5}},
    }
    with pytest.raises(ValidationError, match="optimizer"):
        load_preset(bad_preset)


def test_save_preset_refuses_unwritable_root_optimizer(tmp_path: Path) -> None:
    @register()
    class _UnwritableRoot(Optimizer):
        def __init__(self, callback: Any) -> None:
            super().__init__(strategy=None, initializer=None, termination=None)
            self.callback = callback

    root = _UnwritableRoot(lambda x: x)
    with pytest.raises(ValidationError, match="_UnwritableRoot"):
        save_preset(root, tmp_path / "bad.yaml")


def test_replace_in_population_is_undone_when_target_is_not_stepped() -> None:
    problem = _make_problem()

    seen_holder: list[np.ndarray] = []

    class ReplacingStrategy(OptimizationStrategy):
        def __init__(self, target: Optimizer, source: Optimizer) -> None:
            super().__init__()
            self.target = target
            self.source = source

        def propose(
            self,
            population: Any,
            archive: Any,
            *,
            limit: Any,
            comparator: Any = None,
        ) -> Proposal:
            if self.progress.step == 1:
                self.target.step_once()
                self.source.step_once()
                return Proposal(candidates=population.empty_like())
            # Do NOT call self.target.step_once() in step 2.
            target_pop = self.target.observation.population
            source_pop = self.source.observation.population
            target_id = int(target_pop.get_array("id")[0])
            replacement = source_pop.extract(np.array([0], dtype=np.intp))
            self.target.request(ReplaceInPopulation(ids=[target_id], rows=replacement))
            seen_holder.append(self.target.observation.population.get_array("f").copy())
            raise RuntimeError("boom after replacing unstepped child")

        def apply_results(
            self,
            results: Any,
            population: Any,
            archive: Any,
            *,
            comparator: Any = None,
        ) -> Population:
            del results, archive, comparator
            return population

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

    target = _make_island(problem.derive(), n_gen=3)
    source = _make_island(problem.derive(), n_gen=3)
    strategy = ReplacingStrategy(target, source)
    outer = Optimizer(
        problem,
        strategy=strategy,
        initializer=RandomInitializer(6, 6),
        termination=max_gen(3),
    )
    with outer.create_runtime(seed=1) as runtime:
        runtime.step()  # step 0 initializes outer
        runtime.step()  # step 1 initializes target and source
        before_f = runtime.optimizer.strategy.target.observation.population.get_array(
            "f"
        ).copy()
        source_row_f = float(
            runtime.optimizer.strategy.source.observation.population.get_array("f")[
                0, 0
            ]
        )
        with pytest.raises(RuntimeError, match="boom after replacing unstepped child"):
            runtime.step()
        after_f = runtime.optimizer.strategy.target.observation.population.get_array(
            "f"
        ).copy()

    assert len(seen_holder) == 1
    assert float(seen_holder[0][0, 0]) == pytest.approx(source_row_f)
    assert np.array_equal(before_f, after_f)


def test_replace_in_population_validates_ids_and_rows() -> None:
    problem = _make_problem()
    root = Optimizer(
        problem, initializer=RandomInitializer(4, 4), termination=max_gen(1)
    )
    with root.create_runtime(seed=1) as runtime:
        state = runtime.run()
        pop = state.population
        pop_ids = pop.get_array("id")
        with pytest.raises(ValidationError, match="Population"):
            ReplaceInPopulation(ids=[int(pop_ids[0])], rows={"f": np.zeros((1, 1))})
        empty_cmd = ReplaceInPopulation(
            ids=[], rows=pop.extract(np.empty(0, dtype=np.intp))
        )
        assert len(empty_cmd.ids) == 0
        assert empty_cmd.ids.dtype == np.int64
        with pytest.raises(ValidationError, match="duplicate"):
            ReplaceInPopulation(
                ids=[int(pop_ids[0]), int(pop_ids[0])], rows=pop.extract([0, 1])
            )
        with pytest.raises(ValidationError, match="one-dimensional"):
            ReplaceInPopulation(ids=[[int(pop_ids[0])]], rows=pop.extract([0]))
        with pytest.raises(ValidationError, match="1 id"):
            ReplaceInPopulation(ids=[int(pop_ids[0])], rows=pop.extract([0, 1]))


def test_replace_in_population_refuses_rows_missing_evaluated_columns() -> None:
    problem = _make_problem()

    class PartialRowStrategy(OptimizationStrategy):
        def __init__(self, target: Optimizer) -> None:
            super().__init__()
            self.target = target

        def propose(
            self,
            population: Any,
            archive: Any,
            *,
            limit: Any,
            comparator: Any = None,
        ) -> Proposal:
            if self.progress.step == 1:
                self.target.step_once()
                return Proposal(candidates=population.empty_like())
            target_pop = self.target.observation.population
            target_id = int(target_pop.get_array("id")[0])
            incomplete = Population(
                [
                    PopulationAttribute("id", np.int64, (), default=-1),
                    PopulationAttribute("x", np.float64, (2,)),
                ],
                1,
            )
            incomplete._extend_internal(
                {
                    "id": np.asarray([999], dtype=np.int64),
                    "x": np.zeros((1, 2), dtype=np.float64),
                },
                preserve_ids=True,
            )
            self.target.request(ReplaceInPopulation(ids=[target_id], rows=incomplete))
            return Proposal(candidates=population.empty_like())

        def apply_results(
            self,
            results: Any,
            population: Any,
            archive: Any,
            *,
            comparator: Any = None,
        ) -> Population:
            del results, archive, comparator
            return population

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

    target = _make_island(problem.derive(), n_gen=3)
    outer = Optimizer(
        problem,
        strategy=PartialRowStrategy(target),
        initializer=RandomInitializer(6, 6),
        termination=max_gen(3),
    )
    with outer.create_runtime(seed=1) as runtime:
        runtime.step()  # step 0 initializes outer
        runtime.step()  # step 1 initializes target
        before_f = runtime.optimizer.strategy.target.observation.population.get_array(
            "f"
        ).copy()
        with pytest.raises(ValidationError, match="missing required evaluated column"):
            runtime.step()
        after_f = runtime.optimizer.strategy.target.observation.population.get_array(
            "f"
        ).copy()

    assert np.array_equal(before_f, after_f)


def test_preset_file_is_read_once_per_entry_point(tmp_path: Path) -> None:
    from unittest.mock import patch

    from saealib import minimize
    from saealib.experiment._config import AlgorithmEntry, ExperimentConfig, TrialSpec

    preset_path = (tmp_path / "preset.yaml").resolve()
    preset_path.write_text(
        "schema_version: 2\ntermination: {type: max_gen, params: {value: 2}}\n",
        encoding="utf-8",
    )
    problem_path = (tmp_path / "problem.py").resolve()
    problem_path.write_text(
        "import numpy as np\n"
        "from saealib import Problem\n"
        "problem = Problem(\n"
        "    func=lambda x: float((x**2).sum()),\n"
        "    dim=2,\n"
        "    n_obj=1,\n"
        "    direction=np.array([-1.0]),\n"
        "    lb=-5.0,\n"
        "    ub=5.0,\n"
        ")\n",
        encoding="utf-8",
    )
    entry = AlgorithmEntry("sample", preset_path)
    config = ExperimentConfig(
        [problem_path],
        [entry],
        [1],
        tmp_path / "out",
        termination={"max_gen": 5},
    )
    orig_read_text = Path.read_text
    calls = (
        lambda: Optimizer.from_problem_file(problem_path, preset=preset_path),
        lambda: minimize(_make_problem(), preset=preset_path, seed=1, verbose=False),
        lambda: config.build_optimizer(TrialSpec(problem_path, entry, 1)),
    )
    for call in calls:
        reads: list[Path] = []

        def counted(self: Path, *args: Any, **kwargs: Any) -> str:
            if self == preset_path:
                reads.append(self)
            return orig_read_text(self, *args, **kwargs)

        with patch.object(Path, "read_text", counted):
            call()
        assert len(reads) == 1
