"""Behavior tests for merged results, history registration, and command policies."""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _support.warnings import allows_skipped_evaluation

from saealib import (
    ConfigurationError,
    Islands,
    Optimizer,
    Problem,
    RandomInitializer,
    ReplaceComponent,
    ReplaceInPopulation,
    ReplacementRejectedError,
    SerialEvaluator,
    SetParameter,
    Transition,
    ValidationError,
    max_gen,
    minimize,
    save_preset,
)
from saealib.callback import ConfigurationCommittedEvent
from saealib.comparators import SingleObjectiveComparator
from saealib.component.position import Position
from saealib.execution import same_evaluated_problem
from saealib.execution.commit import _AppendUnevaluatedRows
from saealib.execution.driving import Proposal
from saealib.experiment._config import AlgorithmEntry, ExperimentConfig, TrialSpec
from saealib.population import DenseVectorBatch, Population
from saealib.strategies import OptimizationStrategy


def _sphere(x: np.ndarray) -> float:
    return float(np.sum(np.asarray(x, dtype=float) ** 2))


def _shifted_sphere(x: np.ndarray) -> float:
    return float(np.sum((np.asarray(x, dtype=float) - 1.0) ** 2))


def _make_problem(func: Any = _sphere, *, direction: int = -1) -> Problem:
    return Problem(
        func=func,
        dim=2,
        n_obj=1,
        direction=np.array([direction], dtype=float),
        lb=-5.0,
        ub=5.0,
    )


class _DirectStrategy(OptimizationStrategy):
    def __init__(self, n: int = 2) -> None:
        super().__init__()
        self.n = n

    def propose(
        self,
        population: Any,
        archive: Any,
        *,
        limit: Any,
        comparator: Any = None,
    ) -> Proposal:
        del archive, limit, comparator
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


def _make_island(problem: Problem, *, n_gen: int = 2) -> Optimizer:
    return Optimizer(
        problem,
        strategy=_DirectStrategy(),
        initializer=RandomInitializer(6, 6),
        termination=max_gen(n_gen),
    )


@allows_skipped_evaluation
def test_empty_merged_children_chain_the_first_skipped_failure(
    checked_runtime,
) -> None:
    failure = ValueError("bad row")

    def fail(x):
        raise failure

    problem = _make_problem(fail)
    root = Islands(
        [
            _make_island(problem.derive(), n_gen=1),
            _make_island(problem.derive(), n_gen=1),
        ],
        problem=problem,
        migration_interval=0,
    )
    with checked_runtime(
        root, seed=1, evaluator=SerialEvaluator(on_failure="skip")
    ) as runtime:
        runtime.run()
        with pytest.warns(RuntimeWarning, match="no true answer") as recorded:
            result = runtime.result()

    assert "the first skipped evaluation failed with ValueError: bad row" in str(
        recorded[0].message
    )
    assert result.x is None and result.f is None
    assert result.best() is None and result.feasible is False
    assert len(result.pareto_archive) == 0


def test_merged_result_uses_evaluating_child_problem_and_direction() -> None:
    holder_problem = Problem(
        func=lambda x: np.array([_sphere(x), _shifted_sphere(x)]),
        dim=2,
        n_obj=2,
        direction=np.array([1.0, 1.0]),
        lb=-5.0,
        ub=5.0,
    )
    child_problem = _make_problem(_sphere, direction=-1)
    root = Islands(
        [_make_island(child_problem.derive()), _make_island(child_problem.derive())],
        problem=holder_problem,
        migration_interval=0,
    )
    with root.create_runtime(seed=1) as runtime:
        runtime.run()
        merged = runtime.result()
        child_result = runtime.result(runtime.optimizer.islands[0])

    assert merged.problem is child_result.problem
    assert merged.problem.source is child_problem
    assert merged.problem.source.func is _sphere
    with pytest.raises(AttributeError):
        getattr(merged.problem, "func")
    assert np.array_equal(merged.problem.direction, np.array([-1.0]))
    assert np.array_equal(merged.ctx.direction, np.array([-1.0]))
    assert merged.ctx.n_obj == 1
    assert np.isclose(
        float(merged.f[0]), float(merged.ctx.archive.get_array("f").min())
    )
    assert np.isclose(_sphere(merged.x), float(merged.f[0]))
    assert merged.fe == 12


def test_result_enumeration_does_not_materialize_unused_template_or_history() -> None:
    class Container(Islands):
        def __init__(self, p: Problem, q: Problem) -> None:
            super().__init__(
                [_make_island(p.derive()), _make_island(p.derive())],
                problem=p,
                migration_interval=0,
            )
            self.unused = _make_island(q)

    problem = _make_problem()
    for unused_problem in (problem.derive(), _make_problem(_shifted_sphere)):
        with Container(problem, unused_problem).create_runtime(
            seed=1, history_channels={re.compile(".*"): ("summary",)}
        ) as runtime:
            runtime.run()
            before_positions = set(runtime._runtime._tables.optimizations)
            before = [str(entry.position) for entry in runtime.histories]
            result = runtime.result()
            after_positions = set(runtime._runtime._tables.optimizations)
            after = [str(entry.position) for entry in runtime.histories]

        assert result.fe == 12
        assert before_positions == after_positions
        assert "unused" not in before
        assert before == after


def test_materialized_unused_child_with_different_problem_allows_merge() -> None:
    class Container(Islands):
        def __init__(self, p: Problem, q: Problem) -> None:
            super().__init__(
                [_make_island(p.derive()), _make_island(p.derive())],
                problem=p,
                migration_interval=0,
            )
            self.unused = _make_island(q)

    problem = _make_problem()
    with Container(problem, _make_problem(_shifted_sphere)).create_runtime(
        seed=1
    ) as runtime:
        _ = runtime._runtime._tables.tree.root.unused.observation.step
        runtime.run()
        result = runtime.result()

    assert result.fe == 12


def test_replaced_island_does_not_inherit_original_object_or_duplicate_history() -> (
    None
):
    problem = _make_problem()
    original_island = _make_island(problem.derive())
    root = Islands(
        [original_island, _make_island(problem.derive())],
        problem=problem,
        migration_interval=0,
    )
    with root.create_runtime(
        seed=1,
        on_rejection="stop",
        history_channels={re.compile(".*"): ("summary",)},
    ) as runtime:
        _ = runtime.optimizer.islands[0].observation.step
        assert runtime.histories == ()
        runtime.request(
            ReplaceComponent("islands[0]", _make_island(problem.derive(), n_gen=2))
        )
        runtime.step()
        positions = [str(entry.position) for entry in runtime.histories]
        assert positions.count("islands[0]") == 1
        with pytest.raises(ConfigurationError, match="no longer placed") as raised:
            runtime.result(original_island)
        assert raised.value.code == "component_unbound"


def test_rejected_transition_on_unused_child_leaves_no_history() -> None:
    class Container(Islands):
        def __init__(self, p: Problem) -> None:
            super().__init__(
                [_make_island(p.derive())], problem=p, migration_interval=0
            )
            self.unused = _make_island(p.derive())

    class FailingTransition(Transition):
        def apply(self, tctx: Any) -> Any:
            del tctx
            raise ValidationError("no")

    problem = _make_problem()
    with Container(problem).create_runtime(
        seed=1,
        on_rejection="stop",
        history_channels={re.compile(".*"): ("summary",)},
    ) as runtime:
        runtime.step()
        before = [str(entry.position) for entry in runtime.histories]
        runtime.request(
            ReplaceComponent(
                "unused.strategy",
                _DirectStrategy(),
                transition=FailingTransition(),
            )
        )
        with pytest.raises(ReplacementRejectedError):
            runtime.step()
        after = [str(entry.position) for entry in runtime.histories]
        _ = runtime.optimizer.unused.observation.step
        after_read = [str(entry.position) for entry in runtime.histories]

    assert "unused" not in before
    assert after == before
    assert after_read == before


def test_ancestor_observation_tree_is_updated_before_commit_event() -> None:
    problem = _make_problem()
    root = Islands(
        [_make_island(problem.derive()), _make_island(problem.derive())],
        problem=problem,
        migration_interval=0,
    )
    with root.create_runtime(seed=1, on_rejection="stop") as runtime:
        runtime.step()
        position = Position.parse("islands[0].comparator")
        old_comparator = runtime.optimizer.observation.tree[position]
        replacement = SingleObjectiveComparator()
        seen: list[bool] = []

        def check(event: Any) -> None:
            seen.append(event.ctx.tree[position] is old_comparator)

        runtime.callbacks.register(ConfigurationCommittedEvent, check)
        runtime.request(ReplaceComponent(str(position), replacement))
        runtime.step()

        assert seen == [False]
        assert runtime.optimizer.observation.tree[position] is not old_comparator


@pytest.mark.parametrize("target", ["archive", "population"])
def test_empty_islands_refuses_injected_rows_for_both_records(target: str) -> None:
    problem = _make_problem()
    genomes = DenseVectorBatch(np.zeros((1, 2), dtype=float))
    with Islands([], problem=problem).create_runtime(seed=1) as runtime:
        with pytest.raises(ConfigurationError, match=r"<root>") as raised:
            runtime.request(_AppendUnevaluatedRows(genomes=genomes, target=target))
        assert raised.value.code == "optimization_takes_no_rows"
        assert target in str(raised.value)
        assert "receive()" in str(raised.value)


def test_replace_in_population_rejects_nan_evaluated_values_before_write() -> None:
    problem = _make_problem()
    seen_f: list[np.ndarray] = []

    class InjectNaNIslands(Islands):
        def _migrate_ready(self) -> None:
            source = self.islands[0].observation.population
            target = self.islands[1].observation.population
            target_id = int(target.get_array("id")[0])
            row = source.extract(np.array([0], dtype=np.intp))
            row.update_rows(np.array([0]), {"f": np.array([[np.nan]])})
            with pytest.raises(ValidationError, match="not NaN"):
                self.islands[1].request(ReplaceInPopulation(ids=[target_id], rows=row))
            seen_f.append(self.islands[1].observation.population.get_array("f").copy())

    root = InjectNaNIslands(
        [
            Optimizer(
                problem.derive(),
                initializer=RandomInitializer(6, 6),
                termination=max_gen(3),
            )
            for _ in range(2)
        ],
        problem=problem,
        migration_interval=1,
        migration_size=1,
    )
    with root.create_runtime(seed=1) as runtime:
        runtime.run()

    assert seen_f
    for arr in seen_f:
        assert not np.isnan(arr).any()


def test_same_evaluated_problem_requires_identical_callable_objects() -> None:
    class OffsetSphere:
        def __init__(self, offset: float) -> None:
            self.offset = offset

        def __call__(self, x: np.ndarray) -> float:
            return _sphere(x) + self.offset

        def __eq__(self, other: object) -> bool:
            return isinstance(other, OffsetSphere)

    left = _make_problem(OffsetSphere(0.0))
    right = _make_problem(OffsetSphere(100.0))
    assert not same_evaluated_problem(left, right)
    assert same_evaluated_problem(left, left.derive())


@pytest.mark.parametrize("mode", ["stop", "continue"])
def test_controller_request_uses_same_rejection_policy_as_returned_command(
    mode: str,
) -> None:
    problem = _make_problem()
    opt = _make_island(problem)

    class DirectController:
        def __init__(self, rt: Any) -> None:
            self._rt = rt

        def decide(self, state: Any) -> None:
            del state
            self._rt.request(SetParameter("comparator", "no_such_parameter", 0.5))

    with opt.create_runtime(seed=1, on_rejection=mode) as runtime:
        runtime.add_controller(DirectController(runtime))
        runtime.step()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if mode == "stop":
                with pytest.raises(ReplacementRejectedError):
                    runtime.step()
            else:
                runtime.step()
                assert len(caught) == 1


def test_controller_own_configuration_error_is_not_swallowed() -> None:
    problem = _make_problem()
    opt = _make_island(problem)

    class BrokenController:
        def decide(self, state: Any) -> None:
            del state
            raise ConfigurationError("controller bug", code="controller_bug")

    with opt.create_runtime(seed=1, on_rejection="continue") as runtime:
        runtime.add_controller(BrokenController())
        runtime.step()
        with pytest.raises(ConfigurationError, match="controller bug"):
            runtime.step()


@pytest.mark.parametrize("bad_first", [True, False])
@pytest.mark.parametrize("yield_good", [True, False])
def test_controller_drops_all_commands_when_mixed_with_rejected_command(
    bad_first: bool,
    yield_good: bool,
) -> None:
    problem = _make_problem()
    opt = _make_island(problem)

    class MixedController:
        def __init__(self, rt: Any) -> None:
            self._rt = rt

        def decide(self, state: Any) -> Any:
            del state
            good = SetParameter("comparator.constraint_rule", "eps_cv", 0.33)
            bad = SetParameter("comparator", "no_such_parameter", 0.5)
            if bad_first:
                self._rt.request(bad)
                if yield_good:
                    yield good
                else:
                    self._rt.request(good)
            else:
                if yield_good:
                    yield good
                else:
                    self._rt.request(good)
                self._rt.request(bad)

    with opt.create_runtime(seed=1, on_rejection="continue") as runtime:
        runtime.add_controller(MixedController(runtime))
        runtime.step()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            runtime.step()
        assert len(caught) == 1
        assert runtime.result().ctx.tree.root.comparator.constraint_rule.eps_cv == 0.0


def test_optimizer_form_preset_runs_and_refuses_overlaps(tmp_path: Path) -> None:
    problem = _make_problem()
    preset_path = tmp_path / "islands.yaml"
    root = Islands(
        [
            Optimizer(
                initializer=RandomInitializer(6, 6),
                termination=max_gen(2),
            )
            for _ in range(2)
        ]
    )
    save_preset(root, preset_path)

    result = minimize(problem, preset=preset_path, seed=1, verbose=False)
    assert isinstance(result.ctx.tree.root, Islands)
    assert result.fe > 0

    with pytest.raises(ValidationError, match="max_fe"):
        minimize(problem, preset=preset_path, max_fe=30, seed=1, verbose=False)

    problem_file = tmp_path / "problem_mod.py"
    problem_file.write_text(
        "import numpy as np\n"
        "from saealib import Problem\n"
        "problem = Problem(\n"
        "    func=lambda x: float(np.sum(np.asarray(x)**2)),\n"
        "    dim=2, n_obj=1, direction=np.array([-1.0]), lb=-5.0, ub=5.0,\n"
        ")\n"
    )
    loaded = Optimizer.from_problem_file(problem_file, preset=preset_path)
    assert isinstance(loaded, Islands)
    with loaded.create_runtime(seed=1) as runtime:
        runtime.run()
        assert runtime.result().fe == result.fe

    config = ExperimentConfig(
        problems=(problem_file,),
        algorithms=(AlgorithmEntry(name="isl", preset=preset_path),),
        seeds=(1,),
        output_dir=tmp_path / "out",
        termination={"max_gen": 2},
    )
    trial = TrialSpec(problem_file, config.algorithms[0], 1)
    with pytest.raises(ValidationError, match="termination"):
        config.build_optimizer(trial)
