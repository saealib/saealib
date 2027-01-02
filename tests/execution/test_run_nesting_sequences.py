"""Runs that hold other optimizations, or evaluations still being computed."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
from _support.run_components import (
    AppendingStrategy,
    InjectedError,
    Script,
    Source,
    scripted_optimizer,
    scripted_problem,
)
from _support.run_copies import run_copy
from _support.run_gates import GatedRun
from _support.run_machine import SCALES, run_machine
from _support.run_nesting import GENERATIONS, InnerRunStrategy, NestedRun
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    initialize,
    precondition,
    rule,
)

from saealib import (
    ConfigurationCommittedEvent,
    InequalityConstraint,
    Islands,
    Optimizer,
    Problem,
    ReplaceComponent,
    ValidationError,
    max_gen,
)
from saealib.algorithm.base import Algorithm
from saealib.evaluation_planner import EvaluationPlan
from saealib.evaluator import (
    Async,
    Serial,
)
from saealib.execution.step_status import StepStatus
from saealib.initializer import Random
from saealib.strategy import Direct

PROBLEMS = st.sampled_from(("shared", "derived", "other"))


class NestedRunMachine(RuleBasedStateMachine):
    """The parent or a child fails while other children already published.

    Paste the printed steps of a failure into a test of this module to replay them.
    """

    run: NestedRun

    @initialize(
        shape=st.sampled_from(("islands", "nested islands", "solve", "branch")),
        problems=st.tuples(PROBLEMS, PROBLEMS, PROBLEMS),
        same_problem=st.booleans(),
        catching=st.booleans(),
        asynchronous=st.booleans(),
        steps=st.integers(0, 1),
    )
    def create(self, shape, problems, same_problem, catching, asynchronous, steps):
        self.run = NestedRun(
            shape,
            ("shared",) * 3 if same_problem else problems,
            migrating=same_problem,
            catching=catching,
            asynchronous=asynchronous,
        )
        for _ in range(steps):
            self.run.advance()

    @rule()
    def advance(self) -> None:
        if not self.run.closed:
            self.run.advance()

    @precondition(lambda self: not self.run.closed)
    @rule(
        place=st.sampled_from(("parent", "parent", "propose", "apply", "evaluate")),
        passed=st.sampled_from((0, 0, 1, 2, 3)),
        times=st.integers(1, 2),
        interrupted=st.booleans(),
    )
    def fail(self, place: str, passed: int, times: int, interrupted: bool) -> None:
        kind = KeyboardInterrupt if interrupted else InjectedError
        if place == "parent":
            passed = min(passed, 1)
        for _ in range(times):
            if self.run.done:
                return
            self.run.fail(place, *[None] * passed, kind(place))
            self.run.advance()

    @precondition(lambda self: self.run.rounds >= 2)
    @rule()
    def close(self) -> None:
        self.run.close()

    def teardown(self) -> None:
        if hasattr(self, "run") and self.run.sound:
            self.run.finish()


@pytest.mark.stateful
def test_a_failed_parent_step_takes_back_what_its_children_published() -> None:
    run_machine(NestedRunMachine, share=2)


def test_a_retried_run_compares_population_rows_by_identity_not_arrival_order() -> None:
    """Replay receipt-order row swapping between a retried run and a clean one."""
    run = NestedRun(
        "islands",
        ("shared", "other", "other"),
        migrating=False,
        catching=False,
        asynchronous=True,
    )
    for _ in range(2):
        run.fail("evaluate", None, None, None, InjectedError("evaluate"))
        run.advance()
    run.advance()
    run.fail("evaluate", None, None, KeyboardInterrupt("evaluate"))
    run.advance()
    run.fail("propose", KeyboardInterrupt("propose"))
    run.advance()
    run.fail("parent", InjectedError("parent"))
    run.advance()
    run.advance()
    run.fail("apply", None, KeyboardInterrupt("apply"))
    run.advance()
    if not run.done:
        run.advance()
    retried = run.snapshot()
    clean = NestedRun(
        "islands",
        ("shared", "other", "other"),
        migrating=False,
        catching=False,
        asynchronous=True,
    )
    for _ in range(run.rounds + 1):
        clean.advance_once()
    clean_snapshot = clean.snapshot()
    clean.runtime.close()
    assert retried[1][4][:2] == [4, 3]
    assert clean_snapshot[1][4][:2] == [3, 4]
    assert sorted(retried[1][4]) == sorted(clean_snapshot[1][4])
    run.finish()


def test_nested_island_migration_preserves_every_received_evaluation_row(
    checked_runtime,
) -> None:
    class FixedRows(Algorithm):
        def __init__(self, rows: list[list[float]]) -> None:
            self.rows = np.asarray(rows, dtype=float)

        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            candidates = population.empty_like(capacity=len(self.rows))
            candidates.extend({"x": self.rows})
            return candidates

        def tell(self, population, offspring, feedback, *, comparator):
            del population, feedback, comparator
            return offspring

    def objective(x: np.ndarray) -> float:
        return float(x[0] + 2.0 * x[1])

    base = Problem(
        objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
        constraints=[InequalityConstraint(lambda x: float(x[1]) - 0.25)],
    )
    wide = base.derive(lb=[-2.0, -2.0], ub=[2.0, 2.0])
    narrow = wide.derive(lb=[0.0, 0.0], ub=[0.5, 0.5])

    def child(problem: Problem, rows: list[list[float]]) -> Optimizer:
        return Optimizer(
            problem,
            strategy=Direct(n_offspring=2, algorithm=FixedRows(rows)),
            initializer=Random(2, 2),
            termination=max_gen(1),
        )

    inner = Islands(
        [
            child(wide, [[0.2, 0.1], [1.5, 0.2]]),
            child(narrow, [[0.3, 0.2], [0.4, 0.1]]),
        ],
        topology=[[0, 1], [1, 0]],
        migration_interval=1,
        migration_size=2,
    )
    root = Islands([inner], migration_interval=0, problem=wide)
    with checked_runtime(root, seed=31) as runtime:
        runtime.run()
        islands = runtime.optimizer.islands[0].islands
        assert {(0, 1), (1, 0)} <= set(runtime.optimizer.islands[0].migration_events)
        received = 0
        for source_index, target_index in ((0, 1), (1, 0)):
            source = islands[source_index].observation.archive
            target = islands[target_index].observation.archive
            source_ids = np.asarray(source.get_array("id"), dtype=np.int64)[
                : len(source)
            ]
            target_ids = np.asarray(target.get_array("id"), dtype=np.int64)[
                : len(target)
            ]
            resolved_rows = []
            for source_id in source_ids:
                try:
                    resolved_rows.append(int(target.resolve([int(source_id)])[0]))
                except ValidationError:
                    resolved_rows.append(-1)
            resolved = np.asarray(resolved_rows, dtype=np.int64)
            target_problem = islands[target_index].problem
            assert np.count_nonzero(resolved >= 0) == 4, (source_index, target_index)
            for source_row, target_id in enumerate(resolved):
                if target_id < 0:
                    continue
                target_rows = np.flatnonzero(target_ids == target_id)
                assert len(target_rows) == 1
                target_row = int(target_rows[0])
                for column in (
                    "x",
                    "f",
                    "g",
                    "cv",
                    "objective_source",
                    "_constraint_source",
                ):
                    np.testing.assert_array_equal(
                        source.get_array(column)[source_row],
                        target.get_array(column)[target_row],
                    )
                x = np.asarray(target.get_array("x")[target_row], dtype=float)
                expected_in_bounds = bool(
                    np.all(x >= target_problem.lb) and np.all(x <= target_problem.ub)
                )
                assert (
                    bool(target.get_array("in_bounds")[target_row])
                    is expected_in_bounds
                )
                received += 1
        assert received > 0
        wide_ids = np.asarray(islands[0].observation.archive.get_array("id"))[
            : len(islands[0].observation.archive)
        ]
        wide_x = np.asarray(islands[0].observation.archive.get_array("x"))[
            : len(islands[0].observation.archive)
        ]
        outside = wide_ids[np.any(wide_x > np.array([0.5, 0.5]), axis=1)]
        assert len(outside)
        received_outside = []
        for source_id in outside:
            try:
                received_outside.append(
                    int(islands[1].observation.archive.resolve([int(source_id)])[0])
                )
            except ValidationError:
                received_outside.append(-1)
        assert np.any(np.asarray(received_outside) >= 0)


class HeldEvaluationMachine(RuleBasedStateMachine):
    """Interrupt, request and close while a worker thread still evaluates.

    Paste the printed steps of a failure into a test of this module to replay them.
    """

    run: GatedRun

    @initialize(steps=st.integers(0, 2), held=st.booleans())
    def create(self, steps: int, held: bool) -> None:
        self.run = GatedRun()
        for _ in range(steps):
            self.run.release()
        if held:
            self.run.hold()

    @precondition(lambda self: not self.run.closed)
    @rule()
    def hold(self) -> None:
        self.run.hold()

    @precondition(lambda self: not self.run.closed)
    @rule()
    def release(self) -> None:
        self.run.release()

    @precondition(lambda self: not (self.run.closed or self.run.finished))
    @rule(scale=SCALES)
    def request(self, scale: float) -> None:
        self.run.request(scale)

    @precondition(lambda self: not self.run.closed and self.run.waiting)
    @rule(times=st.integers(1, 2))
    def interrupt(self, times: int) -> None:
        self.run.interrupt(times)

    @rule(
        interrupted=st.sampled_from(
            ((), ("cancel",), ("detach",), ("cancel", "detach"), ("cancel", "cancel"))
        )
    )
    def close(self, interrupted: tuple[str, ...]) -> None:
        if self.run.closed:
            self.run.runtime.close()
        else:
            self.run.close(*interrupted)

    def teardown(self) -> None:
        if hasattr(self, "run") and not self.run.closed:
            self.run.close()


@pytest.mark.stateful
def test_a_held_evaluation_is_delivered_once_or_left_without_a_thread() -> None:
    run_machine(HeldEvaluationMachine)


def test_a_commit_handler_sees_the_replaced_part_of_an_island() -> None:
    script = Script()
    islands = Islands(
        [scripted_optimizer(script, None) for _ in range(2)],
        migration_interval=0,
        problem=scripted_problem(script),
    )
    position, replacement, seen = "islands[1].strategy.source", Source(0.3), []
    with islands.create_runtime(seed=1) as runtime:

        def look(event) -> None:
            tree = runtime.optimizer.observation.tree
            seen.append(next(tree[place] for place in tree if str(place) == position))
            assert [str(change.position) for change in event.changes] == [position]

        runtime.callbacks.register(ConfigurationCommittedEvent, look)
        runtime.step()
        runtime.request(ReplaceComponent(position, replacement))
        runtime.step()
        replacement = run_copy(runtime, replacement)
        assert seen == [replacement]
        assert runtime.optimizer.islands[1].strategy.source is replacement
        x = runtime.optimizer.islands[1].observation.population.get_array("x")
        assert x[-2:, 0].tolist() == [0.3, 0.3]


@pytest.mark.parametrize("shape", ("solve", "branch"))
@pytest.mark.parametrize("failures", (1, 2))
def test_a_retried_copy_keeps_the_rows_an_asynchronous_evaluator_computed(
    shape: str, failures: int
) -> None:
    run = NestedRun(shape, ("shared",), asynchronous=True)
    run.advance()
    calls = run.recorders[0].objective_calls
    finished = len(calls)
    for _ in range(failures):
        run.fail("evaluate", None, InjectedError("second row"))
        with pytest.raises(InjectedError):
            run.advance_once()
        run.script.failures["evaluate"].clear()
    run.advance_once()
    needed = 3 + 2 * GENERATIONS + 2
    assert len(calls) - finished == needed + failures
    assert run.runtime.optimizer.observation.fe == len(calls)
    run.runtime.close()


@pytest.mark.parametrize("shape", ("solve", "branch"))
def test_closing_an_interrupted_run_forgets_the_split_of_its_copies(shape: str) -> None:
    run = NestedRun(shape, ("shared",), asynchronous=True)
    run.advance()
    run.fail("apply", KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        while True:
            run.advance_once()
    assert run.runtime._runtime._copy_chunks
    run.runtime.close()
    assert not run.runtime._runtime._copy_chunks


class RepeatingStrategy(AppendingStrategy):
    """Evaluate every proposed row three times."""

    def propose(self, population, archive, *, limit, comparator=None):
        proposal = super().propose(
            population, archive, limit=limit, comparator=comparator
        )
        ids = proposal.candidates.get_array("id")
        return replace(proposal, plan=EvaluationPlan.of(ids, replicates=3))


@pytest.mark.parametrize("failed_call", (4, 5, 9, 11, 12))
def test_a_retried_copy_computes_no_finished_replicate_again(failed_call: int) -> None:
    def run(failing: int | None) -> tuple[Counter, int, int, list]:
        script, computed, calls = Script(), Counter(), [0]

        def objective(x) -> float:
            calls[0] += 1
            if calls[0] == failing:
                raise InjectedError("one replicate")
            computed[tuple(x)] += 1
            return float(x[0] ** 2 + x[1] ** 2)

        problem = Problem(
            objective,
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-2.0] * 2,
            ub=[2.0] * 2,
        )
        template = scripted_optimizer(
            script, None, generations=1, strategy=RepeatingStrategy(script)
        )
        strategy = InnerRunStrategy(script, template, solving=True, catching=False)
        optimizer = scripted_optimizer(
            script, problem, generations=1, strategy=strategy
        )
        evaluator = Async(Serial(), max_workers=1)
        with optimizer.create_runtime(seed=1, evaluator=evaluator) as runtime:
            failures = 0
            while True:
                try:
                    if runtime.step() is StepStatus.FINISHED:
                        break
                except InjectedError:
                    failures += 1
            assert failures == (failing is not None)
            state = runtime.optimizer.observation
            rows = state.archive.get_array("x").tolist()
        evaluator.close()
        return computed, calls[0], state.fe, rows

    computed, calls, fe, rows = run(None)
    assert calls == fe == 3 + (3 + 2 * 3) + 2
    assert run(failed_call) == (computed, calls + 1, fe + 1, rows)
