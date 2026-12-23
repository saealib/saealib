"""Runs that hold other optimizations, or evaluations still being computed."""

from __future__ import annotations

import pytest
from _support.hypothesis_profiles import profile_settings
from _support.run_components import (
    InjectedError,
    Script,
    Source,
    scripted_optimizer,
    scripted_problem,
)
from _support.run_gates import GatedRun
from _support.run_machine import SCALES
from _support.run_model import reached
from _support.run_nesting import GENERATIONS, NestedRun
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    initialize,
    precondition,
    rule,
    run_state_machine_as_test,
)

from saealib import ConfigurationCommittedEvent, Islands, ReplaceComponent

PROBLEMS = st.sampled_from(("shared", "derived", "other"))


class NestedRunMachine(RuleBasedStateMachine):
    """The parent or a child fails while other children already published."""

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
        kind = (
            KeyboardInterrupt if interrupted and place != "evaluate" else InjectedError
        )
        if place == "evaluate" and self.run.splits_requests_of_copies:
            reached["excluded: a failed asynchronous evaluation of a copy"] += 1
            return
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
    profile = profile_settings()
    examples = profile.max_examples // 2
    run_state_machine_as_test(
        NestedRunMachine, settings=settings(profile, max_examples=examples)
    )


class HeldEvaluationMachine(RuleBasedStateMachine):
    """Interrupt, request and close while a worker thread still evaluates."""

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
    run_state_machine_as_test(HeldEvaluationMachine, settings=profile_settings())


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
        assert seen == [replacement]
        assert runtime.optimizer.islands[1].strategy.source is replacement
        x = runtime.optimizer.islands[1].observation.population.get_array("x")
        assert x[-2:, 0].tolist() == [0.3, 0.3]


def test_a_run_of_no_islands_finishes_without_evaluating() -> None:
    script = Script()
    with Islands([], problem=scripted_problem(script)).create_runtime(seed=1) as run:
        state = run.run()
        assert state.finish_reason is not None and state.fe == 0


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "the requests a failed step leaves use the evaluator's capacity, so the "
        "retry of a copy divides its rows differently from the failed attempt and adopts none"
    ),
)
def test_a_retried_copy_keeps_the_rows_an_asynchronous_evaluator_computed() -> None:
    run = NestedRun("solve", ("shared",), asynchronous=True)
    run.advance()
    calls, sizes = run.recorders[0].objective_calls, run.script.request_sizes
    finished = len(calls)
    run.fail("evaluate", None, None, InjectedError("third row"))
    del sizes[:]
    with pytest.raises(InjectedError):
        run.advance_once()
    if sizes != [1, 1, 1]:
        pytest.fail(f"the rows of the copy were not requested one by one: {sizes}")
    run.script.failures["evaluate"].clear()
    del sizes[:]
    run.advance_once()
    run.runtime.close()
    needed = 3 + 2 * GENERATIONS + 2
    repeated = len(calls) - finished - needed - 1
    if repeated and not (repeated == 2 and sizes[0] == 3):
        pytest.fail(f"{repeated} rows were repeated for another reason: {sizes}")
    assert repeated == 0
