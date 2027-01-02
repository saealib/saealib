"""Failures inside a run at any step, followed by a retry."""

from __future__ import annotations

from typing import Any

import pytest
from _support.run_checks import CheckedRun
from _support.run_components import (
    AppendingStrategy,
    InjectedError,
    MissingValueError,
    Part,
    Script,
    scripted_optimizer,
    scripted_problem,
)
from _support.run_machine import SCALES, RunMachine, run_machine
from _support.run_model import Change, Rule
from hypothesis import strategies as st
from hypothesis.stateful import (
    initialize,
    precondition,
    rule,
)

from saealib import ConfigurationError, PostEvaluationRequestEvent
from saealib.exceptions import ReplacementRejectedError, TrialRollbackError


class RunFailureMachine(RunMachine):
    """Components, evaluations and handlers fail once or twice, then recover.

    Paste the printed steps of a failure into a test of this module to replay them;
    they need ``import _support.run_components``.
    """

    @initialize(
        steps=st.integers(0, 2),
        direction=st.sampled_from((-1.0, 1.0)),
        on_failure=st.sampled_from(("raise", "raise", "skip")),
        guesses=st.sampled_from((0, 1, 1)),
        budget=st.sampled_from((None, None, 9)),
        controlled=st.booleans(),
        on_rejection=st.sampled_from(("stop", "continue")),
        refusing=st.booleans(),
        live=st.sampled_from((True, True, False)),
    )
    def create(
        self,
        steps,
        direction,
        on_failure,
        guesses,
        budget,
        controlled,
        on_rejection,
        refusing,
        live,
    ):
        if refusing:
            steps, budget, controlled = max(steps, 1), None, False
        self.model = CheckedRun(
            direction=direction,
            on_failure=on_failure,
            guesses=guesses,
            budget=budget,
            on_rejection=on_rejection,
            live=live,
        )
        if controlled:
            rule = Rule("controller", yields=[Change("set", 0.4)])
            self.model.add_controller(rule)
        for _ in range(steps):
            self.model.advance()
        if refusing:
            self.refuse_while_a_replacement_waits(scale=0.3, controlled=True)

    def _idle(self, place: str) -> bool:
        model = self.model
        return self._open() and not (model.failures[place] or model.follow_ups[place])

    @rule(
        place=st.sampled_from(("propose", "apply", "generation", "commit", "end")),
        times=st.integers(1, 2),
        kind=st.sampled_from((InjectedError, InjectedError, KeyboardInterrupt)),
        requesting=st.booleans(),
        scale=SCALES,
    )
    def fail(self, place, times, kind, requesting, scale) -> None:
        if self._idle(place):
            if requesting and place != "commit":
                self.model.request_inside(place, Change("set", scale))
            self.model.fail(place, *(kind(f"{place} {n}") for n in range(times)))
            self.model.advance()

    @rule(
        row=st.integers(0, 2),
        times=st.integers(1, 2),
        kind=st.sampled_from((InjectedError, MissingValueError, KeyboardInterrupt)),
    )
    def fail_an_evaluation(self, row, times, kind) -> None:
        evaluating = any(change.kind == "evaluate" for change in self.model.queue)
        skips_a_row_in_a_transition = self.model.on_failure == "skip" and evaluating
        if self._idle("evaluate") and not skips_a_row_in_a_transition:
            failures = [kind(f"evaluation {n}") for n in range(times)]
            self.model.fail("evaluate", *[None] * row, *failures)
            self.model.advance()

    @precondition(
        lambda self: (
            self.model.rules and self.model.step >= 0 and self._idle("controller")
        )
    )
    @rule(scale=SCALES)
    def fail_in_a_controller(self, scale: float) -> None:
        self.model.request(Change("replace", scale))
        self.model.fail("controller", InjectedError("controller"))
        self.model.advance()

    @precondition(
        lambda self: (
            self._open()
            and self.model.step >= 0
            and self._idle("propose")
            and self.model.budget is None
        )
    )
    @rule(scale=SCALES, controlled=st.booleans())
    def refuse_while_a_replacement_waits(self, scale: float, controlled: bool) -> None:
        """Refuse a change while a failed step holds back a replacement."""
        self.model.fail("propose", InjectedError("propose"))
        self.model.advance()
        if self._open():
            self.model.request(Change("replace", scale))
            if controlled and not self.model.rules:
                # The first command names the place of the waiting replacement.
                refused = [
                    Change("replace", scale / 2),
                    Change("unknown name", scale=-1.0),
                ]
                rule = Rule("refused", yields=refused, once=True)
                self.model.add_controller(rule)
            else:
                self.model.request(Change("negative scale", scale=-1.0))
            for _ in range(3):
                # The refusal, the retry, and the step that places what waited.
                if self._open():
                    self.model.advance()

    @precondition(lambda self: self._open() and self.model.step >= 1)
    @rule(scale=SCALES, fail=st.sampled_from(("", "before", "after")))
    def fail_in_a_transition(self, scale: float, fail: str) -> None:
        failing = bool(self.model.failures["evaluate"])
        skips_a_row_in_a_transition = self.model.on_failure == "skip" and failing
        if not skips_a_row_in_a_transition:
            self.model.request(Change("evaluate", scale, fail=fail))
            self.model.advance()

    @rule(place=st.sampled_from(("generation", "commit", "end")))
    def close_in_a_handler(self, place: str) -> None:
        if self._idle(place):
            model = self.model
            model.inside(
                place, lambda: setattr(model, "closed", True), model.runtime.close
            )


@pytest.mark.stateful
def test_a_failed_operation_keeps_the_published_state_and_can_be_retried() -> None:
    run_machine(RunFailureMachine)


@pytest.mark.parametrize("place", ("propose", "apply"))
def test_a_component_changed_before_an_operation_failure_is_restored(place) -> None:
    script = Script()
    strategy = ResistingStrategy(script, [])
    optimizer = scripted_optimizer(script, scripted_problem(script), strategy=strategy)
    runtime = optimizer.create_runtime(seed=1)
    try:
        runtime.step()
        published = runtime.optimizer.observation
        script.failures[place].append(InjectedError(place))
        with pytest.raises(InjectedError, match=place):
            runtime.step()
        assert runtime.optimizer.observation is published
        held: Any = runtime.optimizer.strategy
        assert held.level == 0
    finally:
        runtime.close()


def test_a_retried_run_maps_identity_and_keeps_recovered_rows() -> None:
    run = CheckedRun(
        direction=-1.0,
        on_failure="skip",
        guesses=1,
        budget=None,
        on_rejection="stop",
    )
    run.advance()
    run.fail("commit", InjectedError("commit 0"))
    run.advance()
    run.request(Change("evaluate", 0.3))
    run.advance()
    run.fail("commit", InjectedError("commit 0"), InjectedError("commit 1"))
    run.advance()
    run.fail("apply", InjectedError("apply 0"), InjectedError("apply 1"))
    run.advance()
    run.request(Change("set", 0.2))
    run.advance()
    run.advance()
    recovered = {tuple(map(float, point)) for point in run.unused}
    assert len(recovered) == 2
    observation = run.runtime.optimizer.observation
    archive_x = [tuple(map(float, row)) for row in observation.archive.get_array("x")]
    archive_ids = observation.archive.get_array("id").tolist()
    recovered_ids = {
        int(candidate_id)
        for candidate_id, point in zip(archive_ids, archive_x, strict=True)
        if point in recovered
    }
    assert len(recovered_ids) == len(recovered)
    assert recovered_ids.isdisjoint(observation.population.get_array("id").tolist())
    run.finish()


@pytest.mark.parametrize("kind", (InjectedError, KeyboardInterrupt))
@pytest.mark.parametrize("place", ("request", "generation", "commit", "end"))
def test_a_failing_handler_keeps_no_other_handler_from_its_events(place, kind) -> None:
    run = CheckedRun(generations=2)
    run.advance()
    run.request(Change("replace", 0.4))
    run.fail(place, kind(place))
    outcomes = [run.advance() for _ in range(5)]
    assert sum(isinstance(outcome, kind) for outcome in outcomes) == 1
    run.finish()


def test_a_request_handler_failure_does_not_hide_a_failed_transition() -> None:
    script = Script()
    optimizer = scripted_optimizer(script, scripted_problem(script), guesses=1)
    with optimizer.create_runtime(seed=1) as runtime:
        for _ in range(2):
            runtime.step()

        def fail(event: Any) -> None:
            raise InjectedError("handler")

        runtime.callbacks.register(PostEvaluationRequestEvent, fail)
        runtime.request(Change("evaluate", 0.4, fail="after").command(script))
        with (
            pytest.warns(RuntimeWarning, match="handler raised InjectedError"),
            pytest.raises(ReplacementRejectedError) as raised,
        ):
            runtime.step()
        assert not raised.value.recoverable
        assert "the transition failed after evaluating" in str(raised.value.__cause__)


def test_a_replacement_after_an_interrupted_commit_keeps_its_own_value() -> None:
    run = CheckedRun()
    run.advance()
    run.request(Change("set", 0.4))
    run.request(Change("part", source=Part()))
    run.fail("commit", KeyboardInterrupt("commit"))
    assert isinstance(run.advance(), KeyboardInterrupt)
    run.request(Change("replace", 0.7))
    run.advance()
    assert run.runtime.optimizer.strategy.source.scale == 0.7
    run.finish()


@pytest.mark.parametrize("failed", (1, 2, 3))
def test_skipped_initial_rows_leave_the_others_or_name_the_failure(failed) -> None:
    run = CheckedRun(on_failure="skip")
    run.fail("evaluate", *(InjectedError(f"row {n}") for n in range(failed)))
    run.advance()
    run.close()


class ResistingStrategy(AppendingStrategy):
    """Raise the next error of ``errors`` when a rollback resets ``level``."""

    def __init__(self, script: Script, errors: list[BaseException]) -> None:
        super().__init__(script)
        self.errors, self._level = errors, 0

    @property
    def level(self) -> int:
        return self._level

    @level.setter
    def level(self, value: int) -> None:
        if value == 0 and self.errors:
            raise self.errors.pop(0)
        self._level = value

    def propose(self, population, archive, *, limit, comparator=None):
        self.level = 1
        return super().propose(population, archive, limit=limit, comparator=comparator)


def test_an_interrupted_rollback_stops_the_run_and_keeps_the_published_state() -> None:
    script, errors = Script(), []
    strategy = ResistingStrategy(script, errors)
    optimizer = scripted_optimizer(script, scripted_problem(script), strategy=strategy)
    runtime = optimizer.create_runtime(seed=1)
    runtime.step()
    published = runtime.optimizer.observation
    held: Any = runtime.optimizer.strategy
    interrupts = [KeyboardInterrupt("first"), KeyboardInterrupt("second")]
    held.errors.extend(interrupts)
    script.failures["apply"].append(InjectedError("apply"))
    for _ in range(2):
        with pytest.raises(TrialRollbackError) as caught:
            runtime.step()
        assert caught.value.__cause__ is interrupts[0]
        assert isinstance(caught.value.trial_error, InjectedError)
        assert str(caught.value.trial_error) == "apply"
        assert runtime.optimizer.observation is published
    runtime.close()
    with pytest.raises(ConfigurationError) as closed:
        runtime.step()
    assert closed.value.code == "runtime_closed"
