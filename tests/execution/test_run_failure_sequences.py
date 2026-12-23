"""Failures inside a run at any step, followed by a retry."""

from __future__ import annotations

import pytest
from _support.hypothesis_profiles import profile_settings
from _support.run_checks import CheckedRun
from _support.run_components import InjectedError, MissingValueError
from _support.run_machine import SCALES, RunMachine
from _support.run_model import Change, Rule, reached
from hypothesis import strategies as st
from hypothesis.stateful import (
    initialize,
    precondition,
    rule,
    run_state_machine_as_test,
)


class RunFailureMachine(RunMachine):
    """Components, evaluations and handlers fail once or twice, then recover."""

    @initialize(
        steps=st.integers(0, 2),
        direction=st.sampled_from((-1.0, 1.0)),
        on_failure=st.sampled_from(("raise", "raise", "skip")),
        guesses=st.sampled_from((0, 1, 1)),
        budget=st.sampled_from((None, None, 9)),
        controlled=st.booleans(),
    )
    def create(self, steps, direction, on_failure, guesses, budget, controlled):
        self.model = CheckedRun(
            direction=direction, on_failure=on_failure, guesses=guesses, budget=budget
        )
        if controlled:
            rule = Rule("controller", yields=[Change("set", 0.4)])
            self.model.add_controller(rule)
        for _ in range(steps):
            self.model.advance()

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
        if self._idle("evaluate"):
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
        if self.can_replace():
            self.model.request(Change("replace", scale))
        self.model.fail("controller", InjectedError("controller"))
        self.model.advance()

    @precondition(lambda self: self._open() and self.model.step >= 1)
    @rule(scale=SCALES, fail=st.sampled_from(("", "before", "after")))
    def fail_in_a_transition(self, scale: float, fail: str) -> None:
        if self.model.on_failure == "skip" and self.model.failures["evaluate"]:
            reached["excluded: a skipped row inside a transition"] += 1
        elif self.can_replace():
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
    run_state_machine_as_test(RunFailureMachine, settings=profile_settings())
