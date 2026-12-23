"""Rules shared by the state machines that drive a whole run."""

from __future__ import annotations

from hypothesis import Phase, settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    rule,
    run_state_machine_as_test,
)

from _support.hypothesis_profiles import profile_settings
from _support.run_checks import CheckedRun
from _support.run_model import Change

SCALES = st.sampled_from((0.2, 0.3, 0.5, 0.9))


def run_machine(machine: type[RuleBasedStateMachine], *, share: int = 1) -> None:
    """Run ``1 / share`` of the profile's examples, and print a failure unshrunk.

    Shrinking a whole run can reach the test timeout, which hides the steps.
    """
    profile = profile_settings()
    slow = (Phase.shrink, Phase.explain)
    options = settings(
        profile,
        max_examples=profile.max_examples // share,
        phases=[phase for phase in profile.phases if phase not in slow],
    )
    run_state_machine_as_test(machine, settings=options)


class RunMachine(RuleBasedStateMachine):
    model: CheckedRun

    def teardown(self) -> None:
        if hasattr(self, "model") and self.model.sound:
            self.model.finish()

    def _open(self) -> bool:
        model = self.model
        return not (model.closed or model.stopped or model.short)

    def _blocked(self) -> bool:
        model = self.model
        return model.on_rejection == "stop" and model.refusal_waits

    @rule(how=st.sampled_from(("step", "step", "step", "iterate")))
    def advance(self, how: str) -> None:
        self.model.advance(how)

    @rule(kind=st.sampled_from(("set", "replace", "replace")), scale=SCALES)
    def request(self, kind: str, scale: float) -> None:
        if not self.model.short and (kind == "set" or self.can_replace()):
            self.model.request(Change(kind, scale))

    def can_replace(self) -> bool:
        """Leave out two orders whose effect the documentation does not state."""
        after_a_parameter_of_the_same_place = self.model.parameter_waits
        before_a_retry = self.model.retrying
        return not (after_a_parameter_of_the_same_place or before_a_retry)
