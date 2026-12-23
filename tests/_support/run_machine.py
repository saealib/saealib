"""Rules shared by the state machines that drive a whole run."""

from __future__ import annotations

from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, rule

from _support.run_checks import CheckedRun
from _support.run_model import Change, reached

SCALES = st.sampled_from((0.2, 0.3, 0.5, 0.9))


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
        if self.model.parameter_waits:
            reached["excluded: replacement after a parameter of the same place"] += 1
        elif self.model.retrying:
            reached["excluded: replacement between an evaluation and its retry"] += 1
        else:
            return True
        return False
