"""Operation sequences on a whole run: valid, refused, and after its end."""

from __future__ import annotations

import warnings
from typing import Any, cast

import pytest
from _support.hypothesis_profiles import profile_settings
from _support.run_checks import CheckedRun
from _support.run_components import (
    AppendingStrategy,
    ProblemRefusingSource,
    Script,
    Source,
    scripted_optimizer,
    scripted_problem,
)
from _support.run_machine import SCALES, RunMachine
from _support.run_model import Change, Rule, reached
from hypothesis import strategies as st
from hypothesis.stateful import (
    initialize,
    precondition,
    rule,
    run_state_machine_as_test,
)

from saealib import (
    CallbackManager,
    ConfigurationCommittedEvent,
    ConfigurationError,
    GenerationEndEvent,
    LHSInitializer,
    Optimizer,
    ReplaceComponent,
    ValidationError,
    max_gen,
)
from saealib.exceptions import ReplacementRejectedError


class RunOperationMachine(RunMachine):
    """Every operation a user can make on a run whose components do not fail."""

    @initialize(
        budget=st.sampled_from((None, None, None, 8, 8, 4, 3, 2, 0)),
        steps=st.sampled_from((0, 1, 2)),
        on_rejection=st.sampled_from(("continue", "stop")),
        constrained=st.booleans(),
        constant=st.booleans(),
        guesses=st.sampled_from((0, 1, 1)),
        opening=st.sampled_from(
            (
                "read",
                "refused change",
                "refused controller",
                "evaluating replacement",
                "handler added in delivery",
                "handler removed in delivery",
            )
        ),
    )
    def create(
        self, budget, steps, on_rejection, constrained, constant, guesses, opening
    ):
        if opening == "evaluating replacement":
            guesses, steps = 1, max(steps, 1)
        self.model = CheckedRun(
            budget=budget,
            on_rejection=on_rejection,
            constrained=constrained,
            constant=constant,
            guesses=guesses,
        )
        self.heard: list[str] = []
        if opening == "read":
            self.model.check()
        elif opening == "refused controller":
            self.add_controller(kind="refused", scale=0.5)
            self.add_controller(kind="set", scale=0.5)
        for _ in range(steps):
            self.model.advance()
        if opening == "refused change" and self._open():
            self.model.request(Change("refusing source", scale=0.5))
            self.model.advance()
            self.model.advance()
        elif opening == "evaluating replacement" and self._open():
            self.model.advance()
            if self._open() and self.model.step >= 0:
                self.replace_and_evaluate(scale=0.5)
                self.model.advance()
        elif opening.startswith("handler") and self._open() and self.model.step >= 0:
            self.change_handlers_during_delivery(remove="removed" in opening)

    @rule(
        kind=st.sampled_from(
            ("missing strategy", "refusing source", "negative scale", "unknown name")
        ),
        steps=st.sampled_from((0, 2)),
    )
    def request_refused(self, kind: str, steps: int) -> None:
        self.model.request(Change(kind, scale=-1.0))
        for _ in range(steps):
            self.model.advance()

    @precondition(lambda self: self._open() and self.model.refusal_waits)
    @rule()
    def cancel_refused(self) -> None:
        self.model.cancel_refused()

    @precondition(lambda self: self._open() and self.model.step >= 0)
    @rule(scale=SCALES)
    def replace_and_evaluate(self, scale: float) -> None:
        if self.can_replace():
            self.model.request(Change("evaluate", scale))

    @precondition(lambda self: self._open() and not self.model.parameter_waits)
    @rule(scale=SCALES, between=st.booleans())
    def replace_and_put_back(self, scale: float, between: bool) -> None:
        first = self.model.component
        first_scale = self.model.scale
        self.model.request(Change("replace", scale))
        if between:
            self.model.advance()
        if self._open():
            self.model.request(Change("replace", first_scale, source=first))

    @precondition(lambda self: self._open() and len(self.model.rules) < 3)
    @rule(
        kind=st.sampled_from(("set", "mixed", "refused", "refused then request")),
        scale=SCALES,
    )
    def add_controller(self, kind: str, scale: float) -> None:
        model = self.model
        refused = kind.startswith("refused")
        if model.on_rejection == "stop" and (
            kind == "refused then request"
            or (model.rules and (refused or any(r.refused for r in model.rules)))
        ):
            reached["excluded: controllers around one that stops the run"] += 1
            return
        rule = Rule(f"controller {len(model.rules)}")
        rule.yields = [Change("unknown name" if refused else "set", scale)]
        if kind in ("mixed", "refused then request"):
            rule.requests = [Change("set", scale / 2)]
        model.add_controller(rule)

    @precondition(lambda self: self._open())
    @rule(scale=SCALES)
    def request_from_a_handler(self, scale: float) -> None:
        if not self.model.follow_ups["generation"]:
            self.model.request_inside("generation", Change("set", scale))

    @precondition(
        lambda self: self._open() and 0 <= self.model.step < self.model.generations
    )
    @rule(remove=st.booleans())
    def change_handlers_during_delivery(self, remove: bool) -> None:
        """A change made by one handler acts as in ``CallbackManager.dispatch``."""
        logs: list[list[str]] = [[], []]
        managers = (CallbackManager(), self.model.runtime.callbacks)
        handlers: list[Any] = []
        for log, manager in zip(logs, managers, strict=True):

            def last(event: Any, log: Any = log) -> None:
                log.append("last")

            def first(event: Any, log: Any = log, manager: Any = manager,
                      last: Any = last) -> None:  # fmt: skip
                log.append("first")
                if remove:
                    manager.unregister(GenerationEndEvent, last)
                else:
                    manager.register(GenerationEndEvent, last)

            manager.register(GenerationEndEvent, first)
            if remove:
                manager.register(GenerationEndEvent, last)
            handlers.append((first, last))
        before = self.model.step
        self.model.advance()
        if self.model.step > before:
            managers[0].dispatch(cast(Any, GenerationEndEvent)(ctx=None))
            assert logs[1] == logs[0]
            assert logs[1] == (["first"] if remove else ["first", "last"])
            reached["handlers changed during delivery"] += 1
        managers[1].unregister(GenerationEndEvent, handlers[1][0])
        if handlers[1][1] in managers[1].handlers[GenerationEndEvent]:
            managers[1].unregister(GenerationEndEvent, handlers[1][1])

    @precondition(lambda self: self.model.step >= 2 and not self._blocked())
    @rule()
    def run_to_the_end(self) -> None:
        self.model.advance("run")

    @precondition(lambda self: self.model.step >= 2)
    @rule()
    def close(self) -> None:
        self.model.close()


@pytest.mark.stateful
def test_run_operations_match_the_model() -> None:
    run_state_machine_as_test(RunOperationMachine, settings=profile_settings())


@pytest.mark.parametrize("on_rejection", ("continue", "stop"))
@pytest.mark.parametrize(
    ("place", "build"),
    (
        ("strategy", lambda script: None),
        (
            "strategy",
            lambda script: AppendingStrategy(script, ProblemRefusingSource()),
        ),
        ("termination", lambda script: Source()),
        ("repair", lambda script: Source()),
    ),
    ids=("missing", "refuses the problem", "termination", "repair"),
)
def test_a_configuration_refused_at_creation_is_refused_during_a_run(
    place, build, on_rejection
) -> None:
    script = Script()

    def optimizer(**changed: Any) -> Optimizer:
        parts: dict[str, Any] = {
            "strategy": AppendingStrategy(script),
            "termination": max_gen(3),
            **changed,
        }
        problem = scripted_problem(script)
        return Optimizer(problem, initializer=LHSInitializer(3, 2), **parts)

    with pytest.raises((ConfigurationError, ValidationError)):
        optimizer(**{place: build(script)}).create_runtime(seed=1)

    with optimizer().create_runtime(seed=1, on_rejection=on_rejection) as runtime:
        runtime.step()
        before = runtime.optimizer.observation
        held = getattr(runtime.optimizer, place)
        runtime.request(ReplaceComponent(place, build(script)))
        if on_rejection == "stop":
            with pytest.raises(ReplacementRejectedError):
                runtime.step()
            assert runtime.optimizer.observation is before
        else:
            with pytest.warns(RuntimeWarning):
                runtime.step()
        assert getattr(runtime.optimizer, place) is held
        if on_rejection == "stop":
            delattr(runtime.optimizer.pending, place)
        versions: list[int] = []
        runtime.callbacks.register(
            ConfigurationCommittedEvent, lambda event: versions.append(event.version)
        )
        runtime.request(ReplaceComponent("strategy.source", Source()))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            runtime.run()
        assert versions == [1]
        assert runtime.result().fe == 9


def test_a_budget_below_the_initial_population_is_refused_at_creation() -> None:
    script = Script()
    optimizer = scripted_optimizer(script, scripted_problem(script, hard_max_fe=1))
    with pytest.raises(ConfigurationError, match="hard evaluation budget is 1"):
        optimizer.create_runtime(seed=1)
    assert not script.proposed
