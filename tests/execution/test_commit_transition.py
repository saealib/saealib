"""Transitions at the commit point: context, staged columns, chains, streams."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.component_fixtures import (
    ChildContainerComponent,
    DerivedParameterComponent,
    NamedChildComponent,
    NoColumns,
    ScoreColumns,
    SeededComponent,
)
from _support.driven_runtimes import commit_runtime
from _support.narrowing import root_strategy
from _support.run_copies import run_copy
from _support.runtime_control import settle_runtime as _settled
from _support.strategy_nodes import ScaledStrategy

from saealib.callback import ConfigurationCommittedEvent
from saealib.component.position import Position
from saealib.exceptions import ReplacementRejectedError, ValidationError
from saealib.execution._random_streams import (
    _derive_stream,
    _normalize_seed,
)
from saealib.execution.commit import MISSING, ReplaceComponent, SetParameter
from saealib.execution.driving import StepStatus
from saealib.execution.transition import (
    Chain,
    EvaluateRequest,
    EvaluationOutcome,
    Transition,
    TransitionContext,
    chain,
)
from saealib.population import PopulationAttribute


class Recorder(Transition):
    """Record the context of its run and stage what it is told to."""

    def __init__(
        self,
        *,
        columns: tuple[str, ...] = (),
        add: tuple[PopulationAttribute, ...] = (),
        drop: tuple[str, ...] = (),
    ) -> None:
        self.contexts: list[TransitionContext] = []
        self.columns = columns
        self.add = add
        self.drop = drop

    def apply(self, tctx: TransitionContext) -> Any:
        self.contexts.append(tctx)
        for name in self.columns:
            staged = getattr(tctx, name)
            if self.add:
                staged.add_columns(self.add)
            if self.drop:
                staged.drop_columns(self.drop)
        yield from ()


class Names(Transition):
    """Record the order its parts run in."""

    def __init__(self, log: list[str], name: str) -> None:
        self.log = log
        self.name = name

    def apply(self, tctx: TransitionContext) -> Any:
        self.log.append(self.name)
        yield from ()


def test_a_transition_runs_once_after_the_values_and_sees_the_new_tree() -> None:
    runtime = commit_runtime(
        first=ChildContainerComponent(first=DerivedParameterComponent())
    )
    box = root_strategy(runtime, ScaledStrategy).first
    published = runtime.optimization.observation
    transition = Recorder()
    replacement = NamedChildComponent("new")
    scale = box.first
    original = box.second
    try:
        assert runtime.step() is StepStatus.ADVANCED
        published = runtime.optimization.observation
        runtime.request(
            ReplaceComponent("strategy.first.second", replacement, transition)
        )
        runtime.request(SetParameter("strategy.first.first", "scale", 4.0))
        assert runtime.step() is StepStatus.ADVANCED
        assert len(transition.contexts) == 1
        context = transition.contexts[0]
        assert context.observation.population is published.population
        assert context.position == Position.parse("strategy.first.second")
        replacement = run_copy(runtime, replacement)
        assert context.incoming is replacement
        assert context.outgoing is original
        assert box.second is replacement
        assert scale.scale == 4.0
        assert context.problem is runtime.optimization.problem
    finally:
        runtime.close()


def test_a_transition_stages_a_column_into_the_three_collections() -> None:
    runtime = commit_runtime(first=ChildContainerComponent())
    transition = Recorder(
        columns=("population", "archive", "pareto_archive"),
        add=(PopulationAttribute("transition_score", np.float64, (), 0.0),),
    )
    try:
        runtime.step()
        runtime.request(
            ReplaceComponent(
                "strategy.first.second", NamedChildComponent("new"), transition
            )
        )
        assert _settled(runtime) is StepStatus.ADVANCED
        for collection in (
            runtime.optimization.published.population,
            runtime.optimization.published.archive,
            runtime.optimization.published.pareto_archive,
        ):
            assert "transition_score" in collection.schema
            assert np.all(np.asarray(collection.get_array("transition_score")) == 0.0)
    finally:
        runtime.close()


def test_a_transition_on_a_controller_command_runs() -> None:
    transition = Recorder()

    class Controller:
        def decide(self, observation: Any) -> list[Any]:
            return [
                ReplaceComponent(
                    "strategy.first.second",
                    NamedChildComponent("new"),
                    transition=transition,
                )
            ]

    runtime = commit_runtime(first=ChildContainerComponent())
    box = root_strategy(runtime, ScaledStrategy).first
    runtime.add_controller(Controller())
    try:
        runtime.step()
        assert _settled(runtime) is StepStatus.ADVANCED
        assert len(transition.contexts) == 1
        assert box.second.name == "new"
    finally:
        runtime.close()


def test_a_same_key_later_record_without_a_transition_replaces_the_earlier_one() -> (
    None
):
    runtime = commit_runtime(first=ChildContainerComponent())
    transition = Recorder()
    try:
        runtime.step()
        runtime.request(
            ReplaceComponent(
                "strategy.first.second", NamedChildComponent("first"), transition
            )
        )
        runtime.request(
            ReplaceComponent("strategy.first.second", NamedChildComponent("second"))
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert transition.contexts == []
        assert root_strategy(runtime, ScaledStrategy).first.second.name == "second"
    finally:
        runtime.close()


def test_a_record_skipped_as_a_no_op_does_not_run_its_transition() -> None:
    runtime = commit_runtime(first=ChildContainerComponent())
    box = root_strategy(runtime, ScaledStrategy).first
    transition = Recorder()
    try:
        runtime.step()
        runtime.request(
            ReplaceComponent("strategy.first.second", box.second, transition)
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert transition.contexts == []
    finally:
        runtime.close()


def test_a_transition_wrapped_from_a_function_runs_its_requests() -> None:
    outcomes: list[EvaluationOutcome] = []

    def body(tctx: TransitionContext) -> Any:
        outcome = yield EvaluateRequest(np.empty(0, dtype=np.int64))
        outcomes.append(outcome)

    runtime = commit_runtime(first=ChildContainerComponent())
    try:
        runtime.step()
        runtime.request(
            ReplaceComponent(
                "strategy.first.second",
                NamedChildComponent("new"),
                Transition.from_function(body),
            )
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert len(outcomes) == 1
        assert outcomes[0].candidate_ids.tolist() == []
    finally:
        runtime.close()


def test_a_chain_runs_its_parts_in_order() -> None:
    log: list[str] = []
    runtime = commit_runtime(first=ChildContainerComponent())
    transition = Chain(Names(log, "first"), Names(log, "second"))
    try:
        runtime.step()
        runtime.request(
            ReplaceComponent(
                "strategy.first.second", NamedChildComponent("new"), transition
            )
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert log == ["first", "second"]
    finally:
        runtime.close()


def test_a_chain_part_that_is_not_a_transition_is_refused() -> None:
    with pytest.raises(ValidationError):
        chain(Names([], "only"), object())  # ty: ignore[invalid-argument-type]


class Held(Transition):
    """Hold the generator of its body so the caller keeps a reference."""

    def __init__(self) -> None:
        self.generator: Any = None
        self.closed: list[str] = []

    def apply(self, tctx: TransitionContext) -> Any:
        def body() -> Any:
            try:
                yield EvaluateRequest(np.empty(0, dtype=np.int64))
                yield "not a request"
            finally:
                self.closed.append("inner")

        self.generator = body()
        return self.generator


def test_interrupting_a_chain_closes_the_inner_generator_it_holds() -> None:
    held = Held()
    runtime = commit_runtime(first=ChildContainerComponent())
    try:
        runtime.step()
        runtime.request(
            ReplaceComponent(
                "strategy.first.second", NamedChildComponent("new"), Chain(held)
            )
        )
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is False
        assert held.closed == ["inner"]
        assert held.generator.close() is None
        assert held.closed == ["inner"]
    finally:
        runtime.close()


def test_an_empty_request_receives_an_empty_outcome() -> None:
    outcomes: list[EvaluationOutcome] = []

    class Empty(Transition):
        def apply(self, tctx: TransitionContext) -> Any:
            outcome = yield EvaluateRequest(np.empty(0, np.int64))
            outcomes.append(outcome)

    runtime = commit_runtime(first=ChildContainerComponent())
    try:
        runtime.step()
        runtime.request(
            ReplaceComponent(
                "strategy.first.second", NamedChildComponent("new"), Empty()
            )
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert len(outcomes) == 1
        assert outcomes[0].candidate_ids.tolist() == []
        assert outcomes[0].refused is False
    finally:
        runtime.close()


def test_a_yielded_value_that_is_not_an_evaluation_request_is_rejected() -> None:
    class Bad(Transition):
        def apply(self, tctx: TransitionContext) -> Any:
            yield 3

    runtime = commit_runtime(first=ChildContainerComponent())
    version = runtime.configuration_version
    try:
        runtime.step()
        published = runtime.optimization.published
        runtime.request(
            ReplaceComponent("strategy.first.second", NamedChildComponent("new"), Bad())
        )
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is False
        assert runtime.configuration_version == version
        assert runtime.optimization.published is published
    finally:
        runtime.close()


def test_a_transition_that_raises_before_any_request_stops_the_run() -> None:
    class Boom(Transition):
        def apply(self, tctx: TransitionContext) -> Any:
            raise RuntimeError("the transition refused")

    runtime = commit_runtime(first=ChildContainerComponent())
    version = runtime.configuration_version
    try:
        runtime.step()
        published = runtime.optimization.published
        runtime.request(
            ReplaceComponent(
                "strategy.first.second", NamedChildComponent("new"), Boom()
            )
        )
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        error = raised.value
        assert error.recoverable is False
        assert isinstance(error.__cause__, RuntimeError)
        assert runtime.optimization.published is published
        assert runtime.configuration_version == version
        with pytest.raises(ReplacementRejectedError) as again:
            runtime.step()
        assert again.value is error
    finally:
        runtime.close()


def test_a_transition_that_ends_normally_runs_its_cleanup_once() -> None:
    closed: list[str] = []

    class Fine(Transition):
        def apply(self, tctx: TransitionContext) -> Any:
            try:
                yield from ()
            finally:
                closed.append("done")

    runtime = commit_runtime(first=ChildContainerComponent())
    try:
        runtime.step()
        runtime.request(
            ReplaceComponent(
                "strategy.first.second", NamedChildComponent("new"), Fine()
            )
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert closed == ["done"]
    finally:
        runtime.close()


def test_outgoing_is_missing_for_a_child_an_earlier_record_opened() -> None:
    runtime = commit_runtime(first=ChildContainerComponent())
    transition = Recorder()
    try:
        runtime.step()
        runtime.request(
            ReplaceComponent("strategy.first.first", ChildContainerComponent())
        )
        runtime.request(
            ReplaceComponent(
                "strategy.first.first.first", NamedChildComponent("deep"), transition
            )
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert transition.contexts[0].outgoing is MISSING
    finally:
        runtime.close()


def test_outgoing_is_missing_for_a_grown_tuple_element() -> None:
    runtime = commit_runtime(first=ChildContainerComponent())
    box = root_strategy(runtime, ScaledStrategy).first
    transition = Recorder()
    try:
        runtime.step()
        runtime.request(
            ReplaceComponent(
                "strategy.first.parts", (*box.parts, NamedChildComponent("t"))
            )
        )
        runtime.request(
            ReplaceComponent(
                "strategy.first.parts[2]", NamedChildComponent("new"), transition
            )
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert transition.contexts[0].outgoing is MISSING
        assert box.parts[2].name == "new"
    finally:
        runtime.close()


def test_outgoing_is_missing_for_a_new_dict_key() -> None:
    runtime = commit_runtime(first=ChildContainerComponent())
    box = root_strategy(runtime, ScaledStrategy).first
    transition = Recorder()
    try:
        runtime.step()
        mapping = dict(box.mapping)
        mapping["fresh"] = NamedChildComponent("fresh")
        runtime.request(ReplaceComponent("strategy.first.mapping", mapping))
        runtime.request(
            ReplaceComponent(
                'strategy.first.mapping["fresh"]',
                NamedChildComponent("new"),
                transition,
            )
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert transition.contexts[0].outgoing is MISSING
        assert box.mapping["fresh"].name == "new"
    finally:
        runtime.close()


def test_outgoing_is_none_for_an_existing_none_element() -> None:
    runtime = commit_runtime(
        first=ChildContainerComponent(parts=[NamedChildComponent("kept"), None])
    )
    transition = Recorder()
    try:
        runtime.step()
        runtime.request(
            ReplaceComponent(
                "strategy.first.parts[1]", NamedChildComponent("new"), transition
            )
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert transition.contexts[0].outgoing is None
    finally:
        runtime.close()


def test_outgoing_is_captured_before_a_parent_replacement() -> None:
    original = NamedChildComponent("O")
    runtime = commit_runtime(first=ChildContainerComponent(first=original))
    published_child = original
    incoming_child = NamedChildComponent("C")
    incoming_parent = ChildContainerComponent(first=incoming_child)
    transition = Recorder()
    seen: list[Any] = []
    runtime.callbacks.register(ConfigurationCommittedEvent, seen.append)
    try:
        runtime.step()
        runtime.request(ReplaceComponent("strategy.first", incoming_parent))
        runtime.request(
            ReplaceComponent(
                "strategy.first.first", NamedChildComponent("D"), transition
            )
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert transition.contexts[0].outgoing is published_child
        changes = {str(change.position): change for change in seen[-1].changes}
        child_change = changes["strategy.first.first"]
        placed = run_copy(runtime, incoming_parent, changed=("first",))
        assert changes["strategy.first"].current is placed
        assert child_change.previous is run_copy(runtime, incoming_child)
        assert incoming_parent.first is incoming_child
        assert root_strategy(runtime, ScaledStrategy).first.first.name == "D"
    finally:
        runtime.close()


def test_the_context_generator_is_the_one_bound_at_publication() -> None:
    runtime = commit_runtime(first=ChildContainerComponent())
    transition = Recorder()
    position = Position.parse("strategy.first.second")
    try:
        runtime.step()
        runtime.request(
            ReplaceComponent(position, NamedChildComponent("new"), transition)
        )
        assert runtime.step() is StepStatus.ADVANCED
        generator = transition.contexts[0].rng
        assert generator is not None
        assert generator is runtime.streams.stream(position)
    finally:
        runtime.close()


def test_a_draw_of_the_context_generator_advances_the_bound_one() -> None:
    states: list[dict[str, Any]] = []

    class Draws(Transition):
        def apply(self, tctx: TransitionContext) -> Any:
            assert tctx.rng is not None
            tctx.rng.random()
            states.append(dict(tctx.rng.bit_generator.state))
            yield from ()

    runtime = commit_runtime(first=ChildContainerComponent())
    position = Position.parse("strategy.first.second")
    try:
        runtime.step()
        runtime.request(ReplaceComponent(position, NamedChildComponent("new"), Draws()))
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.streams.stream(position).bit_generator.state == states[0]
    finally:
        runtime.close()


def test_the_context_generator_is_none_for_a_non_component_value() -> None:
    class MayBeEmpty(ChildContainerComponent):
        _optional_children = ("second",)

    runtime = commit_runtime(first=MayBeEmpty())
    transition = Recorder()
    try:
        runtime.step()
        runtime.request(ReplaceComponent("strategy.first.second", None, transition))
        assert runtime.step() is StepStatus.ADVANCED
        assert transition.contexts[0].rng is None
    finally:
        runtime.close()


def test_the_entering_generators_match_the_derived_numbers() -> None:
    runtime = commit_runtime(first=ChildContainerComponent(first=SeededComponent(7)))
    try:
        runtime.step()
        before = dict(runtime.tree)
        numbers = dict(runtime.streams._numbers)
        replacement = ChildContainerComponent(
            first=SeededComponent(), second=SeededComponent(4)
        )
        runtime.request(ReplaceComponent("strategy.first", replacement))
        assert runtime.step() is StepStatus.ADVANCED
        entering = [
            position
            for position, component in runtime.tree.items()
            if before.get(position) is not component
        ]
        assert len(entering) >= 3
        expected = {}
        for position in sorted(entering):
            numbers[position] = numbers.get(position, 0) + 1
            seed = getattr(runtime.tree[position], "seed", None)
            expected[position] = _derive_stream(
                runtime.streams.entropy,
                position,
                None if seed is None else _normalize_seed(seed),
                numbers,
            )
        generators = runtime.streams._generators
        for position, generator in expected.items():
            assert (
                generators[position].bit_generator.state
                == generator.bit_generator.state
            )
    finally:
        runtime.close()


def test_a_staged_drop_of_a_declared_column_is_rejected_at_the_record() -> None:
    runtime = commit_runtime(
        first=ChildContainerComponent(second=ScoreColumns()), on_rejection="stop"
    )
    transition = Recorder(columns=("population",), drop=("score",))
    version = runtime.configuration_version
    try:
        runtime.step()
        assert "score" in runtime.optimization.published.population.schema
        runtime.request(
            ReplaceComponent(
                "strategy.first.first", NamedChildComponent("new"), transition
            )
        )
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        error = raised.value
        assert error.recoverable is False
        assert error.diagnostics[0].code == "column_declaration_failed"
        assert error.diagnostics[0].path == Position.parse("strategy.first.first")
        assert runtime.configuration_version == version
        assert "score" in runtime.optimization.published.population.schema
    finally:
        runtime.close()


def test_a_staged_drop_of_the_last_declarer_column_removes_it() -> None:
    runtime = commit_runtime(first=ChildContainerComponent(second=ScoreColumns()))
    transition = Recorder(columns=("population",), drop=("score",))
    try:
        runtime.step()
        runtime.request(
            ReplaceComponent("strategy.first.second", NoColumns(), transition)
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert "score" not in runtime.optimization.published.population.schema
        assert "score" in transition.contexts[0].population.schema
    finally:
        runtime.close()


def test_a_staged_add_keeps_the_column_of_a_leaving_declarer() -> None:
    spec = PopulationAttribute("score", np.float64, (), np.nan)
    runtime = commit_runtime(first=ChildContainerComponent(second=ScoreColumns()))
    transition = Recorder(columns=("population",), add=(spec,))
    try:
        runtime.step()
        runtime.request(
            ReplaceComponent("strategy.first.second", NoColumns(), transition)
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert "score" in runtime.optimization.published.population.schema
    finally:
        runtime.close()


def test_an_add_in_one_record_and_a_drop_in_another_share_the_operation_list() -> None:
    spec = PopulationAttribute("extra", np.float64, (), 1.0)
    runtime = commit_runtime(first=ChildContainerComponent())
    adding = Recorder(columns=("population",), add=(spec,))
    dropping = Recorder(columns=("population",), drop=("extra",))
    try:
        runtime.step()
        runtime.request(
            ReplaceComponent("strategy.first.first", NamedChildComponent("a"), adding)
        )
        runtime.request(
            ReplaceComponent(
                "strategy.first.second", NamedChildComponent("b"), dropping
            )
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert "extra" not in runtime.optimization.published.population.schema
    finally:
        runtime.close()


def test_an_incompatible_double_add_is_rejected_at_the_second_record() -> None:
    runtime = commit_runtime(first=ChildContainerComponent(), on_rejection="stop")
    first = Recorder(
        columns=("population",),
        add=(PopulationAttribute("extra", np.float64, (), 1.0),),
    )
    second = Recorder(
        columns=("population",),
        add=(PopulationAttribute("extra", np.int64, (), 2),),
    )
    try:
        runtime.step()
        runtime.request(
            ReplaceComponent("strategy.first.first", NamedChildComponent("a"), first)
        )
        runtime.request(
            ReplaceComponent("strategy.first.second", NamedChildComponent("b"), second)
        )
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is False
        assert raised.value.diagnostics[0].path == Position.parse(
            "strategy.first.second"
        )
        assert "extra" not in runtime.optimization.published.population.schema
    finally:
        runtime.close()


def test_a_staged_drop_of_an_unknown_column_is_rejected() -> None:
    runtime = commit_runtime(first=ChildContainerComponent(), on_rejection="stop")
    transition = Recorder(columns=("population",), drop=("absent",))
    try:
        runtime.step()
        runtime.request(
            ReplaceComponent(
                "strategy.first.second", NamedChildComponent("new"), transition
            )
        )
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is False
        assert raised.value.diagnostics[0].code == "column_declaration_failed"
    finally:
        runtime.close()


def test_a_staged_drop_of_a_reserved_column_is_rejected() -> None:
    runtime = commit_runtime(first=ChildContainerComponent(), on_rejection="stop")
    transition = Recorder(columns=("population",), drop=("f",))
    try:
        runtime.step()
        runtime.request(
            ReplaceComponent(
                "strategy.first.second", NamedChildComponent("new"), transition
            )
        )
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is False
        assert "f" in runtime.optimization.published.population.schema
    finally:
        runtime.close()


def test_a_transition_argument_must_be_a_transition() -> None:
    with pytest.raises(ValidationError):
        ReplaceComponent(
            "strategy.first.second", NamedChildComponent("new"), transition=object()
        )


def test_a_staged_change_that_leaves_the_schema_swaps_nothing() -> None:
    spec = PopulationAttribute("scratch_col", np.float64, (), 0.0)
    cases = {
        "empty": (PopulationAttribute("unused", np.float64, (), 0.0), ()),
        "add_drop": (spec, ("scratch_col",)),
    }
    for name, (attribute, drop) in cases.items():
        runtime = commit_runtime(first=ChildContainerComponent())
        try:
            runtime.step()
            base = runtime.optimization.published.population
            runtime.request(
                ReplaceComponent(
                    "strategy.first.second",
                    NamedChildComponent(name),
                    _stage(add=(attribute,) if name == "add_drop" else (), drop=drop),
                )
            )
            runtime._commit_point()
            assert runtime.optimization.published.population is base
            assert list(runtime.optimization.published.population.schema) == list(
                base.schema
            )
        finally:
            runtime.close()


class Roundtrip(Transition):
    """Drop one column of a collection and add it back with its own spec."""

    def __init__(self, slot: str, spec: PopulationAttribute) -> None:
        self.slot = slot
        self.spec = spec

    def apply(self, tctx: TransitionContext) -> Any:
        staged = getattr(tctx, self.slot)
        staged.drop_columns([self.spec.name])
        staged.add_columns([self.spec])
        yield from ()


@pytest.mark.parametrize("slot", ["population", "archive", "pareto_archive"])
@pytest.mark.parametrize("dtype", [np.float64, np.int64])
def test_a_dropped_and_re_added_column_publishes_its_spec_and_default(
    slot: str, dtype: Any
) -> None:
    runtime = commit_runtime(first=ChildContainerComponent())
    try:
        runtime.step()
        base = getattr(runtime.optimization.published, slot)
        base.add_columns([PopulationAttribute("retained", np.float64, (), 0.0)])
        base.update_array("retained", np.full(len(base), 7.0))
        spec = PopulationAttribute("retained", dtype, (), 0)
        runtime.request(
            ReplaceComponent(
                "strategy.first.second",
                NamedChildComponent("roundtrip"),
                Roundtrip(slot, spec),
            )
        )
        runtime._commit_point()
        after = getattr(runtime.optimization.published, slot)
        assert after is not base
        assert np.dtype(after.schema["retained"].dtype) == np.dtype(dtype)
        assert np.all(np.asarray(after.get_array("retained")[: len(after)]) == 0)
    finally:
        runtime.close()


def _stage(*, add: Any = (), drop: Any = ()) -> Transition:
    class Stage(Transition):
        def apply(self, tctx: TransitionContext) -> Any:
            if add:
                tctx.population.add_columns(list(add))
            if drop:
                tctx.population.drop_columns(list(drop))
            yield from ()

    return Stage()


def test_the_staged_view_reports_the_published_schema() -> None:
    runtime = commit_runtime(first=ChildContainerComponent())
    transition = Recorder(columns=("population",))
    try:
        runtime.step()
        runtime.request(
            ReplaceComponent(
                "strategy.first.second", NamedChildComponent("new"), transition
            )
        )
        assert runtime.step() is StepStatus.ADVANCED
        view = transition.contexts[0].population
        assert "f" in view.schema
    finally:
        runtime.close()
