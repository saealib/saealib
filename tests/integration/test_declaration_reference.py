"""Declaration Stages reference components by (slot, role).

A declaration Pipeline holds ``ComponentRef`` references or explicit
Stage-local components.  Preparing a declaration for an optimizer resolves
every reference from that plan's binding snapshot into plan-owned Stage
instances; the declaration itself is never mutated, so the same declaration
can be prepared for two Optimizers without cross-talk.
"""

from __future__ import annotations

from typing import Any, cast

import pytest

from saealib.callback import CallbackManager
from saealib.exceptions import ValidationError
from saealib.execution.evaluator import SerialEvaluator
from saealib.pipeline import ComponentRef, Pipeline, Repeat, Stage
from saealib.policies.feedback import (
    TrueOnlyFeedback,
)
from saealib.registry import build, to_spec
from saealib.stages import (
    AcquisitionStage,
    ArchiveUpdateStage,
    CountGenerationStage,
    FeedbackStage,
    TrueEvaluationStage,
)


def _direct_declaration() -> Pipeline:
    return Pipeline(
        steps=[
            CountGenerationStage(),
            TrueEvaluationStage(ComponentRef("evaluator")),
            ArchiveUpdateStage(),
            FeedbackStage(ComponentRef("feedback_builder")),
        ]
    )


def _declaration_stages(entry: Any) -> list[tuple[Any, Any]]:
    """Every Stage of a declaration, with its remaining references."""
    found: list[tuple[Any, Any]] = []
    stack: list[Any] = [entry]
    while stack:
        value = stack.pop()
        if isinstance(value, Pipeline):
            stack.extend(reversed(value.steps))
        elif isinstance(value, Repeat):
            stack.append(value.body)
        elif isinstance(value, Stage):
            found.append((value, getattr(value, "_refs", ())))
    return found


# ---------------------------------------------------------------------------
# Reference value
# ---------------------------------------------------------------------------


class _MarkerStage(Stage):
    name = "marker"

    def execute(self, state: Any) -> Any:
        return state.replace(
            data={**state.data, "markers": [*state.data.get("markers", []), "marker"]}
        )


def test_component_ref_defaults_to_the_well_known_slot() -> None:
    assert ComponentRef("proposer").slot == "algorithm"
    assert ComponentRef("predictor", slot="surrogate_manager").slot == (
        "surrogate_manager"
    )


def test_component_ref_rejects_unregistered_roles() -> None:
    with pytest.raises(ValidationError, match="not a registered role"):
        ComponentRef("nope")
    with pytest.raises(ValidationError, match="no well-known slot"):
        ComponentRef("decomposition")


def test_component_ref_round_trips_through_the_registry() -> None:
    ref = ComponentRef("feedback_builder")
    spec = to_spec(ref)
    assert spec["type"].endswith("ComponentRef")
    assert spec["params"]["role"] == "feedback_builder"
    assert spec["params"]["slot"] == "feedback_builder"
    assert build(spec) == ref


def test_plan_defaults_are_fresh_per_plan_and_shared_within_it() -> None:
    from saealib.strategies._declaration import resolve_declaration

    declaration = _direct_declaration()
    bindings = {
        "evaluator": SerialEvaluator(),
        "evaluation_planner": None,
        "feedback_builder": None,
        "surrogate_manager": None,
        "acquisition": None,
        "strategy": None,
        "cbmanager": None,
    }

    resolved = resolve_declaration(declaration, bindings)
    builder = _declaration_stages(resolved)[3][0]._builder
    assert isinstance(builder, TrueOnlyFeedback)

    again = resolve_declaration(declaration, bindings)
    assert _declaration_stages(again)[3][0]._builder is not builder

    twice = Pipeline(
        steps=[
            FeedbackStage(ComponentRef("feedback_builder")),
            FeedbackStage(ComponentRef("feedback_builder")),
        ]
    )
    shared = [
        stage for stage, _ in _declaration_stages(resolve_declaration(twice, bindings))
    ]
    assert shared[0]._builder is shared[1]._builder


class _AlwaysTrue:
    def contract(self) -> Any:
        from saealib.core.contracts import StateContract

        return StateContract()

    def evaluate(self, view: Any) -> bool:
        del view
        return True


@pytest.mark.parametrize(
    ("build_stage", "message"),
    [
        (
            lambda: AcquisitionStage(cast(Any, None)),
            "AcquisitionStage requires an acquisition function",
        ),
        (
            lambda: TrueEvaluationStage(cast(Any, None)),
            "TrueEvaluationStage requires an evaluator",
        ),
    ],
)
def test_stage_without_component_or_reference_is_rejected(
    build_stage: Any, message: str
) -> None:
    with pytest.raises(ValidationError, match=f"^{message}"):
        build_stage()


@pytest.mark.parametrize(
    ("build_stage", "name"),
    [
        (
            lambda cb: AcquisitionStage(ComponentRef("acquisition"), cbmanager=cb),
            "AcquisitionStage",
        ),
        (
            lambda cb: TrueEvaluationStage(ComponentRef("evaluator"), cbmanager=cb),
            "TrueEvaluationStage",
        ),
    ],
)
def test_reference_stage_rejects_an_explicit_callback_manager(
    build_stage: Any, name: str
) -> None:
    with pytest.raises(
        ValidationError, match=f"^{name} takes no cbmanager next to a reference"
    ):
        build_stage(CallbackManager())


def test_reference_to_an_empty_slot_without_a_default_fails_resolution() -> None:
    from saealib.strategies._declaration import resolve_declaration

    declaration = Pipeline([TrueEvaluationStage(ComponentRef("evaluator"))])

    with pytest.raises(
        ValidationError,
        match=r"^TrueEvaluationStage needs a component for role 'evaluator'",
    ):
        resolve_declaration(declaration, {"evaluator": None})


def test_stage_recording_references_without_resolution_support_fails() -> None:
    from saealib.strategies._declaration import resolve_declaration

    class _Unresolvable(_MarkerStage):
        _refs = (("_component", ComponentRef("evaluator")),)

    with pytest.raises(
        ValidationError,
        match=r"^_Unresolvable records \(slot, role\) references but does not support",
    ):
        resolve_declaration(Pipeline([_Unresolvable()]), {})


def test_true_evaluation_reference_resolves_from_the_evaluator_slot() -> None:
    from saealib.strategies._declaration import resolve_declaration

    declared = TrueEvaluationStage(ComponentRef("evaluator"), n_eval=3)
    evaluator = SerialEvaluator()
    callbacks = CallbackManager()

    resolved = cast(
        Any,
        resolve_declaration(
            Pipeline([declared]), {"evaluator": evaluator, "cbmanager": callbacks}
        ),
    ).steps[0]

    assert isinstance(resolved, TrueEvaluationStage)
    assert resolved._evaluator is evaluator
    assert resolved._cbmanager is callbacks
    assert resolved._n_eval == 3
    assert declared._evaluator is None


def test_loop_and_branch_declarations_resolve_their_bodies() -> None:
    from saealib.pipeline import Branch, Loop
    from saealib.strategies._declaration import resolve_declaration

    condition = _AlwaysTrue()
    declared_evaluation = TrueEvaluationStage(ComponentRef("evaluator"))
    declaration = Pipeline(
        [
            Loop(
                Pipeline([declared_evaluation], name="evaluation"),
                until=condition,
                name="loop",
            ),
            Branch(
                condition,
                then=Pipeline([TrueEvaluationStage(ComponentRef("evaluator"))]),
                else_=Pipeline([TrueEvaluationStage(ComponentRef("evaluator"))]),
                name="branch",
            ),
        ],
        name="declared",
    )
    evaluator = SerialEvaluator()

    resolved = cast(Any, resolve_declaration(declaration, {"evaluator": evaluator}))
    loop, branch = resolved.steps

    assert loop.name == "loop" and loop.until is condition
    assert loop.body.steps[0]._evaluator is evaluator
    assert branch.name == "branch" and branch.condition is condition
    assert branch.then.steps[0]._evaluator is evaluator
    assert branch.else_.steps[0]._evaluator is evaluator
    assert declared_evaluation._evaluator is None


def test_resolution_copies_dict_and_set_attributes_of_a_declared_stage() -> None:
    from saealib.strategies._declaration import resolve_declaration

    marker = object()
    declared = TrueEvaluationStage(ComponentRef("evaluator"))
    cast(Any, declared).options = {"limit": [1, 2], "marker": marker}
    cast(Any, declared).tags = {"a", "b"}

    resolved = cast(
        Any,
        resolve_declaration(Pipeline([declared]), {"evaluator": SerialEvaluator()}),
    ).steps[0]

    assert resolved.options == {"limit": [1, 2], "marker": marker}
    assert resolved.options is not cast(Any, declared).options
    assert resolved.options["limit"] is not cast(Any, declared).options["limit"]
    assert resolved.options["marker"] is marker
    assert resolved.tags == {"a", "b"}
    assert resolved.tags is not cast(Any, declared).tags


def test_graph_native_component_in_a_declaration_is_kept_by_identity() -> None:
    from saealib.stages import stage_component
    from saealib.strategies._declaration import resolve_declaration

    component = stage_component(CountGenerationStage())

    resolved = cast(Any, resolve_declaration(Pipeline([component]), {}))

    assert resolved.steps[0] is component
