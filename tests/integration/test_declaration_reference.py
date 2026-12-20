"""Declaration Stages reference components by (slot, role).

A declaration Pipeline holds ``ComponentRef`` references or explicit
Stage-local components.  Preparing a declaration for an optimizer resolves
every reference from that plan's binding snapshot into plan-owned Stage
instances; the declaration itself is never mutated, so the same declaration
can be prepared for two Optimizers without cross-talk.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest

from saealib import (
    CrossoverBLXAlpha,
    GaussianKernel,
    MutationUniform,
    SequentialSelection,
    TruncationSelection,
)
from saealib._observations import SURROGATE
from saealib.acquisition import MeanPrediction
from saealib.algorithms import GA
from saealib.callback import CallbackManager
from saealib.exceptions import ValidationError
from saealib.execution.evaluator import SerialEvaluator
from saealib.pipeline import ComponentRef, Pipeline, Repeat, Stage
from saealib.policies.evaluation import (
    EvaluateAll,
)
from saealib.policies.feedback import (
    MixedFeedback,
    TrueOnlyFeedback,
)
from saealib.registry import build, to_spec
from saealib.stages import (
    AcquisitionStage,
    ArchiveUpdateStage,
    AskStage,
    CountGenerationStage,
    EvaluationAcknowledgeStage,
    EvaluationApplyStage,
    EvaluationCollectStage,
    EvaluationPlanStage,
    EvaluationSubmitStage,
    FeedbackStage,
    SurrogateFitStage,
    SurrogateOnlyLoopStage,
    SurrogatePredictStage,
    TellStage,
    TrueEvaluationStage,
)
from saealib.surrogate import RBFSurrogate
from saealib.surrogate.manager import LocalSurrogateManager


def _genetic_algorithm() -> GA:
    return GA(
        crossover=CrossoverBLXAlpha(prob=0.9, alpha=0.4),
        mutation=MutationUniform(prob_var=0.1),
        parent_selection=SequentialSelection(),
        survivor_selection=TruncationSelection(),
    )


def _as_x_rows(population: Any) -> tuple[tuple[float, ...], ...]:
    return tuple(
        tuple(float(value) for value in row)
        for row in np.asarray(population.get_array("x")).tolist()
    )


class _RecordingGA(GA):
    def __init__(self) -> None:
        super().__init__(
            crossover=CrossoverBLXAlpha(prob=0.9, alpha=0.4),
            mutation=MutationUniform(prob_var=0.1),
            parent_selection=SequentialSelection(),
            survivor_selection=TruncationSelection(),
        )
        self.asks: list[int] = []
        self.ask_xs: list[tuple[tuple[float, ...], ...]] = []
        self.tell_xs: list[tuple[tuple[float, ...], ...]] = []

    def ask(self, request: Any, state: Any) -> Any:
        batch = super().ask(request, state)
        self.asks.append(len(batch.candidates))
        self.ask_xs.append(_as_x_rows(batch.candidates))
        return batch

    def tell(self, feedback: Any, state: Any) -> Any:
        population = state.context.offspring
        self.tell_xs.append(_as_x_rows(population))
        return super().tell(feedback, state)


# ---------------------------------------------------------------------------
# Declarations
# ---------------------------------------------------------------------------


def _direct_declaration() -> Pipeline:
    return Pipeline(
        steps=[
            CountGenerationStage(),
            AskStage(ComponentRef("proposer")),
            EvaluationPlanStage(ComponentRef("evaluation_planner")),
            EvaluationSubmitStage(ComponentRef("evaluator")),
            EvaluationCollectStage(ComponentRef("evaluator")),
            EvaluationApplyStage(),
            ArchiveUpdateStage(),
            FeedbackStage(ComponentRef("feedback_builder")),
            TellStage(ComponentRef("feedback_consumer")),
            EvaluationAcknowledgeStage(ComponentRef("evaluator")),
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


class _CompositeAsk(AskStage):
    """Ask stage that runs its declared child Stages after asking."""

    def __init__(self, algorithm: Any) -> None:
        super().__init__(algorithm)
        self.seen: list[str] = []

    def execute(self, state: Any) -> Any:
        self.seen.append("ask")
        for child in self.stages:
            state = child.execute(state)
        return state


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


def test_composite_ask_with_an_unreadable_reference_fails_during_serialization() -> (
    None
):
    with pytest.raises(
        ValidationError,
        match=r"value\['algorithm'\].*constructor value is unavailable",
    ):
        to_spec(_CompositeAsk(ComponentRef("proposer")))


# ---------------------------------------------------------------------------
# Resolution semantics
# ---------------------------------------------------------------------------

_SLOT_VALUE = {
    "algorithm": "algorithm",
    "evaluator": "evaluator",
    "evaluation_planner": "evaluation_planner",
    "feedback_builder": "feedback_builder",
    "surrogate_manager": "surrogate_manager",
    "acquisition": "acquisition",
    "strategy": "strategy",
    "cbmanager": "cbmanager",
}

_EXPECTED_DIRECT_ROLES = (
    "proposer",
    "evaluation_planner",
    "evaluator",
    "evaluator",
    "feedback_builder",
    "feedback_consumer",
    "evaluator",
)


def test_resolution_is_plan_owned_and_never_mutates_the_declaration() -> None:
    from saealib.strategies._declaration import resolve_declaration

    declaration = _direct_declaration()
    algorithm = _RecordingGA()
    evaluator = SerialEvaluator()
    bindings = {
        "algorithm": algorithm,
        "evaluator": evaluator,
        "evaluation_planner": None,
        "feedback_builder": None,
        "surrogate_manager": None,
        "acquisition": None,
        "strategy": None,
        "cbmanager": None,
    }

    resolved = resolve_declaration(declaration, bindings)

    declared = _declaration_stages(declaration)
    stages = _declaration_stages(resolved)
    # every declared stage still carries its (slot, role) reference ...
    roles = tuple(refs[0][1].role for _, refs in declared if refs)
    assert roles == _EXPECTED_DIRECT_ROLES
    assert resolved is not declaration
    # ... while the resolved stages hold the snapshot's components
    assert declared[1][0]._algorithm is None
    assert stages[1][0]._algorithm is algorithm
    assert declared[3][0]._evaluator is None
    assert stages[3][0]._evaluator is evaluator
    assert all(
        resolved_stage is not declared_stage
        for (resolved_stage, _), (declared_stage, _) in zip(
            stages, declared, strict=True
        )
    )


def test_plan_defaults_are_fresh_per_plan_and_shared_within_it() -> None:
    from saealib.strategies._declaration import resolve_declaration

    declaration = _direct_declaration()
    bindings = {
        "algorithm": _RecordingGA(),
        "evaluator": SerialEvaluator(),
        "evaluation_planner": None,
        "feedback_builder": None,
        "surrogate_manager": None,
        "acquisition": None,
        "strategy": None,
        "cbmanager": None,
    }

    resolved = resolve_declaration(declaration, bindings)
    stages = [stage for stage, _ in _declaration_stages(resolved)]
    planner, builder = stages[2]._planner, stages[7]._builder
    assert isinstance(planner, EvaluateAll)
    assert isinstance(builder, TrueOnlyFeedback)

    again = resolve_declaration(declaration, bindings)
    again_stages = [stage for stage, _ in _declaration_stages(again)]
    assert again_stages[2]._planner is not planner
    assert again_stages[7]._builder is not builder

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


def test_explicit_component_stays_stage_local() -> None:
    from saealib.strategies._declaration import resolve_declaration

    algorithm = _RecordingGA()
    explicit = MixedFeedback()
    snapshot_builder = TrueOnlyFeedback()
    declaration = Pipeline(
        steps=[
            AskStage(ComponentRef("proposer")),
            FeedbackStage(ComponentRef("feedback_builder")),
            FeedbackStage(explicit),
        ]
    )
    resolved = resolve_declaration(
        declaration,
        {
            "algorithm": algorithm,
            "feedback_builder": snapshot_builder,
            "cbmanager": None,
        },
    )
    stages = [stage for stage, _ in _declaration_stages(resolved)]
    ask, shared, local = stages

    assert ask._algorithm is algorithm
    assert shared._builder is snapshot_builder
    # the explicit component is used by its own stage only, inside its own
    # plan-owned copy of the stage
    assert local._builder is explicit
    assert local is not declaration.steps[2]
    declared_local = cast(Any, declaration.steps[2])
    assert declared_local._builder is explicit


def test_surrogate_only_loop_resolves_references_into_inner_stages() -> None:
    from saealib.strategies._declaration import resolve_declaration

    surrogate_manager = LocalSurrogateManager(RBFSurrogate(GaussianKernel()))
    acquisition = MeanPrediction()
    builder = TrueOnlyFeedback()
    declaration = Pipeline(
        steps=[
            SurrogateOnlyLoopStage(
                ComponentRef("proposer"),
                ComponentRef("predictor"),
                1,
                acquisition=ComponentRef("acquisition"),
                feedback_builder=ComponentRef("feedback_builder"),
            )
        ]
    )
    resolved = resolve_declaration(
        declaration,
        {
            "algorithm": _genetic_algorithm(),
            "surrogate_manager": surrogate_manager,
            "acquisition": acquisition,
            "feedback_builder": builder,
            "cbmanager": None,
        },
    )
    inner = next(stage for stage, _ in _declaration_stages(resolved))
    assert inner._gen_ctrl == 1
    ask = inner.stages[1]
    predict = inner.stages[2]
    score = inner.stages[3]
    feedback = inner.stages[4]
    tell = inner.stages[5]

    assert ask._algorithm is inner.stages[5]._algorithm
    assert predict._sm is surrogate_manager and predict._refit is False
    assert score._acquisition is acquisition
    assert feedback._builder is builder
    assert tell._channel is SURROGATE
    # when the slot is empty, the loop keeps its built-in mixed default
    empty = resolve_declaration(
        Pipeline(
            steps=[
                SurrogateOnlyLoopStage(
                    ComponentRef("proposer"),
                    ComponentRef("predictor"),
                    1,
                    acquisition=ComponentRef("acquisition"),
                    feedback_builder=ComponentRef("feedback_builder"),
                )
            ]
        ),
        {
            "algorithm": _genetic_algorithm(),
            "surrogate_manager": surrogate_manager,
            "acquisition": acquisition,
            "feedback_builder": None,
            "cbmanager": None,
        },
    )
    inner_empty = next(stage for stage, _ in _declaration_stages(empty))
    assert isinstance(inner_empty.stages[4]._builder, MixedFeedback)


def test_resolution_keeps_declared_stage_subclasses_and_metadata() -> None:
    from saealib.strategies._declaration import resolve_declaration

    seen: list[str] = []

    class _ProbedAsk(AskStage):
        def execute(self, state: Any) -> Any:
            seen.append("ask")
            return super().execute(state)

    class _ProbedFeedback(FeedbackStage):
        def execute(self, state: Any) -> Any:
            seen.append("feedback")
            return super().execute(state)

    custom_ask = _ProbedAsk(ComponentRef("proposer"), n_offspring=2)
    custom_ask.name = "custom_ask"
    custom_ask.label = "Custom ask"
    custom_ask.notation = "N"
    custom_feedback = _ProbedFeedback(ComponentRef("feedback_builder"))
    custom_feedback.name = "custom_feedback"
    custom_feedback.label = "Custom feedback"
    custom_feedback.notation = r"$N$"

    resolved = cast(
        Pipeline,
        resolve_declaration(
            Pipeline(
                [custom_ask, custom_feedback],
                name="custom",
                label="Custom flow",
            ),
            {
                "algorithm": _genetic_algorithm(),
                "feedback_builder": TrueOnlyFeedback(),
                "cbmanager": None,
            },
        ),
    )

    resolved_ask = cast(Any, resolved.steps[0])
    resolved_feedback = cast(Any, resolved.steps[1])
    assert isinstance(resolved_ask, _ProbedAsk)
    assert isinstance(resolved_feedback, _ProbedFeedback)
    assert resolved_ask.name == "custom_ask"
    assert resolved_ask.label == "Custom ask"
    assert resolved_ask.notation == "N"
    assert resolved_feedback.name == "custom_feedback"
    assert resolved_feedback.label == "Custom feedback"
    assert resolved_feedback.notation == r"$N$"
    # every declared reference is gone and every bound component is attached
    assert resolved_ask._refs == ()
    assert resolved_feedback._refs == ()
    holding_ask = AskStage(resolved_ask._algorithm, n_offspring=2, cbmanager=None)
    assert resolved_ask.contract() == holding_ask.contract()
    assert resolved_ask._state_reads == holding_ask._state_reads
    assert resolved.find("custom_ask") is resolved_ask
    assert resolved.find("custom_feedback") is resolved_feedback
    replacement = _ProbedAsk(ComponentRef("proposer"), n_offspring=1)
    replacement.name = "custom_ask"
    resolved.replace("custom_ask", replacement)
    replaced_ask = resolved.find("custom_ask")
    assert replaced_ask is not None
    assert cast(Any, replaced_ask)._n_offspring == 1
    assert isinstance(replaced_ask, _ProbedAsk)


def test_surrogate_only_loop_rejects_a_missing_component_and_reference() -> None:
    with pytest.raises(ValidationError, match="algorithm"):
        SurrogateOnlyLoopStage(
            cast(Any, None),
            ComponentRef("fitter"),
            2,
            acquisition=ComponentRef("acquisition"),
        )


# ---------------------------------------------------------------------------
# Run-level acceptance
# ---------------------------------------------------------------------------


N_INIT, POPULATION, N_GEN = 6, 4, 6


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
        (lambda: AskStage(cast(Any, None)), "AskStage requires an algorithm"),
        (lambda: TellStage(cast(Any, None)), "TellStage requires an algorithm"),
        (
            lambda: SurrogatePredictStage(cast(Any, None)),
            "SurrogatePredictStage requires a surrogate manager",
        ),
        (
            lambda: SurrogateFitStage(cast(Any, None)),
            "SurrogateFitStage requires a surrogate manager",
        ),
        (
            lambda: AcquisitionStage(cast(Any, None)),
            "AcquisitionStage requires an acquisition function",
        ),
        (
            lambda: EvaluationSubmitStage(cast(Any, None)),
            "EvaluationSubmitStage requires an evaluator",
        ),
        (
            lambda: EvaluationCollectStage(cast(Any, None)),
            "EvaluationCollectStage requires an evaluator",
        ),
        (
            lambda: EvaluationAcknowledgeStage(cast(Any, None)),
            "EvaluationAcknowledgeStage requires an evaluator",
        ),
        (
            lambda: TrueEvaluationStage(cast(Any, None)),
            "TrueEvaluationStage requires an evaluator",
        ),
        (
            lambda: SurrogateOnlyLoopStage(
                ComponentRef("proposer"),
                cast(Any, None),
                1,
                acquisition=ComponentRef("acquisition"),
            ),
            "SurrogateOnlyLoopStage requires sm",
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
            lambda cb: AskStage(ComponentRef("proposer"), cbmanager=cb),
            "AskStage",
        ),
        (
            lambda cb: SurrogatePredictStage(ComponentRef("predictor"), cbmanager=cb),
            "SurrogatePredictStage",
        ),
        (
            lambda cb: SurrogateFitStage(ComponentRef("fitter"), cbmanager=cb),
            "SurrogateFitStage",
        ),
        (
            lambda cb: AcquisitionStage(ComponentRef("acquisition"), cbmanager=cb),
            "AcquisitionStage",
        ),
        (
            lambda cb: EvaluationAcknowledgeStage(
                ComponentRef("evaluator"), cbmanager=cb
            ),
            "EvaluationAcknowledgeStage",
        ),
        (
            lambda cb: TrueEvaluationStage(ComponentRef("evaluator"), cbmanager=cb),
            "TrueEvaluationStage",
        ),
        (
            lambda cb: SurrogateOnlyLoopStage(
                ComponentRef("proposer"),
                ComponentRef("predictor"),
                1,
                cb,
                acquisition=ComponentRef("acquisition"),
            ),
            "SurrogateOnlyLoopStage",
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

    declaration = Pipeline([AskStage(ComponentRef("proposer"))])

    with pytest.raises(
        ValidationError,
        match=r"^AskStage needs a component for role 'proposer' from slot 'algorithm'",
    ):
        resolve_declaration(declaration, {"algorithm": None})


def test_stage_recording_references_without_resolution_support_fails() -> None:
    from saealib.strategies._declaration import resolve_declaration

    class _Unresolvable(_MarkerStage):
        _refs = (("_component", ComponentRef("proposer")),)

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
    declared_ask = AskStage(ComponentRef("proposer"))
    declaration = Pipeline(
        [
            Loop(Pipeline([declared_ask], name="ask"), until=condition, name="loop"),
            Branch(
                condition,
                then=Pipeline([TellStage(ComponentRef("feedback_consumer"))]),
                else_=Pipeline([TellStage(ComponentRef("feedback_consumer"))]),
                name="branch",
            ),
        ],
        name="declared",
    )
    algorithm = _genetic_algorithm()

    resolved = cast(Any, resolve_declaration(declaration, {"algorithm": algorithm}))
    loop, branch = resolved.steps

    assert loop.name == "loop" and loop.until is condition
    assert loop.body.steps[0]._algorithm is algorithm
    assert branch.name == "branch" and branch.condition is condition
    assert branch.then.steps[0]._algorithm is algorithm
    assert branch.else_.steps[0]._algorithm is algorithm
    assert declared_ask._algorithm is None


def test_resolution_copies_dict_and_set_attributes_of_a_declared_stage() -> None:
    from saealib.strategies._declaration import resolve_declaration

    marker = object()
    declared = AskStage(ComponentRef("proposer"))
    cast(Any, declared).options = {"limit": [1, 2], "marker": marker}
    cast(Any, declared).tags = {"a", "b"}

    resolved = cast(
        Any,
        resolve_declaration(Pipeline([declared]), {"algorithm": _genetic_algorithm()}),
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
