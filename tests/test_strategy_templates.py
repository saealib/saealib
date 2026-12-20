"""Behavioral checks for surrogate-assisted flow declarations."""

from __future__ import annotations

import pytest

from saealib import (
    IndividualBasedStrategy,
    PreSelectionStrategy,
)
from saealib.context import OptimizationState
from saealib.core.contracts import StateContract
from saealib.exceptions import ValidationError
from saealib.pipeline import (
    Branch,
    ComponentRef,
    Condition,
    Loop,
    Pipeline,
    Repeat,
    Stage,
)
from saealib.policies.evaluation import (
    RatioEvaluation,
)
from saealib.registry import build, to_spec
from saealib.stages import (
    AskStage,
    CountGenerationStage,
    EvaluationPlanStage,
)
from saealib.strategies import (
    DirectStrategy,
    GenerationBasedStrategy,
    SteadyStateStrategy,
    TemplateStrategy,
)


class DeclarationCondition(Condition):
    def __init__(self, threshold: int = 1) -> None:
        self.threshold = threshold

    def contract(self):
        return StateContract()

    def evaluate(self, view) -> bool:
        return False


class LambdaCondition(Condition):
    def __init__(self, predicate=None) -> None:
        self.predicate = predicate or (lambda value: value)

    def contract(self):
        return StateContract()

    def evaluate(self, view) -> bool:
        return bool(self.predicate(view))


class DeclarationStage(Stage):
    def __init__(self, marker: str) -> None:
        super().__init__()
        self.marker = marker

    def execute(self, state: OptimizationState) -> OptimizationState:
        return state


class DeclarationTemplateSubclass(TemplateStrategy):
    def __init__(self, pipeline, marker="default"):
        self.marker = marker
        super().__init__(pipeline)


class InheritedDeclarationTemplate(TemplateStrategy):
    pass


@pytest.mark.parametrize(
    "strategy",
    [
        DirectStrategy(),
        GenerationBasedStrategy(1),
        IndividualBasedStrategy(0.4),
        PreSelectionStrategy(7, 3),
        SteadyStateStrategy(),
    ],
)
def test_strategy_specs_round_trip(strategy):
    rebuilt = build(to_spec(strategy))
    assert type(rebuilt) is type(strategy)
    if isinstance(strategy, IndividualBasedStrategy):
        assert rebuilt.evaluation_ratio == strategy.evaluation_ratio
    elif isinstance(strategy, PreSelectionStrategy):
        assert rebuilt.n_candidates == strategy.n_candidates
        assert rebuilt.n_select == strategy.n_select
    assert to_spec(rebuilt) == to_spec(strategy)


def test_template_strategy_subclass_overriding_pipeline_requires_registry_spec():
    original = DeclarationTemplateSubclass(
        Pipeline([CountGenerationStage()]), marker="preserved"
    )

    with pytest.raises(ValidationError, match=r"pipeline.*_registry_spec"):
        to_spec(original)


def test_template_strategy_subclass_inheriting_init_keeps_declaration():
    original = InheritedDeclarationTemplate(Pipeline([CountGenerationStage()]))

    spec = to_spec(original)
    rebuilt = build(spec)

    assert type(rebuilt) is InheritedDeclarationTemplate
    assert isinstance(rebuilt.declaration, Pipeline)
    assert isinstance(rebuilt.declaration.stages[0], CountGenerationStage)
    assert to_spec(rebuilt) == spec == to_spec(original)


def test_declaration_spec_preserves_controls_components_and_references():
    reference = ComponentRef("proposer", "algorithm")
    declaration = Pipeline(
        [
            AskStage(reference),
            EvaluationPlanStage(RatioEvaluation(0.5, sanitize_nonfinite=True)),
            Branch(
                DeclarationCondition(2),
                then=Pipeline([Repeat(DeclarationStage("then"), 2)]),
                else_=DeclarationStage("else"),
                name="choice",
            ),
            Loop(DeclarationStage("loop"), until=DeclarationCondition(3)),
            Pipeline([DeclarationStage("nested")]),
        ],
        name="declared",
    )
    strategy = TemplateStrategy(declaration)
    spec = to_spec(strategy)
    restored = build(spec)
    assert isinstance(restored, TemplateStrategy)
    assert isinstance(restored.declaration, Pipeline)
    assert isinstance(restored.declaration.stages[0], AskStage)
    assert restored.declaration.stages[0]._refs == (("_algorithm", reference),)
    assert isinstance(restored.declaration.stages[1]._planner, RatioEvaluation)
    assert isinstance(restored.declaration.stages[2], Branch)
    assert isinstance(restored.declaration.stages[2].then, Pipeline)
    assert isinstance(restored.declaration.stages[2].then.stages[0], Repeat)
    assert restored.declaration.stages[2].name == "choice"
    assert restored.declaration.stages[2].condition.threshold == 2
    assert restored.declaration.stages[2].then.stages[0].count == 2
    assert restored.declaration.stages[2].then.stages[0].body.marker == "then"
    assert isinstance(restored.declaration.stages[3], Loop)
    assert restored.declaration.stages[3].until.threshold == 3
    assert isinstance(restored.declaration.stages[4], Pipeline)
    assert restored.declaration.stages[4].stages[0].marker == "nested"
    assert to_spec(restored) == spec
    assert to_spec(strategy) == spec


def test_declaration_spec_rejects_local_stage_with_location():
    class LocalStage(Stage):
        def execute(self, state: OptimizationState) -> OptimizationState:
            return state

    with pytest.raises(ValidationError, match=r"declaration.*stages"):
        to_spec(TemplateStrategy(Pipeline([LocalStage()])))


def test_declaration_spec_rejects_condition_closure_with_location():
    with pytest.raises(ValidationError, match=r"declaration.*condition.*predicate"):
        to_spec(
            TemplateStrategy(
                Pipeline([Branch(LambdaCondition(), then=DeclarationStage("then"))])
            )
        )


_PIPELINE_REPLACEMENT_CASES = [
    (DirectStrategy, "count_generation"),
    (lambda: GenerationBasedStrategy(1), "surrogate_fit"),
    (lambda: IndividualBasedStrategy(0.5), "count_generation"),
    (lambda: PreSelectionStrategy(5, 2), "count_generation"),
    (SteadyStateStrategy, "count_generation"),
]
