"""Preparation checks for requirements and declaration vocabularies."""

from __future__ import annotations

from typing import Any, ClassVar

import pytest
from test_generation_based_runtime import _gb
from test_individual_based_runtime import _ga, _ib, _manager, _problem
from test_pre_selection_runtime import _ps
from test_preparation_component_checks import _diagnostics_for, _IndependentEvaluator
from test_preparation_diagnostics import _root

from saealib import CrossoverBLXAlpha, MutationUniform
from saealib.acquisition import MeanPrediction
from saealib.component.base import Component
from saealib.component.position import Position
from saealib.core.contracts import AssumptionSet
from saealib.diagnostics import ContractPath, Severity
from saealib.execution.driving import OptimizationStrategy
from saealib.execution.evaluator import SerialEvaluator
from saealib.execution.preparation import (
    preparation_diagnostics,
    validate_preparation,
)
from saealib.policies.evaluation import (
    FidelityEvaluation,
    RatioEvaluation,
    RepeatedEvaluation,
    TopKEvaluation,
    _EvaluationPlannerComponent,
)
from saealib.policies.feedback import (
    ComparatorWorstFallback,
    FeedbackBuilder,
    NoFeedback,
    PredictedFeedback,
)
from saealib.strategies.direct import _direct_component
from saealib.surrogate.rbf import RBFSurrogate
from saealib.surrogate.rbf_kernels import GaussianKernel
from saealib.wrappers import _PostCrossover, _PostFitSurrogate, _PostMutation

_CODES = (
    "missing_surrogate_manager",
    "missing_acquisition",
    "cannot_verify_component_requirement",
    "unresolved_input",
    "unknown_runtime_capability",
    "unknown_assumption_key",
)


def _direct(problem: Any, **options: Any) -> Any:
    return _direct_component(
        n_offspring=3,
        algorithm=_ga(problem),
        **options,
    )


def _with_extra(problem: Any, extra: Component) -> Any:
    strategy = _direct(problem)
    strategy.extra = extra
    return _root(strategy)


def _diagnostic_tuples(root: Any, problem: Any) -> list[tuple[str, str, str]]:
    _, diagnostics = preparation_diagnostics(root, problem)
    return [(item.code, item.severity.value, str(item.path)) for item in diagnostics]


class _RequiringStrategy(OptimizationStrategy):
    requires_surrogate = True


class _UnreadableStrategy(OptimizationStrategy):
    @property
    def requires_surrogate(self):
        raise RuntimeError("requirement lookup failed")


class _UndeclaredPlanner(_EvaluationPlannerComponent):
    """A planner component that declares no score requirement."""


class _UndeclaredFeedback(FeedbackBuilder):
    def build(
        self,
        candidates,
        prediction,
        evaluation,
        evaluated_indices,
        problem=None,
        *,
        population,
        comparator,
    ):
        raise NotImplementedError


class _UnknownDeclarations(Component):
    _assumptions = AssumptionSet(
        {"unknown.assumption": True, "evaluation.deterministc": True}
    )
    _required_runtime_capabilities = ("missing_capability", "partial_feedbak")
    _offered_runtime_capabilities = ("unregistered_capability",)


class _KnownDeclarations(Component):
    _assumptions: ClassVar[dict[str, bool]] = {"evaluation.deterministic": False}
    _offered_runtime_capabilities = ("partial_feedback",)


class _DeclaringCrossover(CrossoverBLXAlpha):
    _assumptions: ClassVar[dict[str, bool]] = {"wrapper.assumption": True}
    _required_runtime_capabilities = ("wrapper_capability",)
    _offered_runtime_capabilities = ("wrapper_offered_capability",)


class _DeclaringMutation(MutationUniform):
    _assumptions: ClassVar[dict[str, bool]] = {"wrapper.assumption": True}
    _required_runtime_capabilities = ("wrapper_capability",)
    _offered_runtime_capabilities = ("wrapper_offered_capability",)


class _DeclaringSurrogate(RBFSurrogate):
    _assumptions: ClassVar[dict[str, bool]] = {"wrapper.assumption": True}
    _required_runtime_capabilities = ("wrapper_capability",)
    _offered_runtime_capabilities = ("wrapper_offered_capability",)


class _RequiringMutation(MutationUniform):
    _required_runtime_capabilities = ("partial_feedback",)


class _InstanceRequiredChildrenStrategy(OptimizationStrategy):
    requires_surrogate = False

    def __init__(self) -> None:
        self._required_children = ("algorithm",)


class _MalformedRequiredChildrenStrategy(OptimizationStrategy):
    requires_surrogate = False
    _required_children = 123


class _MalformedRequiredChildrenEntryStrategy(OptimizationStrategy):
    requires_surrogate = False
    _required_children = ("algorithm", 1)


class _UnreadableAssumptions(Component):
    @property
    def _assumptions(self):
        raise RuntimeError("assumption lookup failed")


class _MalformedAssumptions(Component):
    _assumptions = ("unknown.key",)


class _UnreadableRequiredCapabilities(Component):
    @property
    def _required_runtime_capabilities(self):
        raise RuntimeError("required capability lookup failed")


class _MalformedRequiredCapabilities(Component):
    _required_runtime_capabilities = 12345


class _MalformedOfferedCapabilities(Component):
    _offered_runtime_capabilities = ("partial_feedback", 3)


class _UnreadableOfferedCapabilities(Component):
    @property
    def _offered_runtime_capabilities(self):
        raise RuntimeError("offered capability lookup failed")


def test_builtin_roots_have_no_requirement_or_vocabulary_diagnostics() -> None:
    problem = _problem()
    roots = (
        _root(_direct(problem)),
        _root(_direct(problem, feedback_builder=NoFeedback())),
        _root(
            _direct(
                problem,
                evaluation_planner=RepeatedEvaluation(2)._for_driver(),
            )
        ),
        _root(
            _direct(
                problem,
                evaluation_planner=FidelityEvaluation(0)._for_driver(),
            )
        ),
        _root(_ib(problem)),
        _root(_ps(problem)),
        _root(_gb(problem, gen_ctrl=0, manager=None, acquisition=None)),
        _root(_gb(problem)),
    )
    for root in roots:
        _, diagnostics = preparation_diagnostics(root, problem)
        assert [item for item in diagnostics if item.code in _CODES] == []
        assert validate_preparation(root, problem) == []


def test_builtin_and_wrapped_roots_keep_their_full_diagnostic_lists() -> None:
    problem = _problem()
    root_warnings = [("uninferable_attribute", "warning", "")] * 3
    termination = [("uninferable_attribute", "warning", "termination")]
    surrogate_warnings = [
        ("uninferable_attribute", "warning", "strategy.surrogate_manager.surrogate")
    ] * 6
    feature_info = (
        "feature_encoder_default_selected",
        "info",
        "strategy.feature_encoder",
    )
    planner_info = (
        "component_binding_selected",
        "info",
        "strategy.evaluation_planner",
    )
    feedback_info = (
        "component_binding_selected",
        "info",
        "strategy.feedback_builder",
    )
    direct_expected = [*root_warnings, planner_info, feedback_info, *termination]
    explicit_planner_expected = [*root_warnings, feedback_info, *termination]
    explicit_feedback_expected = [*root_warnings, planner_info, *termination]
    feature_expected = [
        *root_warnings,
        planner_info,
        feedback_info,
        *surrogate_warnings,
        *termination,
        feature_info,
    ]
    extra = "strategy.extra"
    extra_warnings = [("uninferable_attribute", "warning", extra)]
    inner_warnings = [("uninferable_attribute", "warning", f"{extra}.inner")] * 6
    wrapped_crossover = _PostCrossover(CrossoverBLXAlpha(prob=1.0, alpha=0.4))
    wrapped_mutation = _PostMutation(MutationUniform(prob=0.5, prob_var=0.4))
    wrapped_surrogate = _PostFitSurrogate(RBFSurrogate(GaussianKernel()))
    cases = (
        (_root(_direct(problem)), direct_expected),
        (
            _root(_direct(problem, feedback_builder=NoFeedback())),
            explicit_feedback_expected,
        ),
        (
            _root(
                _direct(
                    problem,
                    evaluation_planner=RepeatedEvaluation(2)._for_driver(),
                )
            ),
            explicit_planner_expected,
        ),
        (
            _root(
                _direct(
                    problem,
                    evaluation_planner=FidelityEvaluation(0)._for_driver(),
                )
            ),
            explicit_planner_expected,
        ),
        (_root(_ib(problem)), feature_expected),
        (_root(_ps(problem)), feature_expected),
        (
            _root(_gb(problem, gen_ctrl=0, manager=None, acquisition=None)),
            direct_expected,
        ),
        (_root(_gb(problem)), feature_expected),
        (
            _root(_direct(problem, feedback_builder=ComparatorWorstFallback())),
            explicit_feedback_expected,
        ),
        (
            _with_extra(problem, wrapped_crossover),
            [
                *root_warnings,
                planner_info,
                *(extra_warnings * 3),
                feedback_info,
                *termination,
            ],
        ),
        (
            _with_extra(problem, wrapped_mutation),
            [
                *root_warnings,
                planner_info,
                *(extra_warnings * 2),
                feedback_info,
                *termination,
            ],
        ),
        (
            _with_extra(problem, wrapped_surrogate),
            [
                *root_warnings,
                planner_info,
                *extra_warnings,
                *inner_warnings,
                feedback_info,
                *termination,
            ],
        ),
    )
    for root, expected in cases:
        assert _diagnostic_tuples(root, problem) == expected


def test_missing_surrogate_manager_is_an_error_and_valid_root_has_none() -> None:
    problem = _problem()
    strategy = _RequiringStrategy()
    strategy.acquisition = MeanPrediction()
    root = _root(strategy)

    missing = _diagnostics_for(root, problem, "missing_surrogate_manager")
    assert len(missing) == 1
    diagnostic = missing[0]
    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.path == Position.parse("strategy.surrogate_manager")
    assert "_RequiringStrategy requires a surrogate manager" in diagnostic.message
    assert validate_preparation(root, problem) == [str(diagnostic)]

    valid_strategy = _RequiringStrategy()
    valid_strategy.acquisition = MeanPrediction()
    valid_strategy.surrogate_manager = _manager()
    valid_root = _root(valid_strategy)
    assert _diagnostics_for(valid_root, problem, "missing_surrogate_manager") == []
    assert validate_preparation(valid_root, problem) == []


def test_missing_acquisition_is_an_error_and_valid_root_has_none() -> None:
    problem = _problem()
    strategy = _RequiringStrategy()
    strategy.surrogate_manager = _manager()
    root = _root(strategy)

    missing = _diagnostics_for(root, problem, "missing_acquisition")
    assert len(missing) == 1
    diagnostic = missing[0]
    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.path == Position.parse("strategy.acquisition")
    assert "_RequiringStrategy requires an acquisition" in diagnostic.message
    assert validate_preparation(root, problem) == [str(diagnostic)]

    valid_strategy = _RequiringStrategy()
    valid_strategy.surrogate_manager = _manager()
    valid_strategy.acquisition = MeanPrediction()
    valid_root = _root(valid_strategy)
    assert _diagnostics_for(valid_root, problem, "missing_acquisition") == []
    assert validate_preparation(valid_root, problem) == []


def test_required_child_errors_take_precedence_over_requirement_errors() -> None:
    problem = _problem()
    strategy = _ib(problem)
    strategy.surrogate_manager = None
    strategy.acquisition = None
    root = _root(strategy)

    assert _diagnostics_for(root, problem, "missing_surrogate_manager") == []
    assert _diagnostics_for(root, problem, "missing_acquisition") == []
    assert _diagnostics_for(root, problem, "unresolved_input") == []
    required = _diagnostics_for(root, problem, "missing_required_component")
    assert [item.path for item in required] == [
        Position.parse("strategy.acquisition"),
        Position.parse("strategy.surrogate_manager"),
    ]
    assert validate_preparation(root, problem) == [str(item) for item in required]

    predicted = _ib(problem, feedback_builder=PredictedFeedback())
    predicted.surrogate_manager = None
    predicted_root = _root(predicted)
    assert _diagnostics_for(predicted_root, problem, "unresolved_input") == []
    required = _diagnostics_for(predicted_root, problem, "missing_required_component")
    assert [item.path for item in required] == [
        Position.parse("strategy.surrogate_manager")
    ]
    assert validate_preparation(predicted_root, problem) == [
        str(item) for item in required
    ]


def test_generation_based_requirement_follows_gen_ctrl_and_children() -> None:
    problem = _problem()
    bare = _root(_gb(problem, gen_ctrl=0, manager=None, acquisition=None))
    assert _diagnostics_for(bare, problem, "missing_surrogate_manager") == []
    assert _diagnostics_for(bare, problem, "missing_acquisition") == []
    assert validate_preparation(bare, problem) == []

    without_manager = _gb(problem)
    without_manager.surrogate_manager = None
    manager_root = _root(without_manager)
    missing_manager = _diagnostics_for(
        manager_root, problem, "missing_surrogate_manager"
    )
    assert len(missing_manager) == 1
    assert missing_manager[0].severity is Severity.ERROR
    assert missing_manager[0].path == Position.parse("strategy.surrogate_manager")
    assert validate_preparation(manager_root, problem) == [str(missing_manager[0])]

    without_acquisition = _gb(problem)
    without_acquisition.acquisition = None
    acquisition_root = _root(without_acquisition)
    missing_acquisition = _diagnostics_for(
        acquisition_root, problem, "missing_acquisition"
    )
    assert len(missing_acquisition) == 1
    assert missing_acquisition[0].severity is Severity.ERROR
    assert missing_acquisition[0].path == Position.parse("strategy.acquisition")
    assert validate_preparation(acquisition_root, problem) == [
        str(missing_acquisition[0])
    ]


@pytest.mark.parametrize(
    "strategy",
    (
        OptimizationStrategy(),
        _UnreadableStrategy(),
    ),
    ids=("undeclared", "unreadable"),
)
def test_cannot_verify_strategy_requirement_is_a_warning(strategy: Any) -> None:
    problem = _problem()
    root = _root(strategy)

    warnings = _diagnostics_for(root, problem, "cannot_verify_component_requirement")
    assert len(warnings) == 1
    diagnostic = warnings[0]
    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.path == Position.parse("strategy")
    if isinstance(strategy, _UnreadableStrategy):
        assert "RuntimeError: requirement lookup failed" in diagnostic.message
    else:
        assert "does not declare requires_surrogate" in diagnostic.message
    assert validate_preparation(root, problem) == []

    valid_root = _root(_direct(problem))
    assert (
        _diagnostics_for(valid_root, problem, "cannot_verify_component_requirement")
        == []
    )
    assert validate_preparation(valid_root, problem) == []


def test_cannot_verify_evaluator_lifecycle_is_a_warning() -> None:
    problem = _problem()
    root = _root(_direct(problem))

    warnings = _diagnostics_for(
        root,
        problem,
        "cannot_verify_component_requirement",
        evaluator=_IndependentEvaluator(),
    )
    assert len(warnings) == 1
    diagnostic = warnings[0]
    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.path == ContractPath(components=("evaluator",))
    assert "lifecycle consistency" in diagnostic.message
    assert validate_preparation(root, problem, evaluator=_IndependentEvaluator()) == []
    assert (
        _diagnostics_for(
            root,
            problem,
            "cannot_verify_component_requirement",
            evaluator=SerialEvaluator(),
        )
        == []
    )

    calls: list[str] = []

    class _CountingEvaluator:
        def has_partial_lifecycle_override(self) -> bool:
            calls.append("checked")
            return False

    preparation_diagnostics(root, problem, evaluator=_CountingEvaluator())
    assert calls == ["checked"]


def test_undeclared_planner_and_feedback_requirements_are_warnings() -> None:
    problem = _problem()
    planner_strategy = _direct(problem, evaluation_planner=_UndeclaredPlanner())
    planner_root = _root(planner_strategy)
    planner_warnings = _diagnostics_for(
        planner_root, problem, "cannot_verify_component_requirement"
    )
    assert len(planner_warnings) == 1
    assert planner_warnings[0].severity is Severity.WARNING
    assert planner_warnings[0].path == Position.parse("strategy.evaluation_planner")
    assert "_requires_acquisition_scores" in planner_warnings[0].message
    assert validate_preparation(planner_root, problem) == []

    feedback_strategy = _direct(problem, feedback_builder=_UndeclaredFeedback())
    feedback_root = _root(feedback_strategy)
    feedback_warnings = _diagnostics_for(
        feedback_root, problem, "cannot_verify_component_requirement"
    )
    assert len(feedback_warnings) == 1
    assert feedback_warnings[0].severity is Severity.WARNING
    assert feedback_warnings[0].path == Position.parse("strategy.feedback_builder")
    assert "_requires_predictions" in feedback_warnings[0].message
    assert validate_preparation(feedback_root, problem) == []

    assert (
        _diagnostics_for(
            _root(_direct(problem)),
            problem,
            "cannot_verify_component_requirement",
        )
        == []
    )


@pytest.mark.parametrize(
    "planner",
    (
        RatioEvaluation(0.5)._for_driver(),
        TopKEvaluation(2)._for_driver(),
    ),
    ids=("ratio", "top-k"),
)
def test_unresolved_input_for_planner_without_acquisition_producer(
    planner: Any,
) -> None:
    problem = _problem()
    strategy = _direct(problem, evaluation_planner=planner)
    root = _root(strategy)

    unresolved = _diagnostics_for(root, problem, "unresolved_input")
    assert len(unresolved) == 1
    diagnostic = unresolved[0]
    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.path == Position.parse("strategy.evaluation_planner")
    assert "requires acquisition scores" in diagnostic.message
    assert "no score-producing component" in diagnostic.message
    assert validate_preparation(root, problem) == [str(diagnostic)]

    valid_strategy = _direct(problem, evaluation_planner=planner)
    valid_strategy.acquisition = MeanPrediction()
    valid_root = _root(valid_strategy)
    assert _diagnostics_for(valid_root, problem, "unresolved_input") == []
    assert validate_preparation(valid_root, problem) == []


@pytest.mark.parametrize(
    "planner",
    (
        RepeatedEvaluation(2)._for_driver(),
        FidelityEvaluation(0)._for_driver(),
    ),
    ids=("repeated", "fidelity"),
)
def test_planners_without_score_requirement_need_no_acquisition(planner: Any) -> None:
    problem = _problem()
    root = _root(_direct(problem, evaluation_planner=planner))
    assert _diagnostics_for(root, problem, "cannot_verify_component_requirement") == []
    assert _diagnostics_for(root, problem, "unresolved_input") == []
    assert validate_preparation(root, problem) == []


@pytest.mark.parametrize(
    "builder",
    (
        PredictedFeedback(),
        ComparatorWorstFallback(PredictedFeedback()),
    ),
    ids=("predicted", "wrapped"),
)
def test_unresolved_input_for_feedback_without_prediction_producer(
    builder: Any,
) -> None:
    problem = _problem()
    root = _root(_direct(problem, feedback_builder=builder))

    unresolved = _diagnostics_for(root, problem, "unresolved_input")
    assert len(unresolved) == 1
    diagnostic = unresolved[0]
    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.path == Position.parse("strategy.feedback_builder")
    assert "requires objective predictions" in diagnostic.message
    assert "no prediction-producing component" in diagnostic.message
    assert validate_preparation(root, problem) == [str(diagnostic)]

    valid_root = _root(_ib(problem, feedback_builder=builder))
    assert _diagnostics_for(valid_root, problem, "unresolved_input") == []
    assert validate_preparation(valid_root, problem) == []


@pytest.mark.parametrize(
    ("code", "count", "fragment", "near_miss"),
    (
        (
            "unknown_runtime_capability",
            3,
            "missing_capability",
            "partial_feedbak",
        ),
        (
            "unknown_assumption_key",
            2,
            "unknown.assumption",
            "evaluation.deterministc",
        ),
    ),
    ids=("runtime-capability", "assumption-key"),
)
def test_unknown_declaration_vocabulary_is_a_warning(
    code: str, count: int, fragment: str, near_miss: str
) -> None:
    problem = _problem()
    root = _with_extra(problem, _UnknownDeclarations())

    warnings = _diagnostics_for(root, problem, code)
    assert len(warnings) == count
    assert {item.severity for item in warnings} == {Severity.WARNING}
    assert {item.path for item in warnings} == {Position.parse("strategy.extra")}
    messages = " ".join(item.message for item in warnings)
    assert fragment in messages
    assert "not registered" in messages
    assert f"Registered names similar to {near_miss!r}" in messages
    assert validate_preparation(root, problem) == []

    valid_root = _with_extra(problem, _KnownDeclarations())
    assert _diagnostics_for(valid_root, problem, code) == []
    assert validate_preparation(valid_root, problem) == []


@pytest.mark.parametrize(
    "wrapper",
    (
        _PostCrossover(_DeclaringCrossover(prob=1.0, alpha=0.4)),
        _PostMutation(_DeclaringMutation(prob=0.5, prob_var=0.4)),
        _PostFitSurrogate(_DeclaringSurrogate(GaussianKernel())),
    ),
    ids=("crossover", "mutation", "surrogate"),
)
def test_wrapper_declarations_report_once_at_wrapper_position(wrapper: Any) -> None:
    problem = _problem()
    root = _with_extra(problem, wrapper)
    extra = Position.parse("strategy.extra")

    warnings = _diagnostics_for(root, problem, "unknown_assumption_key")
    assert {item.path for item in warnings} == {extra}
    capability_warnings = _diagnostics_for(root, problem, "unknown_runtime_capability")
    assert {item.path for item in capability_warnings} == {extra}
    wrapper_messages = " ".join(
        item.message for item in capability_warnings if item.path == extra
    )
    assert "wrapper_capability" in wrapper_messages
    assert "wrapper_offered_capability" in wrapper_messages
    assert validate_preparation(root, problem) == []

    if isinstance(wrapper, _PostCrossover):
        valid_wrapper = _PostCrossover(CrossoverBLXAlpha(prob=1.0, alpha=0.4))
    elif isinstance(wrapper, _PostMutation):
        valid_wrapper = _PostMutation(MutationUniform(prob=0.5, prob_var=0.4))
    else:
        valid_wrapper = _PostFitSurrogate(RBFSurrogate(GaussianKernel()))
    valid_strategy = _direct(problem)
    valid_strategy.extra = valid_wrapper
    valid_root = _root(valid_strategy)
    assert _diagnostics_for(valid_root, problem, "unknown_assumption_key") == []
    assert _diagnostics_for(valid_root, problem, "unknown_runtime_capability") == []
    assert validate_preparation(valid_root, problem) == []


def test_wrapped_runtime_capability_requirement_reports_once_at_wrapper() -> None:
    problem = _problem()
    wrapper = _PostMutation(_RequiringMutation(prob=0.5, prob_var=0.4))
    root = _with_extra(problem, wrapper)

    diagnostics = _diagnostics_for(root, problem, "missing_runtime_capability")
    assert len(diagnostics) == 1
    diagnostic = diagnostics[0]
    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.path == Position.parse("strategy.extra")
    assert validate_preparation(root, problem) == [str(diagnostic)]


def test_required_children_declared_on_instance_are_checked() -> None:
    problem = _problem()
    root = _root(_InstanceRequiredChildrenStrategy())

    missing = _diagnostics_for(root, problem, "missing_required_component")
    assert len(missing) == 1
    assert missing[0].severity is Severity.ERROR
    assert missing[0].path == Position.parse("strategy.algorithm")
    assert validate_preparation(root, problem) == [str(missing[0])]


@pytest.mark.parametrize(
    "strategy",
    (_MalformedRequiredChildrenStrategy(), _MalformedRequiredChildrenEntryStrategy()),
    ids=("not-iterable", "non-string-entry"),
)
def test_malformed_required_children_is_a_warning(strategy: Any) -> None:
    problem = _problem()
    root = _root(strategy)

    warnings = _diagnostics_for(root, problem, "cannot_verify_component_requirement")
    assert len(warnings) == 1
    diagnostic = warnings[0]
    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.path == Position.parse("strategy")
    assert "_required_children" in diagnostic.message
    assert validate_preparation(root, problem) == []


@pytest.mark.parametrize(
    ("component", "reason"),
    (
        (
            _UnreadableAssumptions(),
            "RuntimeError: assumption lookup failed",
        ),
        (
            _MalformedAssumptions(),
            "_assumptions is not a mapping, but tuple",
        ),
        (
            _UnreadableRequiredCapabilities(),
            "RuntimeError: required capability lookup failed",
        ),
        (
            _MalformedRequiredCapabilities(),
            "_required_runtime_capabilities is not a sequence of strings, but int",
        ),
        (
            _MalformedOfferedCapabilities(),
            "_offered_runtime_capabilities contains a non-string entry",
        ),
        (
            _UnreadableOfferedCapabilities(),
            "RuntimeError: offered capability lookup failed",
        ),
    ),
    ids=(
        "unreadable-assumptions",
        "malformed-assumptions",
        "unreadable-required-capabilities",
        "malformed-required-capabilities",
        "malformed-offered-capabilities",
        "unreadable-offered-capabilities",
    ),
)
def test_malformed_declarations_are_warnings(component: Component, reason: str) -> None:
    problem = _problem()
    root = _with_extra(problem, component)

    warnings = _diagnostics_for(root, problem, "cannot_verify_component_requirement")
    assert len(warnings) == 1
    diagnostic = warnings[0]
    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.path == Position.parse("strategy.extra")
    assert reason in diagnostic.message
    assert validate_preparation(root, problem) == []


def test_wrong_role_strategy_slot_suppresses_missing_requirement_error() -> None:
    problem = _problem()
    strategy = _gb(problem)
    strategy.surrogate_manager = MeanPrediction()
    root = _root(strategy)

    protocols = _diagnostics_for(root, problem, "component_protocol_mismatch")
    assert len(protocols) == 1
    assert _diagnostics_for(root, problem, "missing_surrogate_manager") == []
    assert validate_preparation(root, problem) == [str(protocols[0])]


def test_missing_surrogate_manager_suppresses_feedback_unresolved_input() -> None:
    problem = _problem()
    strategy = _gb(problem, feedback_builder=PredictedFeedback())
    strategy.surrogate_manager = None
    root = _root(strategy)

    missing = _diagnostics_for(root, problem, "missing_surrogate_manager")
    assert len(missing) == 1
    assert _diagnostics_for(root, problem, "unresolved_input") == []
    assert validate_preparation(root, problem) == [str(missing[0])]


def test_missing_acquisition_suppresses_planner_unresolved_input() -> None:
    problem = _problem()
    strategy = _gb(problem, evaluation_planner=TopKEvaluation(2)._for_driver())
    strategy.acquisition = None
    root = _root(strategy)

    missing = _diagnostics_for(root, problem, "missing_acquisition")
    assert len(missing) == 1
    assert _diagnostics_for(root, problem, "unresolved_input") == []
    assert validate_preparation(root, problem) == [str(missing[0])]
