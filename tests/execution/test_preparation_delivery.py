"""Preparation diagnostics for feedback delivery and runtime capabilities."""

from __future__ import annotations

from typing import Any

import pytest
from _support.component_fixtures import PartialFeedbackRequiringAlgorithm
from _support.evaluation_plans import FidelityPlanPlanner
from _support.problems import optional_constraint_sphere_problem
from _support.strategy_builders import (
    baseline_ga,
    diagnostics_for_code,
    diagnostics_root,
    strategy_of_kind,
)

from saealib.algorithm.base import Algorithm
from saealib.algorithm.pymoo_algorithm import PymooAlgorithm
from saealib.component.base import Component
from saealib.component.position import Position
from saealib.diagnostics import Severity
from saealib.evaluation_planner import (
    EvaluationPlanner,
    RepeatedEvaluation,
)
from saealib.execution.preparation import preparation_diagnostics, validate_preparation
from saealib.strategy import OptimizationStrategy
from saealib.strategy.direct import DirectStrategy
from saealib.surrogate import PostFitSurrogate, RBFSurrogate
from saealib.surrogate.rbf_kernel import GaussianKernel

_CODES = frozenset(
    {
        "missing_runtime_capability",
        "incompatible_feedback_lifecycle",
        "pymoo_partial_feedback_unsupported",
    }
)
_STRATEGY = Position.parse("strategy")
_ALGORITHM = Position.parse("strategy.algorithm")


class _CompleteBatchAlgorithm(Algorithm):
    _requires_complete_batch = True


class _CompleteBatchSurrogate(RBFSurrogate):
    _requires_complete_batch = True


class _UnreadableCompleteBatch(Algorithm):
    @property
    def _requires_complete_batch(self):
        raise RuntimeError("requirement lookup failed")


class _NonBooleanCompleteBatch(Algorithm):
    _requires_complete_batch = "yes"


class _OfferingComponent(Component):
    _offered_runtime_capabilities = ("partial_feedback",)


class _UnreadableNextFidelity(EvaluationPlanner):
    @property
    def next_fidelity(self):
        raise RuntimeError("next_fidelity lookup failed")


class _UnreadableReplicates(EvaluationPlanner):
    @property
    def replicates(self):
        raise RuntimeError("replicates lookup failed")


class _NonIntegerReplicates(EvaluationPlanner):
    replicates = "two"


class _RaisingCompletionStrategy(OptimizationStrategy):
    @property
    def completion(self):
        raise RuntimeError("completion lookup failed")

    @completion.setter
    def completion(self, value: Any) -> None:
        raise AttributeError("completion is read-only")


class _AttributeErrorCompletionStrategy(OptimizationStrategy):
    @property
    def completion(self):
        raise AttributeError("broken completion getter")

    @completion.setter
    def completion(self, value: Any) -> None:
        raise AttributeError("completion is read-only")


def _delivery_diagnostics(root: Any, problem: Any) -> list[Any]:
    _, diagnostics = preparation_diagnostics(root, problem)
    return [item for item in diagnostics if item.code in _CODES]


def _rooted(
    algorithm: Any,
    *,
    completion: str = "complete_batch",
    planner: Any = None,
) -> Any:
    strategy = DirectStrategy(
        n_offspring=3,
        algorithm=algorithm,
        evaluation_planner=planner,
    )
    strategy.completion = completion
    return diagnostics_root(strategy)


def _pymoo(problem: Any, *, allow_partial_tell: bool = False) -> Any:
    from pymoo.algorithms.soo.nonconvex.ga import GA

    return PymooAlgorithm(GA(pop_size=4), allow_partial_tell=allow_partial_tell)


def _single(root: Any, problem: Any, code: str) -> Any:
    found = diagnostics_for_code(root, problem, code)
    assert len(found) == 1
    return found[0]


def test_builtin_roots_have_no_delivery_diagnostics() -> None:
    for kind in ("direct", "ib", "ps", "gb"):
        problem = optional_constraint_sphere_problem()
        root = diagnostics_root(strategy_of_kind(kind, problem))
        assert _delivery_diagnostics(root, problem) == []
        assert validate_preparation(root, problem) == []


def test_pymoo_builtin_root_has_no_delivery_diagnostics() -> None:
    pytest.importorskip("pymoo")
    problem = optional_constraint_sphere_problem()
    root = _rooted(_pymoo(problem))
    assert _delivery_diagnostics(root, problem) == []
    assert validate_preparation(root, problem) == []


def test_missing_runtime_capability_error_and_valid_root_has_none() -> None:
    problem = optional_constraint_sphere_problem()
    root = _rooted(PartialFeedbackRequiringAlgorithm())
    diagnostic = _single(root, problem, "missing_runtime_capability")

    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.path == _ALGORITHM
    assert "requires runtime capability 'partial_feedback'" in diagnostic.message
    assert "offers [none]" in diagnostic.message
    assert validate_preparation(root, problem) == [str(diagnostic)]

    valid_problem = optional_constraint_sphere_problem()
    valid_root = _rooted(
        PartialFeedbackRequiringAlgorithm(), completion="partial_allowed"
    )
    assert _delivery_diagnostics(valid_root, valid_problem) == []
    assert validate_preparation(valid_root, valid_problem) == []


def test_component_offer_does_not_satisfy_runtime_delivery() -> None:
    problem = optional_constraint_sphere_problem()
    strategy = DirectStrategy(
        n_offspring=3, algorithm=PartialFeedbackRequiringAlgorithm()
    )
    strategy.extra = _OfferingComponent()
    root = diagnostics_root(strategy)
    diagnostic = _single(root, problem, "missing_runtime_capability")

    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.path == _ALGORITHM
    assert "offers [none]" in diagnostic.message
    assert validate_preparation(root, problem) == [str(diagnostic)]


def test_missing_runtime_capability_warns_when_delivery_is_unreadable() -> None:
    problem = optional_constraint_sphere_problem()
    root = _rooted(PartialFeedbackRequiringAlgorithm(), completion="invalid_mode")
    diagnostic = _single(root, problem, "missing_runtime_capability")

    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.path == _ALGORITHM
    assert "cannot be verified" in diagnostic.message
    assert validate_preparation(root, problem) == []

    strategy = _RaisingCompletionStrategy()
    strategy.algorithm = PartialFeedbackRequiringAlgorithm()
    raising_root = diagnostics_root(strategy)
    raising = _single(raising_root, problem, "missing_runtime_capability")
    assert raising.severity is Severity.WARNING
    assert raising.path == _ALGORITHM
    assert validate_preparation(raising_root, problem) == []


def test_missing_runtime_capability_warns_when_strategy_is_absent() -> None:
    problem = optional_constraint_sphere_problem()
    root = diagnostics_root(strategy_of_kind("direct", problem))
    root.strategy = None
    root.extra = PartialFeedbackRequiringAlgorithm()

    diagnostic = _single(root, problem, "missing_runtime_capability")
    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.path == Position.parse("extra")
    assert "cannot be verified" in diagnostic.message


def test_missing_runtime_capability_warns_for_attribute_error_completion() -> None:
    problem = optional_constraint_sphere_problem()
    strategy = _AttributeErrorCompletionStrategy()
    strategy.algorithm = PartialFeedbackRequiringAlgorithm()
    root = diagnostics_root(strategy)

    diagnostic = _single(root, problem, "missing_runtime_capability")
    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.path == _ALGORITHM
    assert "cannot be verified" in diagnostic.message
    assert validate_preparation(root, problem) == []


def test_incompatible_feedback_lifecycle_error_and_valid_roots_have_none() -> None:
    problem = optional_constraint_sphere_problem()
    root = _rooted(_CompleteBatchAlgorithm(), completion="partial_allowed")
    diagnostic = _single(root, problem, "incompatible_feedback_lifecycle")

    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.path == _ALGORITHM
    assert diagnostic.related == (_STRATEGY,)
    assert "_CompleteBatchAlgorithm" in diagnostic.message
    assert "on: completion" in diagnostic.message
    assert validate_preparation(root, problem) == [str(diagnostic)]

    complete_problem = optional_constraint_sphere_problem()
    complete_root = _rooted(_CompleteBatchAlgorithm(), completion="complete_batch")
    assert _delivery_diagnostics(complete_root, complete_problem) == []
    assert validate_preparation(complete_root, complete_problem) == []

    undeclared_problem = optional_constraint_sphere_problem()
    undeclared_root = _rooted(
        baseline_ga(undeclared_problem), completion="partial_allowed"
    )
    assert _delivery_diagnostics(undeclared_root, undeclared_problem) == []
    assert validate_preparation(undeclared_root, undeclared_problem) == []


@pytest.mark.parametrize(
    ("consumer", "fragment"),
    (
        (_UnreadableCompleteBatch, "RuntimeError: requirement lookup failed"),
        (_NonBooleanCompleteBatch, "is not a boolean, but str"),
    ),
    ids=("unreadable", "non-boolean"),
)
def test_malformed_feedback_lifecycle_declaration_is_a_warning(
    consumer: type[Algorithm], fragment: str
) -> None:
    problem = optional_constraint_sphere_problem()
    root = _rooted(consumer(), completion="partial_allowed")
    diagnostic = _single(root, problem, "incompatible_feedback_lifecycle")

    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.path == _ALGORITHM
    assert diagnostic.related == (_STRATEGY,)
    assert fragment in diagnostic.message
    assert validate_preparation(root, problem) == []


def test_complete_batch_consumer_warns_when_delivery_is_unreadable() -> None:
    problem = optional_constraint_sphere_problem()
    root = _rooted(_CompleteBatchAlgorithm(), completion="invalid_mode")
    diagnostic = _single(root, problem, "incompatible_feedback_lifecycle")

    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.path == _ALGORITHM
    assert diagnostic.related == (_STRATEGY,)
    assert "cannot be verified" in diagnostic.message
    assert validate_preparation(root, problem) == []


def test_wrapped_complete_batch_declaration_reports_once_at_wrapper() -> None:
    problem = optional_constraint_sphere_problem()
    strategy = DirectStrategy(n_offspring=3, algorithm=baseline_ga(problem))
    strategy.completion = "partial_allowed"
    strategy.extra = PostFitSurrogate(_CompleteBatchSurrogate(GaussianKernel()))
    root = diagnostics_root(strategy)

    diagnostic = _single(root, problem, "incompatible_feedback_lifecycle")

    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.path == Position.parse("strategy.extra")
    assert diagnostic.related == (_STRATEGY,)
    assert "on: completion" in diagnostic.message
    assert validate_preparation(root, problem) == [str(diagnostic)]


def test_pymoo_complete_batch_under_partial_delivery_is_error() -> None:
    pytest.importorskip("pymoo")
    problem = optional_constraint_sphere_problem()
    root = _rooted(
        _pymoo(problem, allow_partial_tell=False), completion="partial_allowed"
    )
    diagnostic = _single(root, problem, "pymoo_partial_feedback_unsupported")

    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.path == _ALGORITHM
    assert diagnostic.related == (_STRATEGY,)
    assert "requires a complete batch" in diagnostic.message
    assert "may deliver partial feedback" in diagnostic.message
    assert _delivery_diagnostics(root, problem) == [diagnostic]
    assert validate_preparation(root, problem) == [str(diagnostic)]

    partial_problem = optional_constraint_sphere_problem()
    partial_root = _rooted(
        _pymoo(partial_problem, allow_partial_tell=True),
        completion="partial_allowed",
    )
    assert _delivery_diagnostics(partial_root, partial_problem) == []
    assert validate_preparation(partial_root, partial_problem) == []

    complete_problem = optional_constraint_sphere_problem()
    complete_root = _rooted(
        _pymoo(complete_problem, allow_partial_tell=False),
        completion="complete_batch",
    )
    assert _delivery_diagnostics(complete_root, complete_problem) == []
    assert validate_preparation(complete_root, complete_problem) == []

    unreadable_problem = optional_constraint_sphere_problem()
    unreadable_root = _rooted(
        _pymoo(unreadable_problem, allow_partial_tell=False),
        completion="invalid_mode",
    )
    warning = _single(
        unreadable_root, unreadable_problem, "incompatible_feedback_lifecycle"
    )
    assert warning.severity is Severity.WARNING
    assert warning.path == _ALGORITHM
    assert (
        diagnostics_for_code(
            unreadable_root,
            unreadable_problem,
            "pymoo_partial_feedback_unsupported",
        )
        == []
    )
    assert validate_preparation(unreadable_root, unreadable_problem) == []


@pytest.mark.parametrize(
    "planner",
    (
        FidelityPlanPlanner(0, next_fidelity=1),
        RepeatedEvaluation(2),
    ),
    ids=("fidelity", "repeated"),
)
def test_promotion_or_repeated_planner_suppresses_partial_delivery(
    planner: Any,
) -> None:
    problem = optional_constraint_sphere_problem()
    root = _rooted(
        PartialFeedbackRequiringAlgorithm(),
        completion="partial_allowed",
        planner=planner,
    )
    diagnostic = _single(root, problem, "missing_runtime_capability")

    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.path == _ALGORITHM
    assert validate_preparation(root, problem) == [str(diagnostic)]


@pytest.mark.parametrize(
    "planner",
    (
        FidelityPlanPlanner(0, next_fidelity=1),
        RepeatedEvaluation(2),
    ),
    ids=("fidelity", "repeated"),
)
def test_pymoo_promotion_or_repeated_planner_allows_partial_delivery(
    planner: Any,
) -> None:
    pytest.importorskip("pymoo")
    problem = optional_constraint_sphere_problem()
    root = _rooted(
        _pymoo(problem, allow_partial_tell=False),
        completion="partial_allowed",
        planner=planner,
    )
    assert _delivery_diagnostics(root, problem) == []
    assert validate_preparation(root, problem) == []


def test_replicated_single_row_planner_allows_partial_delivery() -> None:
    problem = optional_constraint_sphere_problem()
    root = _rooted(
        PartialFeedbackRequiringAlgorithm(),
        completion="partial_allowed",
        planner=RepeatedEvaluation(1),
    )
    assert _delivery_diagnostics(root, problem) == []
    assert validate_preparation(root, problem) == []


@pytest.mark.parametrize(
    "planner",
    (
        _UnreadableNextFidelity(),
        _UnreadableReplicates(),
        _NonIntegerReplicates(),
    ),
    ids=(
        "unreadable-next-fidelity",
        "unreadable-replicates",
        "non-integer-replicates",
    ),
)
def test_unreadable_planner_facts_warn_when_delivery_cannot_be_verified(
    planner: Any,
) -> None:
    problem = optional_constraint_sphere_problem()
    root = _rooted(
        PartialFeedbackRequiringAlgorithm(),
        completion="partial_allowed",
        planner=planner,
    )
    diagnostic = _single(root, problem, "missing_runtime_capability")

    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.path == _ALGORITHM
    assert "cannot be verified" in diagnostic.message
    assert validate_preparation(root, problem) == []
