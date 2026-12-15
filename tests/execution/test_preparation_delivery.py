"""Preparation diagnostics for feedback delivery and runtime capabilities."""

from __future__ import annotations

from typing import Any

import pytest
from test_individual_based_runtime import _ga, _problem
from test_preparation_component_checks import _diagnostics_for, _strategy
from test_preparation_diagnostics import _root

from saealib.algorithms.base import _AlgorithmComponent
from saealib.algorithms.pymoo_algorithm import PymooAlgorithm
from saealib.component.base import Component
from saealib.component.position import Position
from saealib.diagnostics import Severity
from saealib.execution.driving import OptimizationStrategy
from saealib.execution.preparation import preparation_diagnostics, validate_preparation
from saealib.policies.evaluation import (
    FidelityPromotion,
    RepeatedEvaluation,
    _EvaluationPlannerComponent,
)
from saealib.strategies.direct import _direct_component
from saealib.surrogate import RBFSurrogate
from saealib.surrogate.rbf_kernels import GaussianKernel
from saealib.wrappers import _PostFitSurrogate

_CODES = frozenset(
    {
        "missing_runtime_capability",
        "incompatible_feedback_lifecycle",
        "pymoo_partial_feedback_unsupported",
    }
)
_STRATEGY = Position.parse("strategy")
_ALGORITHM = Position.parse("strategy.algorithm")


class _RequiringRuntimeCapability(_AlgorithmComponent):
    _required_runtime_capabilities = ("partial_feedback",)


class _CompleteBatchAlgorithm(_AlgorithmComponent):
    _requires_complete_batch = True


class _CompleteBatchSurrogate(RBFSurrogate):
    _requires_complete_batch = True


class _UnreadableCompleteBatch(_AlgorithmComponent):
    @property
    def _requires_complete_batch(self):
        raise RuntimeError("requirement lookup failed")


class _NonBooleanCompleteBatch(_AlgorithmComponent):
    _requires_complete_batch = "yes"


class _OfferingComponent(Component):
    _offered_runtime_capabilities = ("partial_feedback",)


class _UnreadableNextFidelity(_EvaluationPlannerComponent):
    @property
    def next_fidelity(self):
        raise RuntimeError("next_fidelity lookup failed")


class _UnreadableReplicates(_EvaluationPlannerComponent):
    @property
    def replicates(self):
        raise RuntimeError("replicates lookup failed")


class _NonIntegerReplicates(_EvaluationPlannerComponent):
    replicates = "two"


class _RaisingCompletionStrategy(OptimizationStrategy):
    @property
    def completion(self):
        raise RuntimeError("completion lookup failed")


class _AttributeErrorCompletionStrategy(OptimizationStrategy):
    @property
    def completion(self):
        raise AttributeError("broken completion getter")


def _delivery_diagnostics(root: Any, problem: Any) -> list[Any]:
    _, diagnostics = preparation_diagnostics(root, problem)
    return [item for item in diagnostics if item.code in _CODES]


def _rooted(
    algorithm: Any,
    *,
    completion: str = "complete_batch",
    planner: Any = None,
) -> Any:
    strategy = _direct_component(
        n_offspring=3,
        algorithm=algorithm,
        evaluation_planner=planner,
    )
    strategy.completion = completion
    return _root(strategy)


def _pymoo(problem: Any, *, allow_partial_tell: bool = False) -> Any:
    from pymoo.algorithms.soo.nonconvex.ga import GA

    return PymooAlgorithm(
        GA(pop_size=4), allow_partial_tell=allow_partial_tell
    )._for_driver(problem=problem)


def _single(root: Any, problem: Any, code: str) -> Any:
    found = _diagnostics_for(root, problem, code)
    assert len(found) == 1
    return found[0]


def test_builtin_roots_have_no_delivery_diagnostics() -> None:
    for kind in ("direct", "ib", "ps", "gb"):
        problem = _problem()
        root = _root(_strategy(kind, problem))
        assert _delivery_diagnostics(root, problem) == []
        assert validate_preparation(root, problem) == []


def test_pymoo_builtin_root_has_no_delivery_diagnostics() -> None:
    pytest.importorskip("pymoo")
    problem = _problem()
    root = _rooted(_pymoo(problem))
    assert _delivery_diagnostics(root, problem) == []
    assert validate_preparation(root, problem) == []


def test_missing_runtime_capability_error_and_valid_root_has_none() -> None:
    problem = _problem()
    root = _rooted(_RequiringRuntimeCapability())
    diagnostic = _single(root, problem, "missing_runtime_capability")

    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.path == _ALGORITHM
    assert "requires runtime capability 'partial_feedback'" in diagnostic.message
    assert "offers [none]" in diagnostic.message
    assert validate_preparation(root, problem) == [str(diagnostic)]

    valid_problem = _problem()
    valid_root = _rooted(_RequiringRuntimeCapability(), completion="partial_allowed")
    assert _delivery_diagnostics(valid_root, valid_problem) == []
    assert validate_preparation(valid_root, valid_problem) == []


def test_component_offer_does_not_satisfy_runtime_delivery() -> None:
    problem = _problem()
    strategy = _direct_component(n_offspring=3, algorithm=_RequiringRuntimeCapability())
    strategy.extra = _OfferingComponent()
    root = _root(strategy)
    diagnostic = _single(root, problem, "missing_runtime_capability")

    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.path == _ALGORITHM
    assert "offers [none]" in diagnostic.message
    assert validate_preparation(root, problem) == [str(diagnostic)]


def test_missing_runtime_capability_warns_when_delivery_is_unreadable() -> None:
    problem = _problem()
    root = _rooted(_RequiringRuntimeCapability(), completion="invalid_mode")
    diagnostic = _single(root, problem, "missing_runtime_capability")

    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.path == _ALGORITHM
    assert "cannot be verified" in diagnostic.message
    assert validate_preparation(root, problem) == []

    strategy = _RaisingCompletionStrategy()
    strategy.algorithm = _RequiringRuntimeCapability()
    raising_root = _root(strategy)
    raising = _single(raising_root, problem, "missing_runtime_capability")
    assert raising.severity is Severity.WARNING
    assert raising.path == _ALGORITHM
    assert validate_preparation(raising_root, problem) == []


def test_missing_runtime_capability_warns_when_strategy_is_absent() -> None:
    problem = _problem()
    root = _root(_strategy("direct", problem))
    root.strategy = None
    root.extra = _RequiringRuntimeCapability()

    diagnostic = _single(root, problem, "missing_runtime_capability")
    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.path == Position.parse("extra")
    assert "cannot be verified" in diagnostic.message


def test_missing_runtime_capability_warns_for_attribute_error_completion() -> None:
    problem = _problem()
    strategy = _AttributeErrorCompletionStrategy()
    strategy.algorithm = _RequiringRuntimeCapability()
    root = _root(strategy)

    diagnostic = _single(root, problem, "missing_runtime_capability")
    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.path == _ALGORITHM
    assert "cannot be verified" in diagnostic.message
    assert validate_preparation(root, problem) == []


def test_incompatible_feedback_lifecycle_error_and_valid_roots_have_none() -> None:
    problem = _problem()
    root = _rooted(_CompleteBatchAlgorithm(), completion="partial_allowed")
    diagnostic = _single(root, problem, "incompatible_feedback_lifecycle")

    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.path == _ALGORITHM
    assert diagnostic.related == (_STRATEGY,)
    assert "_CompleteBatchAlgorithm" in diagnostic.message
    assert "on: completion" in diagnostic.message
    assert validate_preparation(root, problem) == [str(diagnostic)]

    complete_problem = _problem()
    complete_root = _rooted(_CompleteBatchAlgorithm(), completion="complete_batch")
    assert _delivery_diagnostics(complete_root, complete_problem) == []
    assert validate_preparation(complete_root, complete_problem) == []

    undeclared_problem = _problem()
    undeclared_root = _rooted(_ga(undeclared_problem), completion="partial_allowed")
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
    consumer: type[_AlgorithmComponent], fragment: str
) -> None:
    problem = _problem()
    root = _rooted(consumer(), completion="partial_allowed")
    diagnostic = _single(root, problem, "incompatible_feedback_lifecycle")

    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.path == _ALGORITHM
    assert diagnostic.related == (_STRATEGY,)
    assert fragment in diagnostic.message
    assert validate_preparation(root, problem) == []


def test_complete_batch_consumer_warns_when_delivery_is_unreadable() -> None:
    problem = _problem()
    root = _rooted(_CompleteBatchAlgorithm(), completion="invalid_mode")
    diagnostic = _single(root, problem, "incompatible_feedback_lifecycle")

    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.path == _ALGORITHM
    assert diagnostic.related == (_STRATEGY,)
    assert "cannot be verified" in diagnostic.message
    assert validate_preparation(root, problem) == []


def test_wrapped_complete_batch_declaration_reports_once_at_wrapper() -> None:
    problem = _problem()
    strategy = _direct_component(n_offspring=3, algorithm=_ga(problem))
    strategy.completion = "partial_allowed"
    strategy.extra = _PostFitSurrogate(_CompleteBatchSurrogate(GaussianKernel()))
    root = _root(strategy)

    diagnostic = _single(root, problem, "incompatible_feedback_lifecycle")

    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.path == Position.parse("strategy.extra")
    assert diagnostic.related == (_STRATEGY,)
    assert "on: completion" in diagnostic.message
    assert validate_preparation(root, problem) == [str(diagnostic)]


def test_pymoo_complete_batch_under_partial_delivery_is_error() -> None:
    pytest.importorskip("pymoo")
    problem = _problem()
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

    partial_problem = _problem()
    partial_root = _rooted(
        _pymoo(partial_problem, allow_partial_tell=True),
        completion="partial_allowed",
    )
    assert _delivery_diagnostics(partial_root, partial_problem) == []
    assert validate_preparation(partial_root, partial_problem) == []

    complete_problem = _problem()
    complete_root = _rooted(
        _pymoo(complete_problem, allow_partial_tell=False),
        completion="complete_batch",
    )
    assert _delivery_diagnostics(complete_root, complete_problem) == []
    assert validate_preparation(complete_root, complete_problem) == []

    unreadable_problem = _problem()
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
        _diagnostics_for(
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
        FidelityPromotion(0, next_fidelity=1)._for_driver(),
        RepeatedEvaluation(2)._for_driver(),
    ),
    ids=("promotion", "repeated"),
)
def test_promotion_or_repeated_planner_suppresses_partial_delivery(
    planner: Any,
) -> None:
    problem = _problem()
    root = _rooted(
        _RequiringRuntimeCapability(),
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
        FidelityPromotion(0, next_fidelity=1)._for_driver(),
        RepeatedEvaluation(2)._for_driver(),
    ),
    ids=("promotion", "repeated"),
)
def test_pymoo_promotion_or_repeated_planner_allows_partial_delivery(
    planner: Any,
) -> None:
    pytest.importorskip("pymoo")
    problem = _problem()
    root = _rooted(
        _pymoo(problem, allow_partial_tell=False),
        completion="partial_allowed",
        planner=planner,
    )
    assert _delivery_diagnostics(root, problem) == []
    assert validate_preparation(root, problem) == []


def test_replicated_single_row_planner_allows_partial_delivery() -> None:
    problem = _problem()
    root = _rooted(
        _RequiringRuntimeCapability(),
        completion="partial_allowed",
        planner=RepeatedEvaluation(1)._for_driver(),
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
    problem = _problem()
    root = _rooted(
        _RequiringRuntimeCapability(),
        completion="partial_allowed",
        planner=planner,
    )
    diagnostic = _single(root, problem, "missing_runtime_capability")

    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.path == _ALGORITHM
    assert "cannot be verified" in diagnostic.message
    assert validate_preparation(root, problem) == []
