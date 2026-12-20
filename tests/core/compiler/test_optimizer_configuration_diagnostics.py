from __future__ import annotations

import numpy as np
import pytest

from saealib.comparators import ParetoComparator, SingleObjectiveComparator
from saealib.core.compiler import ContractPath, Diagnostic, Severity
from saealib.core.compiler.contract_diagnostics import (
    _optimizer_configuration_diagnostics,
)
from saealib.execution.evaluator import (
    EvaluationHandle,
    EvaluationRequest,
    EvaluationResult,
    Evaluator,
    SerialEvaluator,
)
from saealib.problem import Problem


def _contract_components(diagnostic: Diagnostic) -> tuple[str, ...]:
    assert isinstance(diagnostic.path, ContractPath)
    return diagnostic.path.components


def _problem(n_obj: int = 1, func=None) -> Problem:
    return Problem(
        func=func or (lambda _: np.zeros(n_obj)),
        dim=2,
        n_obj=n_obj,
        direction=np.array([-1.0] * n_obj),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
    )


class _Strategy:
    requires_surrogate = False


class _Directional:
    def __init__(self, direction: object) -> None:
        self.direction = direction


def _bindings() -> dict[str, object]:
    return {
        "comparator": SingleObjectiveComparator(direction=-1.0),
        "algorithm": object(),
        "strategy": _Strategy(),
        "initializer": object(),
        "termination": object(),
        "surrogate_manager": object(),
        "acquisition": _Directional(np.array([-1.0])),
        "evaluation_planner": None,
        "feedback_builder": None,
        "evaluator": SerialEvaluator(),
        "cbmanager": object(),
    }


def _diagnostics(
    bindings: dict[str, object] | None = None,
    *,
    provenance: dict[str, tuple[str, str]] | None = None,
    problem: Problem | None = None,
    evaluator: object | None = None,
):
    resolved = _bindings() if bindings is None else bindings
    return _optimizer_configuration_diagnostics(
        resolved,
        provenance or {},
        problem or _problem(),
        evaluator or resolved.get("evaluator", SerialEvaluator()),
    )


@pytest.mark.parametrize(
    "slot", ("algorithm", "strategy", "initializer", "termination")
)
def test_required_component_defect_has_stable_error_location_and_cause(
    slot: str,
) -> None:
    bindings = _bindings()
    bindings[slot] = None

    findings = [
        item
        for item in _diagnostics(bindings)
        if item.code == "missing_required_component"
    ]

    assert len(findings) == 1
    finding = findings[0]
    assert finding.severity is Severity.ERROR
    assert finding.path == ContractPath(components=("optimizer", slot))
    assert f"{slot} is not set after component resolution" in finding.message


def test_prepared_requirements_accept_present_components() -> None:
    findings = _diagnostics()
    defect_codes = {
        "missing_required_component",
        "missing_surrogate_manager",
        "missing_acquisition",
        "direction_length_mismatch",
        "inconsistent_evaluator_lifecycle",
    }
    assert not [item for item in findings if item.code in defect_codes]


def test_missing_surrogate_and_acquisition_report_strategy_provenance() -> None:
    bindings = _bindings()
    bindings["strategy"] = type("SurrogateStrategy", (), {"requires_surrogate": True})()
    bindings["surrogate_manager"] = None
    bindings["acquisition"] = None
    provenance = {"strategy": ("user preset", "Selected from the user preset.")}

    findings = _diagnostics(bindings, provenance=provenance)

    by_code = {item.code: item for item in findings}
    assert by_code["missing_surrogate_manager"].severity is Severity.ERROR
    assert by_code["missing_surrogate_manager"].path == ContractPath(
        components=("optimizer", "surrogate_manager")
    )
    assert by_code["missing_acquisition"].severity is Severity.ERROR
    assert by_code["missing_acquisition"].path == ContractPath(
        components=("optimizer", "acquisition")
    )
    for code in ("missing_surrogate_manager", "missing_acquisition"):
        assert "user preset" in by_code[code].message
        assert "Selected from the user preset" in by_code[code].message


def test_unreadable_strategy_requirement_has_one_warning_with_cause() -> None:
    class UnreadableStrategy:
        @property
        def requires_surrogate(self):
            raise RuntimeError("requirement lookup failed")

    bindings = _bindings()
    bindings["strategy"] = UnreadableStrategy()

    findings = [
        item
        for item in _diagnostics(bindings)
        if item.code == "cannot_verify_component_requirement"
    ]

    assert len(findings) == 1
    assert findings[0].severity is Severity.WARNING
    assert findings[0].path == ContractPath(components=("optimizer", "strategy"))
    assert "RuntimeError: requirement lookup failed" in findings[0].message


def test_planner_and_feedback_protocols_are_checked_without_subclass_requirements() -> (
    None
):
    class IndependentPlanner:
        def plan(self, *args, **kwargs):
            pass

    class IndependentFeedback:
        def build(self, *args, **kwargs):
            pass

    bindings = _bindings()
    bindings["evaluation_planner"] = IndependentPlanner()
    bindings["feedback_builder"] = IndependentFeedback()

    findings = _diagnostics(bindings)

    assert not [item for item in findings if item.severity is Severity.ERROR]
    uncertain = [
        item for item in findings if item.code == "cannot_verify_component_requirement"
    ]
    assert {item.path for item in uncertain} == {
        ContractPath(components=("optimizer", "evaluation_planner")),
        ContractPath(components=("optimizer", "feedback_builder")),
    }
    assert all(item.severity is Severity.WARNING for item in uncertain)


@pytest.mark.parametrize(
    ("slot", "method"),
    (("evaluation_planner", "plan"), ("feedback_builder", "build")),
)
def test_invalid_planner_or_feedback_operation_is_an_error(slot: str, method: str):
    bindings = _bindings()
    bindings[slot] = object()

    findings = [
        item
        for item in _diagnostics(bindings)
        if item.code == "component_protocol_mismatch"
    ]

    assert len(findings) == 1
    assert findings[0].severity is Severity.ERROR
    assert findings[0].path == ContractPath(components=("optimizer", slot))
    assert f"callable {method}()" in findings[0].message


def test_direction_length_defects_identify_comparator_and_selected_acquisition() -> (
    None
):
    problem = _problem()
    bindings = _bindings()
    bindings["comparator"] = ParetoComparator(direction=np.array([1.0, 1.0]))
    bindings["acquisition"] = _Directional(np.array([1.0, 1.0]))
    provenance = {
        "comparator": ("setter", "Configured with set_comparator()."),
        "acquisition": ("setter", "Configured with set_acquisition()."),
    }

    findings = [
        item
        for item in _diagnostics(bindings, provenance=provenance, problem=problem)
        if item.code == "direction_length_mismatch"
    ]

    assert len(findings) == 2
    assert {item.severity for item in findings} == {Severity.ERROR}
    comparator = next(
        item
        for item in findings
        if _contract_components(item) == ("optimizer", "comparator")
    )
    acquisition = next(
        item
        for item in findings
        if _contract_components(item) == ("optimizer", "acquisition")
    )
    assert comparator.path == ContractPath(components=("optimizer", "comparator"))
    assert acquisition.path == ContractPath(
        components=("optimizer", "acquisition"), role="acquisition"
    )
    assert "direction length (2)" in comparator.message
    assert "direction length (2)" in acquisition.message
    assert "setter" in acquisition.message
    assert "Configured with set_acquisition()" in acquisition.message


def test_unmeasurable_direction_length_is_a_warning() -> None:
    class UnknownLength:
        def __len__(self):
            raise TypeError("length unavailable")

    bindings = _bindings()
    bindings["acquisition"] = _Directional(UnknownLength())

    findings = [
        item
        for item in _diagnostics(bindings)
        if item.code == "cannot_verify_direction_length"
    ]

    assert len(findings) == 1
    assert findings[0].severity is Severity.WARNING
    assert isinstance(findings[0].path, ContractPath)
    assert findings[0].path.components == ("optimizer", "acquisition")
    assert "cannot be determined" in findings[0].message


class _PartialEvaluator(Evaluator):
    def evaluate_batch(self, x, problem) -> EvaluationResult:
        raise NotImplementedError

    def submit(self, request: EvaluationRequest, problem: Problem) -> EvaluationHandle:
        return super().submit(request, problem)


class _CompleteLifecycleEvaluator(_PartialEvaluator):
    def collect(self, handle: EvaluationHandle, *, wait: bool = True):
        return super().collect(handle, wait=wait)

    def acknowledge(self, handle: EvaluationHandle, sequence: int) -> None:
        super().acknowledge(handle, sequence)


class _InheritedLifecycleEvaluator(_CompleteLifecycleEvaluator):
    pass


class _IndependentEvaluator:
    def evaluate_batch(self, x, problem):
        raise NotImplementedError

    def submit(self, request, problem):
        raise NotImplementedError

    def collect(self, handle, *, wait=True):
        raise NotImplementedError

    def acknowledge(self, handle, sequence):
        raise NotImplementedError


def test_evaluator_lifecycle_must_be_consistent_and_inherited_lifecycle_is_valid() -> (
    None
):
    partial = [
        item
        for item in _diagnostics(evaluator=_PartialEvaluator())
        if item.code == "inconsistent_evaluator_lifecycle"
    ]

    assert len(partial) == 1
    assert partial[0].severity is Severity.ERROR
    assert partial[0].path == ContractPath(components=("optimizer", "evaluator"))
    assert "submit(), collect(), and acknowledge()" in partial[0].message
    assert not [
        item
        for item in _diagnostics(evaluator=_InheritedLifecycleEvaluator())
        if item.code == "inconsistent_evaluator_lifecycle"
    ]

    unknown = [
        item
        for item in _diagnostics(evaluator=_IndependentEvaluator())
        if item.code == "cannot_verify_component_requirement"
    ]
    assert len(unknown) == 1
    assert unknown[0].severity is Severity.WARNING
    assert unknown[0].path == ContractPath(components=("optimizer", "evaluator"))
